import inspect
import json
import math
import os
import torch
from collections import deque
from collections.abc import Sequence
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from DoorOpening.utils.quat_utils import quat_diff_angle, hinge_angle_diff
from DoorOpening.assets.door.multi_door_cfg import (
    DOOR_FAMILY_NAMES,
    asset_paths as door_asset_paths,
    asset_family_ids,
    board_offsets,
    board_bboxes,
    closed_handle_offsets_base,
    configure_multi_door_assets_for_rank,
    set_door_latch_state,
    get_multi_door_asset_start_index,
    get_multi_door_env_asset_indices,
    handle_offsets,
    motion_traj_paths,
)
from DoorOpening.tasks.dooropening.dooropening_adr import DoorOpeningADR
from DoorOpening.tasks.dooropening.multi_dooropening_env_cfg import DooropeningEnvCfg
from DoorOpening.assets.glorbot.glorbot_cfg import glorbot_urdf_path, disable_collision_scope_instancing
from isaaclab.sensors import Camera, ContactSensor
from DoorOpening.constants.robot_constants import CAMERA_JOINT_DEFAULT_VALUES, CAMERA_JOINT_NAMES, FULL_JOINT_NAMES, GRIPPER_OPEN_WIDTH, ROBOT_KEY_BODY_NAMES
from DoorOpening.constants.env_constants import DOOR_INITIAL_POS, ROBOT_INITIAL_POS
from DoorOpening.tasks.dooropening.contact_force_utils import (
    BASE_DOOR_CONTACT_BODY_NAMES,
    DOOR_FRAME_FILTER_INDEX,
    SELF_COLLISION_X5_BODIES,
    get_filtered_contact_force_w,
    get_self_contact_body_force_norm,
)
from DoorOpening.utils.pose_utils import world_to_local
from isaaclab.utils.math import quat_conjugate, quat_apply, quat_mul, quat_from_euler_xyz
from DoorOpening.utils.quat_utils import quat_to_6d
from typing import Tuple


# Contact-sensor keys. base_door is still one single-body sensor per base face (each filtered
# against the door). self_collision is now a SINGLE multi-body sensor on the franka arm: the x5
# camera arm and the mobile base are fixed relative to each other so they cannot self-collide, so
# only the moving franka arm needs self-collision checks (filtered against x5 + base + door frame).
# x5/base <-> door-frame contacts are already covered by the dedicated x5_door / base_door sensors.
# Consumers threshold-count over the per-body force_matrix, so order is not load-bearing. Keys must
# match the cfg field names; a mismatch raises AttributeError at setup.
BASE_DOOR_SENSOR_NAMES = tuple(f"contact_forces_base_door_{b}" for b in BASE_DOOR_CONTACT_BODY_NAMES)
SELF_COLLISION_SENSOR_NAMES = (
    "contact_forces_self_collision_franka",
    # Finger<->flange: the gripper fingers vs panda_link7 (counted at self_collision_penalty_w).
    "contact_forces_self_collision_hand",
)

class DooropeningEnv(DirectRLEnv):
    cfg: DooropeningEnvCfg

    def __init__(self, cfg: DooropeningEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        # Every DoorOpening workflow uses this environment (RL, distillation, and eval), so
        # give every handle joint symmetric travel here instead of relying on an eval-only flag.
        # Preserve each asset's authored positive stop and mirror it below zero.
        handle_joint_ids, _ = self.door.find_joints(["joint_2"])
        if len(handle_joint_ids) != 1:
            raise RuntimeError(f"Expected exactly one door joint_2, found {len(handle_joint_ids)}.")
        handle_joint_idx = int(handle_joint_ids[0])
        handle_limits = self.door.data.joint_pos_limits[:, handle_joint_idx : handle_joint_idx + 1, :].clone()
        handle_limits[..., 0] = -handle_limits[..., 1].abs()
        self.door.write_joint_position_limit_to_sim(handle_limits, joint_ids=[handle_joint_idx])
        print(
            "[DOOR-LIMITS] symmetric handle joint_2 travel enabled for all envs: "
            f"lower={handle_limits[:, 0, 0].detach().cpu().tolist()}, "
            f"upper={handle_limits[:, 0, 1].detach().cpu().tolist()} rad"
        )
        self._initialize_runtime_event_terms()
        self.early_stopping = True

        self.num_base_joints = len(self.cfg.base_joints)
        self.num_arm_joints = len(self.cfg.arm_joints)
        self.num_finger_joints = len(self.cfg.finger_joints)
        self.num_arx_joints = len(self.cfg.arx_joints)

        nominal_arm_stiffness = torch.as_tensor(
            self.cfg.franka_arm_nominal_stiffness, device=self.device, dtype=torch.float32
        )
        if nominal_arm_stiffness.numel() != self.num_arm_joints:
            raise ValueError(
                "franka_arm_nominal_stiffness must have one value per arm joint; "
                f"got {nominal_arm_stiffness.numel()} values for {self.num_arm_joints} joints."
            )
        bias_torque_nm = torch.as_tensor(
            self.cfg.franka_arm_target_bias_max_torque_nm, device=self.device, dtype=torch.float32
        ).flatten()
        if bias_torque_nm.numel() == 1:
            bias_torque_nm = bias_torque_nm.expand(self.num_arm_joints)
        if bias_torque_nm.numel() != self.num_arm_joints:
            raise ValueError(
                "franka_arm_target_bias_max_torque_nm must be scalar or have one value per arm joint; "
                f"got {bias_torque_nm.numel()} values for {self.num_arm_joints} joints."
            )
        self._arm_target_bias_max = bias_torque_nm / nominal_arm_stiffness
        self._episode_arm_target_bias = torch.zeros(
            (self.num_envs, self.num_arm_joints), device=self.device, dtype=torch.float32
        )
        self._arm_target_step_noise_max = (
            float(self.cfg.franka_arm_target_step_noise_max_torque_nm) / nominal_arm_stiffness
        )
        self._arm_target_step_noise = torch.zeros_like(self._episode_arm_target_bias)

        actuated_joints = self.cfg.base_joints + self.cfg.arm_joints + self.cfg.finger_joints + self.cfg.arx_joints
        self._robot_dof_idx, joint_names = self.robot.find_joints(actuated_joints, preserve_order=True)
        self._robot_dof_idx = torch.tensor(self._robot_dof_idx, device=self.device)
        self.ref_robot_dof_idx = torch.tensor([FULL_JOINT_NAMES.index(name) for name in joint_names], device=self.device)

        self._robot_key_body_idx, robot_key_body_names = self.robot.find_bodies(self.cfg.robot_key_bodies)
        self._robot_reset_key_body_idx, robot_reset_key_body_names = self.robot.find_bodies(self.cfg.robot_reset_key_bodies)
        # Kept for offline drift diagnosis (test_teacher_diagnose.py): the names behind the per-body
        # position/orientation errors that drive the tracking-drift termination in _get_dones.
        self._robot_reset_key_body_names = list(robot_reset_key_body_names)
        self._robot_key_body_names = list(robot_key_body_names)
        self._robot_base_id_in_key_body_idx = robot_key_body_names.index(self.cfg.robot_base_body_link_name)
        self._robot_palm_id_in_key_body_idx = robot_key_body_names.index(self.cfg.robot_palm_link_name)

        self.ref_key_body_idx = torch.tensor(
            [ROBOT_KEY_BODY_NAMES.index(name) for name in robot_key_body_names],
            device=self.device,
            dtype=torch.long,
        )
        self.ref_reset_key_body_idx = torch.tensor(
            [ROBOT_KEY_BODY_NAMES.index(name) for name in robot_reset_key_body_names],
            device=self.device,
            dtype=torch.long,
        )

        self._robot_base_dof_idx, base_joint_names = self.robot.find_joints(self.cfg.base_joints, preserve_order=True)
        self._robot_arm_dof_idx, arm_joint_names = self.robot.find_joints(self.cfg.arm_joints, preserve_order=True)
        self._robot_finger_dof_idx, finger_joint_names = self.robot.find_joints(self.cfg.finger_joints, preserve_order=True)
        self._robot_arx_dof_idx, arx_joint_names = self.robot.find_joints(self.cfg.arx_joints, preserve_order=True)
        self._robot_base_dof_idx = torch.tensor(self._robot_base_dof_idx, device=self.device)
        self._robot_arm_dof_idx = torch.tensor(self._robot_arm_dof_idx, device=self.device)
        self._robot_finger_dof_idx = torch.tensor(self._robot_finger_dof_idx, device=self.device)
        self._robot_arx_dof_idx = torch.tensor(self._robot_arx_dof_idx, device=self.device)
        base_joint_name_to_local_idx = {name: idx for idx, name in enumerate(base_joint_names)}
        self._robot_base_rot_dof_idx = torch.tensor(
            [self._robot_base_dof_idx[base_joint_name_to_local_idx["base_rotation_joint"]]], device=self.device
        )
        self._robot_base_xy_dof_idx = torch.tensor(
            [
                self._robot_base_dof_idx[base_joint_name_to_local_idx["base_x_joint"]],
                self._robot_base_dof_idx[base_joint_name_to_local_idx["base_y_joint"]],
            ],
            device=self.device,
        )
        self._robot_base_rot_local_idx = torch.tensor(
            [base_joint_name_to_local_idx["base_rotation_joint"]], device=self.device
        )
        self._robot_base_xy_local_idx = torch.tensor(
            [base_joint_name_to_local_idx["base_x_joint"], base_joint_name_to_local_idx["base_y_joint"]],
            device=self.device,
        )

        self.ref_base_joint_idx = [FULL_JOINT_NAMES.index(name) for name in base_joint_names]
        self.ref_arm_joint_idx = [FULL_JOINT_NAMES.index(name) for name in arm_joint_names]
        self.ref_finger_joint_idx = [FULL_JOINT_NAMES.index(name) for name in finger_joint_names]
        self.ref_arx_joint_idx = [FULL_JOINT_NAMES.index(name) for name in arx_joint_names]

        # Camera (x5) joints that are NOT in the policy-tracked arx set (arx_joints covers only the
        # first few x5 joints). These are never actuated or observed, so the articulation only
        # PD-holds them compliantly -> they sag/oscillate under base motion and contact, swinging
        # the wrist-mounted camera. We hold them rigidly at their default pose every step (see
        # _enforce_fixed_camera_joint_state). They stay fully OUT of the action/observation
        # accounting, so action_space, observation_space and teacher/student dims are unchanged.
        extra_camera_joint_names = [name for name in CAMERA_JOINT_NAMES if name not in self.cfg.arx_joints]
        self.num_extra_camera_joints = len(extra_camera_joint_names)
        if self.num_extra_camera_joints > 0:
            extra_camera_idx, extra_camera_resolved_names = self.robot.find_joints(extra_camera_joint_names)
            self._robot_extra_camera_dof_idx = torch.tensor(extra_camera_idx, device=self.device)
            self._robot_extra_camera_default_pos = torch.tensor(
                [float(CAMERA_JOINT_DEFAULT_VALUES[name]) for name in extra_camera_resolved_names],
                device=self.device,
            )
        else:
            self._robot_extra_camera_dof_idx = torch.empty(0, dtype=torch.long, device=self.device)
            self._robot_extra_camera_default_pos = torch.empty(0, device=self.device)

        self._robot_base_link_idx, self.robot_base_link_name = self.robot.find_bodies(self.cfg.base_link_name)
        self._door_body_idx, self.door_body_names = self.door.find_bodies(self.cfg.door_body_names)
        self._door_base_link_idx, self.door_base_link_name = self.door.find_bodies(self.cfg.door_base_frame_name)
        self._door_base_link_idx = self._door_base_link_idx[0]
        self._door_joint_idx, self.door_joint_names = self.door.find_joints(self.cfg.door_joint_names)
        door_joint_name_to_idx = {name: idx for idx, name in enumerate(self.door_joint_names)}
        self._door_board_joint_idx = int(self._door_joint_idx[door_joint_name_to_idx["joint_1"]])
        self._door_hinge_joint_idx = int(self._door_joint_idx[door_joint_name_to_idx["joint_2"]])

        self._robot_base_body_link_idx, self.robot_base_body_link_name = self.robot.find_bodies(self.cfg.robot_base_body_link_name)
        self._robot_base_body_link_idx = self._robot_base_body_link_idx[0]

        self.joint_pos = self.robot.data.joint_pos
        self.joint_vel = self.robot.data.joint_vel

        # This is the actual environment/control step and the rate replays should follow.
        self.dt = self.cfg.sim.dt * self.cfg.decimation

        # create auxiliary variables for computing applied action, observations and rewards
        self.robot_dof_lower_limits = self.robot.data.soft_joint_pos_limits[0, self._robot_dof_idx, 0].to(device=self.device)
        self.robot_dof_upper_limits = self.robot.data.soft_joint_pos_limits[0, self._robot_dof_idx, 1].to(device=self.device)
        arm_margin = float(self.cfg.distillation_arm_pd_target_limit_margin_ratio)
        if not 0.0 <= arm_margin < 0.5:
            raise ValueError("distillation_arm_pd_target_limit_margin_ratio must be in [0, 0.5).")
        arm_start = self.num_base_joints
        arm_stop = arm_start + self.num_arm_joints
        arm_lower = self.robot_dof_lower_limits[arm_start:arm_stop]
        arm_upper = self.robot_dof_upper_limits[arm_start:arm_stop]
        self._distillation_arm_pd_target_lower = arm_lower + arm_margin * (arm_upper - arm_lower)
        self._distillation_arm_pd_target_upper = arm_upper - arm_margin * (arm_upper - arm_lower)
        if arm_margin:
            print(f"[INFO] Distillation Franka PD target margin: {arm_margin:.0%} of soft range at each limit")

        # DOFs scored by the joint-limit penalty (the franka arm only -- see the cfg field for why
        # the base, arx and gripper DOFs are excluded). Indices are LOCAL to the actuated-joint
        # ordering, so they index robot_dof_lower/upper_limits directly.
        joint_limit_penalty_names = list(self.cfg.joint_limit_penalty_joints)
        unknown_limit_joints = [name for name in joint_limit_penalty_names if name not in joint_names]
        if unknown_limit_joints:
            raise ValueError(
                "cfg.joint_limit_penalty_joints must be a subset of the actuated joints; "
                f"unknown: {unknown_limit_joints}."
            )
        # The gripper action scale is a LINEAR rate (m/s) on a prismatic DOF, while the joint's real
        # ceiling is the DOF max velocity PhysX holds (written from ImplicitActuatorCfg.
        # velocity_limit_sim). Report both once at startup so a mismatch -- a scale far below the cap
        # (an artificially slow gripper) or far above it (a target that just runs away from the
        # state) -- is visible instead of silent. joint_vel_limits is read back from the sim, so this
        # reflects what the solver will actually enforce, not what the cfg asked for.
        gripper_speed_cap = float(
            self.robot.data.joint_vel_limits[0, self._robot_finger_dof_idx].min().item()
        )
        gripper_stroke = float(
            (self.robot_dof_upper_limits - self.robot_dof_lower_limits)[
                len(self.cfg.base_joints) + len(self.cfg.arm_joints)
            ].item()
        )
        print(
            f"[INFO] Gripper: stroke {gripper_stroke * 1e3:.1f} mm, PhysX max speed "
            f"{gripper_speed_cap * 1e3:.1f} mm/s, commanded rate "
            f"{self.cfg.finger_action_scale * 1e3:.1f} mm/s "
            f"({self.cfg.finger_action_scale / max(gripper_speed_cap, 1e-9):.2f}x the cap; "
            f"full stroke in {gripper_stroke / max(gripper_speed_cap, 1e-9):.2f} s)."
        )
        if self.cfg.finger_action_scale < gripper_speed_cap:
            print(
                "[WARNING] finger_action_scale is BELOW the gripper's simulated velocity limit, so the"
                " policy can never drive the finger at full speed. Raise finger_action_scale (or lower"
                " GRIPPER_VELOCITY_LIMIT) so they match."
            )

        joint_limit_penalty_local_idx = [joint_names.index(name) for name in joint_limit_penalty_names]
        self._joint_limit_penalty_local_idx = torch.tensor(
            joint_limit_penalty_local_idx, device=self.device, dtype=torch.long
        )
        self._joint_limit_penalty_dof_idx = self._robot_dof_idx[self._joint_limit_penalty_local_idx]

        # We are going to update this variables to control the robot
        self.robot_dof_targets = torch.zeros((self.num_envs, len(self._robot_dof_idx)), device=self.device)
        self.applied_robot_dof_targets = torch.zeros_like(self.robot_dof_targets)
        self._last_actual_robot_pd_targets = torch.zeros_like(self.robot_dof_targets)
        self._target_base_rot_slice = slice(0, 1)
        self._target_base_xy_slice = slice(1, self.num_base_joints)
        self._target_arm_slice = slice(self.num_base_joints, self.num_base_joints + self.num_arm_joints)
        self._target_finger_slice = slice(self._target_arm_slice.stop, self._target_arm_slice.stop + self.num_finger_joints)
        self._target_arx_slice = slice(self._target_finger_slice.stop, self.robot_dof_targets.shape[1])
        self.num_policy_actions = int(self.cfg.action_space)
        self.num_robot_actions = int(self.robot_dof_targets.shape[1])
        expected_policy_actions = self.num_base_joints + self.num_arm_joints + self.num_finger_joints
        if self.num_policy_actions != expected_policy_actions:
            raise ValueError(
                "Unexpected policy action dim for multi-door env. "
                f"Expected base+arm+fingers = {expected_policy_actions}, got {self.num_policy_actions}."
            )
        # Last TWO steps' CLAMPED policy actions (the actual bounded command, not the raw network
        # output), used only by the jerk penalty below -- a jerk term needs the second difference,
        # so one tap of history is not enough. Both zeroed at reset so the two steps right after a
        # reset are not charged for the jump away from an arbitrary zero.
        self._prev_action = torch.zeros((self.num_envs, self.num_policy_actions), device=self.device)
        self._prev_prev_action = torch.zeros((self.num_envs, self.num_policy_actions), device=self.device)
        self._action_magnitude_penalty = torch.zeros(self.num_envs, device=self.device)
        self.fixed_arx_pose = bool(getattr(self.cfg, "fixed_arx_pose", True))
        # Ignore the policy's gripper action and hold the fingers at the open width. The gripper DOF
        # stays in the action vector (checkpoints keep loading); its command is simply overwritten.
        self.fixed_open_gripper = bool(getattr(self.cfg, "fixed_open_gripper", False))
        self._policy_base_rot_slice = slice(0, 1)
        self._policy_base_xy_slice = slice(1, self.num_base_joints)
        self._policy_arm_slice = slice(self.num_base_joints, self.num_base_joints + self.num_arm_joints)
        self._policy_finger_slice = slice(
            self._policy_arm_slice.stop, self._policy_arm_slice.stop + self.num_finger_joints
        )

        # Loading all reward parameters
        self.robot_key_body_pos_scale = self.cfg.robot_key_body_pos_scale
        self.robot_body_quat_scale = self.cfg.robot_body_quat_scale
        self.door_joint_pos_scale = self.cfg.door_joint_pos_scale
        self.robot_base_joint_pos_scale = self.cfg.robot_base_joint_pos_scale
        self.robot_arm_joint_pos_scale = self.cfg.robot_arm_joint_pos_scale
        self.robot_gripper_joint_pos_scale = self.cfg.robot_gripper_joint_pos_scale
        self.robot_base_joint_vel_scale = self.cfg.robot_base_joint_vel_scale
        self.robot_arm_joint_vel_scale = self.cfg.robot_arm_joint_vel_scale
        self.robot_body_lin_vel_scale = self.cfg.robot_body_lin_vel_scale
        self.robot_body_ang_vel_scale = self.cfg.robot_body_ang_vel_scale

        self.robot_key_body_pos_w = self.cfg.robot_key_body_pos_w
        self.robot_body_quat_w = self.cfg.robot_body_quat_w
        self.door_joint_pos_w = self.cfg.door_joint_pos_w
        self.robot_base_joint_pos_w = self.cfg.robot_base_joint_pos_w
        self.robot_arm_joint_pos_w = self.cfg.robot_arm_joint_pos_w
        self.robot_gripper_joint_pos_w = self.cfg.robot_gripper_joint_pos_w
        self.robot_arx_joint_pos_w = self.cfg.robot_arx_joint_pos_w
        self.robot_arx_tuck_joint_pos_w = self.cfg.robot_arx_tuck_joint_pos_w
        self.robot_base_joint_vel_w = self.cfg.robot_base_joint_vel_w
        self.robot_arm_joint_vel_w = self.cfg.robot_arm_joint_vel_w
        self.hinge_gripper_contact_reward_w = self.cfg.hinge_gripper_contact_reward_w
        self.palm_handle_reward_w = self.cfg.palm_handle_reward_w
        self.base_door_contact_penalty_w = self.cfg.base_door_contact_penalty_w
        self.x5_door_contact_penalty_w = self.cfg.x5_door_contact_penalty_w
        self.robot_body_lin_vel_w = self.cfg.robot_body_lin_vel_w
        self.robot_body_ang_vel_w = self.cfg.robot_body_ang_vel_w
        self.joint_limit_penalty_w = self.cfg.joint_limit_penalty_w
        self.joint_limit_penalty_margin_ratio = self.cfg.joint_limit_penalty_margin_ratio
        self.self_collision_penalty_w = self.cfg.self_collision_penalty_w
        self.franka_box_contact_penalty_w = self.cfg.franka_box_contact_penalty_w
        self.action_jerk_penalty_w = self.cfg.action_jerk_penalty_w
        self.action_magnitude_penalty_w = self.cfg.action_magnitude_penalty_w

        self.reset_key_body_pos_delta_min = self.cfg.reset_key_body_pos_delta_min
        self.reset_key_body_quat_delta_min = self.cfg.reset_key_body_quat_delta_min
        self.reset_key_body_pos_delta_max = self.cfg.reset_key_body_pos_delta_max
        self.reset_key_body_quat_delta_max = self.cfg.reset_key_body_quat_delta_max
        self.reset_door_joint_pos_delta_min = self.cfg.reset_door_joint_pos_delta_min
        self.reset_door_joint_pos_delta_max = self.cfg.reset_door_joint_pos_delta_max

        # self.last_actions = torch.zeros(
        #     (self.num_envs, len(self._robot_dof_idx)),
        #     device=self.device
        # )

        self.twist_indices = self.cfg.twist_indices
        self.robot_arx_tuck_joint_pos_scale = self.cfg.robot_arx_tuck_joint_pos_scale
        self._robot_arx_tuck_joint_pos_target = torch.tensor(
            [float(CAMERA_JOINT_DEFAULT_VALUES[joint_name]) for joint_name in self.cfg.arx_joints],
            device=self.device,
            dtype=self.robot.data.joint_pos.dtype,
        )

        self.num_door_assets = len(handle_offsets)
        self.env_asset_start_index = get_multi_door_asset_start_index(self.num_envs)
        self.env_asset_indices = get_multi_door_env_asset_indices(self.num_envs, device=self.device)
        self.env_family_ids = asset_family_ids.to(device=self.device, dtype=torch.long)[self.env_asset_indices]
        rank = int(os.environ.get("RANK", "0"))
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        if world_size > 1:
            sample_indices = self.env_asset_indices[: min(8, self.num_envs)].detach().cpu().tolist()
            sample_names = [Path(door_asset_paths[int(asset_idx)]).parent.name for asset_idx in sample_indices]
            print(
                f"[INFO][rank {rank}] Multi-door asset start index {self.env_asset_start_index}; "
                f"first env assets: {sample_names}"
            )
        self.handle_offsets = handle_offsets.to(self.device)[self.env_asset_indices]
        self.board_offsets = board_offsets.to(self.device)[self.env_asset_indices]
        if self.cfg.eureka_pull:
            self._task_door_bbox = board_bboxes.to(self.device)[self.env_asset_indices]
            self._task_stage = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
            self._task_gate_steps = torch.zeros_like(self._task_stage)
            self._pull_press_peak = torch.zeros(self.num_envs, device=self.device)
            self._pull_hold_peak = torch.zeros_like(self._task_stage)
            self._task_stage_steps = torch.zeros_like(self._task_stage)
            self._task_stage_limits = torch.tensor(
                self.cfg.pull_stage_limits, device=self.device
            )
            self._task_potential = torch.full((self.num_envs,), float("nan"), device=self.device)
            self._task_reward = torch.zeros_like(self._task_potential)
            self._task_success = torch.zeros_like(self._task_stage, dtype=torch.bool)
            self._task_handle_idx = self._door_body_idx[self.door_body_names.index("link_2")]
            self._pull_wrist_idx = self.robot.find_bodies("panda_hand")[0][0]
            self._task_palm_idx = self._robot_key_body_idx[self._robot_palm_id_in_key_body_idx]
            # The moving link includes the stem and sometimes a return hook. Target the
            # physical bar between them using the same local geometry as its collider.
            centers, axes, press_points, patch_centers, patch_sizes = [], [], [], [], []
            for asset_path in door_asset_paths:
                with Path(asset_path).with_name("variant_meta.json").open() as stream:
                    handle = json.load(stream)["handle"]
                lever = next(p for p in handle["collision_primitives"] if p["name"] == "handle_main_lever")
                centers.append(lever["origin_xyz"])
                axis = handle["lever_direction_link2"]
                axes.append(axis)
                length = sum(abs(component) * size for component, size in zip(axis, lever["size"]))
                press_points.append([center + 0.25 * length * component
                                     for center, component in zip(lever["origin_xyz"], axis)])
                # Use the inner 20–90% of the collidable bar to avoid rewarding stem contact.
                patch_centers.append([center + 0.05 * length * component
                                      for center, component in zip(lever["origin_xyz"], axis)])
                patch_sizes.append([size * (1 - 0.30 * abs(component))
                                    for size, component in zip(lever["size"], axis)])
            target_path = Path(os.environ["DOOROPENING_PULL_PREGRASP_TARGETS"])
            with target_path.open() as stream:
                pregrasp_targets = json.load(stream)
            ordered_targets = [pregrasp_targets[Path(path).parent.name] for path in door_asset_paths]
            offsets = [target["offset_door_m"] for target in ordered_targets]
            orientations = [target["quat_door_wxyz"] for target in ordered_targets]
            self._task_pregrasp_offset = torch.tensor(
                offsets, dtype=torch.float32, device=self.device
            )[self.env_asset_indices]
            self._task_pregrasp_quat = torch.tensor(
                orientations, dtype=torch.float32, device=self.device
            )[self.env_asset_indices]
            grasp_orientations = [target["grasp_quat_door_wxyz"] for target in ordered_targets]
            self._task_grasp_quat = torch.tensor(
                grasp_orientations, dtype=torch.float32, device=self.device
            )[self.env_asset_indices]
            with target_path.with_name("unlatch_targets.json").open() as stream:
                unlatch_targets = json.load(stream)
            ordered_unlatch = [unlatch_targets[Path(path).parent.name] for path in door_asset_paths]
            for field, attribute in (
                ("wrist_handle_pos_m", "_task_unlatch_wrist_pos"),
                ("wrist_handle_quat_wxyz", "_task_unlatch_wrist_quat"),
            ):
                target = torch.tensor(
                    [entry[field] for entry in ordered_unlatch],
                    dtype=torch.float32,
                    device=self.device,
                )
                setattr(self, attribute, target[self.env_asset_indices])
            self._task_press_point = torch.tensor(press_points, device=self.device)[self.env_asset_indices]
            self._task_finger_indices = self.robot.find_bodies(
                ["panda_leftfinger", "panda_rightfinger"], preserve_order=True
            )[0]
            self._task_tip_offset = self._task_press_point.new_tensor((0.0, 0.0, 0.045))
            self._task_bar_offset = torch.tensor(centers, device=self.device)[self.env_asset_indices]
            self._task_bar_axis = torch.tensor(axes, device=self.device)[self.env_asset_indices]
            self._task_lever_patch_center = torch.tensor(
                patch_centers, dtype=torch.float32, device=self.device
            )[self.env_asset_indices]
            self._task_lever_patch_half_size = 0.5 * torch.tensor(
                patch_sizes, dtype=torch.float32, device=self.device
            )[self.env_asset_indices]
            self._task_pad_offset = self._task_bar_offset.new_tensor((0, 0, 0.1034)).expand_as(self._task_bar_offset)
            self._task_jaw_axis = self._task_bar_offset.new_tensor((0, 1, 0)).expand_as(self._task_bar_offset)
        # Closed-door (joints=0) handle center per env, in the door "base" link frame. Precomputed
        # from the URDF (fix_base => static geometry), so the closed-handle anchor needs no sim
        # capture; see get_closed_handle_position_in_base_frame().
        self.closed_handle_pos_door_base = closed_handle_offsets_base.to(
            device=self.device, dtype=torch.float32
        )[self.env_asset_indices]
        self.use_motion_ref = not self.cfg.eureka_pull and bool(getattr(self.cfg, "use_motion_ref", True))
        env_to_file_map = self.env_asset_indices.detach().cpu().tolist()
        if self.use_motion_ref:
            from DoorOpening.motion.multi_motion_lib import ReferenceMotionManager

            self.ref_motion_lib = ReferenceMotionManager(
                num_envs=self.num_envs,
                device=self.device,
                reset_from_start=False,
                env_to_file_map=env_to_file_map,
                twist_indices=self.twist_indices,
                step_dt=self.dt,
            )
            default_trial_steps = math.ceil(
                max(float(self.ref_motion_lib.num_frames - 1), 0.0) / max(float(self.ref_motion_lib.frame_step), 1e-6)
            ) + 1
            self.success_frame_idx = float(self.ref_motion_lib.num_frames - 1)
        else:
            self.ref_motion_lib = None
            default_trial_steps = max(1, math.ceil(float(self.cfg.episode_length_s) / max(float(self.dt), 1e-6)))
            self.success_frame_idx = float("inf")
        self.prob_get_first_key_frame = None
        self.max_trial_steps = default_trial_steps * torch.ones_like(self.episode_length_buf, device=self.device)
        self.games_to_track = 100
        self.completed_successes = deque(maxlen=self.games_to_track)
        self.completed_successes_by_family = {
            family_name: deque(maxlen=self.games_to_track) for family_name in DOOR_FAMILY_NAMES
        }
        self.episode_reached_last_frame = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # Per-episode collision LATCHES + rolling completed-episode buffers, so we can report the
        # FRACTION OF ROLLOUTS that experienced any x5-arm / franka-box door collision -- far clearer
        # than the per-step instantaneous fraction.
        self.completed_x5_collisions = deque(maxlen=self.games_to_track)
        self.completed_franka_box_collisions = deque(maxlen=self.games_to_track)
        self.episode_x5_collided = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.episode_franka_box_collided = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        # Success of the LAST completed episode per env (reached the last reference frame), recorded at
        # done and PERSISTED across reset so a distillation/eval loop can read it after env.step() --
        # by then the live episode_reached_last_frame latch has already been cleared in _reset_idx.
        self.last_success = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self._door_minus_robot_x = float(DOOR_INITIAL_POS[0] - ROBOT_INITIAL_POS[0])
        # Per-motion reference FINAL base_x JOINT value. Push refs end far past the door (very negative
        # base_x), pull refs end near it -> tells us the door type per env for the far-side threshold.
        self.motion_final_base_rel_x = None
        if self.ref_motion_lib is not None:
            _traj = getattr(self.ref_motion_lib, "robot_joint_pos_traj", None)
            if _traj is not None and _traj.ndim == 3:
                _base_x_traj_idx = FULL_JOINT_NAMES.index("base_x_joint")
                _last_frame = max(int(self.ref_motion_lib.num_frames) - 1, 0)
                self.motion_final_base_rel_x = _traj[:, _last_frame, _base_x_traj_idx].detach().clone().to(self.device)

        torch.set_printoptions(precision=4, sci_mode=False)

        self.reset_progress_total = self.cfg.reset_progress_total
        self.adr_reset_progress_total = self.cfg.adr_reset_progress_total
        self._rlgames_env_frames = 0

        self.alive_base = self.cfg.alive_base
        self.alive_bonus = self.cfg.alive_bonus
        self.termination_penalty = self.cfg.termination_penalty

        # DEXTRAH-style split: EventTerms handle reset-time physics DR, while the env samples
        # reset/observation/controller noise from ADR.
        self.dooropening_adr = DoorOpeningADR(self.event_manager, self.cfg.adr_cfg_dict, self.cfg.adr_custom_cfg_dict)
        self._adr_enabled = bool(self.cfg.enable_adr)
        initial_adr_increments = self.cfg.starting_adr_increments if self._adr_enabled else 0
        self.dooropening_adr.set_num_increments(initial_adr_increments)

        self.robot_spawn_noise_widths = self._make_env_buffer_dict(self.cfg.adr_custom_cfg_dict["robot_spawn"].keys())
        robot_state_cfg = self.cfg.adr_custom_cfg_dict["robot_state_noise"]
        door_state_cfg = self.cfg.adr_custom_cfg_dict["door_state_noise"]
        self.robot_state_noise_widths = self._make_env_buffer_dict(
            [key for key in robot_state_cfg if key.endswith("_noise")]
        )
        self.robot_state_biases = self._make_env_buffer_dict([key for key in robot_state_cfg if key.endswith("_bias")])
        self.door_state_noise_widths = self._make_env_buffer_dict(
            [key for key in door_state_cfg if key.endswith("_noise")]
        )
        self.door_state_biases = self._make_env_buffer_dict([key for key in door_state_cfg if key.endswith("_bias")])
        # The gripper DOF carries no state noise (see the adr_custom_cfg_dict note): its width
        # encoder is accurate and the LEAP-era finger noise was a large fraction of the 0.04 m stroke.
        self.student_joint_pos_noise_widths = self._make_env_buffer_dict(
            [
                "base_xy_joint_pos_noise",
                "base_rot_joint_pos_noise",
                "arm_joint_pos_noise",
            ]
        )
        self.student_joint_pos_biases = self._make_env_buffer_dict(
            [
                "base_xy_joint_pos_bias",
                "base_rot_joint_pos_bias",
                "arm_joint_pos_bias",
            ]
        )
        # Action latency: the PD target applied on a step is the one computed `_action_latency_buf`
        # env/control steps earlier. The per-env latency (in steps) is sampled at reset and ramps
        # from 1 up to the ADR max. The history ring stores the most recent past targets, with
        # index 0 = the target from the previous step (lag 1) and the last index = the oldest (lag max).
        self._max_action_latency = max(
            1, int(round(float(self.cfg.adr_custom_cfg_dict["action_latency"]["latency_steps"][1])))
        )
        self._action_latency_buf = torch.ones(self.num_envs, dtype=torch.long, device=self.device)
        self._action_target_history = torch.zeros(
            (self.num_envs, self._max_action_latency, self.num_robot_actions), device=self.device
        )
        self.base_control_mode = str(getattr(self.cfg, "base_control_mode", "position"))
        if self.base_control_mode not in ("position", "velocity"):
            raise ValueError(f"Unknown base_control_mode: {self.base_control_mode}")
        self._base_velocity_history = torch.zeros(
            (self.num_envs, self._max_action_latency, self.num_base_joints), device=self.device
        )
        self._base_velocity_target = torch.zeros((self.num_envs, self.num_base_joints), device=self.device)
        # Base action and joint order are [yaw, x, y] in the environment frame.
        self._base_velocity_limits = torch.tensor(
            (self.cfg.base_velocity_limit_yaw, self.cfg.base_velocity_limit_xy, self.cfg.base_velocity_limit_xy),
            device=self.device,
        )
        self._base_acceleration_limits = torch.tensor(
            (self.cfg.base_acceleration_limit_yaw, self.cfg.base_acceleration_limit_xy,
             self.cfg.base_acceleration_limit_xy),
            device=self.device,
        )
        self._door_nominal_joint_stiffness = self.door.data.joint_stiffness.clone()
        self._door_nominal_joint_damping = self.door.data.joint_damping.clone()
        # Latch is one-way within an episode: start from the reset pose, then unlock once the
        # fixed per-episode handle threshold is crossed. Simulator drive settings are written only
        # at reset and on that transition, not on every physics substep.
        self._door_latch_is_locked = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self._door_handle_effort_limits = torch.full(
            (self.num_envs, 1),
            float(self.cfg.door_handle_effort_limit_sim),
            device=self.device,
        )
        # Per-env panel-swing (joint_1) effort-limit cap, sampled at reset and applied when latch
        # state is initialized or transitions to unlocked. Seeded to the ADR-start upper bound;
        # overwritten on the first reset.
        self._door_panel_effort_limits = torch.full(
            (self.num_envs, 1),
            float(self.cfg.door_panel_effort_limit_start_range_nm[1]),
            device=self.device,
        )
        if self.cfg.eureka_pull:
            if self.use_motion_ref:
                raise ValueError("The pull curriculum requires use_motion_ref=False")
            if not 0 <= self.cfg.pull_snapshot_reset_probability < 1:
                raise ValueError("pull_snapshot_reset_probability must be in [0, 1)")
            # Generate one approach-side starting pose per asset. A private CPU
            # generator gives every DDP rank the same asset-indexed pose table.
            generator = torch.Generator().manual_seed(self.cfg.pull_initial_pose_seed)
            self._pull_initial_xy = torch.empty(self.num_door_assets, 2).uniform_(
                -0.15, 0.15, generator=generator
            ).to(self.device)
            self._pull_start_stage = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
            self._pull_snapshot_capacity = self.cfg.pull_snapshot_capacity
            if self._pull_snapshot_capacity < 1:
                raise ValueError("pull_snapshot_capacity must be positive")
            self._pull_snapshot_counts = torch.zeros(
                (self.num_envs, len(self.cfg.pull_stages) - 1), dtype=torch.long, device=self.device
            )
            self._pull_elapsed_offset = torch.zeros_like(self._pull_start_stage)
            self._pull_reset_weights = torch.full(
                (len(self.cfg.pull_stages),),
                self.cfg.pull_snapshot_reset_probability / (len(self.cfg.pull_stages) - 1),
                device=self.device,
            )
            self._pull_reset_weights[0] = 1 - self.cfg.pull_snapshot_reset_probability
            self._pull_stage_snapshots = {}
        self._dr_metrics_interval = max(int(self.cfg.dr_metrics_interval), 1)
        self._log_verbose_dr_metrics = bool(self.cfg.log_verbose_dr_metrics)

    def _get_filtered_contact_force_w(self, sensor, expected_num_envs=None, filter_indices=None) -> torch.Tensor:
        return get_filtered_contact_force_w(
            sensor,
            expected_num_envs=expected_num_envs,
            filter_indices=filter_indices,
        )

    def _stacked_self_contact_force_norm(self, sensor_names) -> torch.Tensor:
        """Per-body net filtered contact-force magnitude, stacked across single-body sensors.

        Each ``sensor_names`` entry is a single-body contact sensor (filtered contacts require a
        single-body ``prim_path``), so ``get_self_contact_body_force_norm`` returns ``[N, 1]``. We
        stack them to recover the ``[N, num_bodies]`` tensor the old multi-body sensor produced.
        """
        per_body = [
            get_self_contact_body_force_norm(self.scene.sensors[name], expected_num_envs=self.num_envs)[:, 0]
            for name in sensor_names
        ]
        return torch.stack(per_body, dim=-1)

    def _get_x5_body_contact_force_norm(self, filter_indices=None, include_franka_box=True) -> torch.Tensor:
        sensor_names = [
            "contact_forces_door_x5_base",
            "contact_forces_door_x5_link1",
            "contact_forces_door_x5_link2",
            "contact_forces_door_x5_link3",
            "contact_forces_door_x5_link4",
            "contact_forces_door_x5_link5",
            "contact_forces_door_x5_camera",
        ]
        if include_franka_box:
            # Legacy path (default callers now pass include_franka_box=False): the franka control
            # box is handled by its own graded penalty in _get_rewards, not the harsh x5 penalty or
            # a hard termination. Kept only for callers that still want the box lumped in.
            sensor_names.append("contact_forces_door_franka_box")
        per_body_force_norms = []
        for sensor_name in sensor_names:
            force_w = self._get_filtered_contact_force_w(
                self.scene.sensors[sensor_name],
                expected_num_envs=self.num_envs,
                filter_indices=filter_indices,
            )
            per_body_force_norms.append(torch.linalg.vector_norm(force_w, dim=-1))
        return torch.stack(per_body_force_norms, dim=-1).max(dim=-1).values

    def _get_franka_box_contact_force_norm(self, filter_indices=None) -> torch.Tensor:
        force_w = self._get_filtered_contact_force_w(
            self.scene.sensors["contact_forces_door_franka_box"],
            expected_num_envs=self.num_envs,
            filter_indices=filter_indices,
        )
        return torch.linalg.vector_norm(force_w, dim=-1)

    def _get_x5_body_frame_contact_force_norm(self) -> torch.Tensor:
        return self._get_x5_body_contact_force_norm(filter_indices=(DOOR_FRAME_FILTER_INDEX,))

    def _get_franka_arx_contact_force_norm(self) -> torch.Tensor:
        """Total contact-force magnitude between the franka arm and the arx/x5 camera arm, per env.

        The franka self-collision sensor has two grouped filters: X5/arx first, then base/frame.
        Select the first filter slot to sum only franka<->arx contacts over all Franka bodies.
        """
        arx_filter_indices = (0,)
        force_w = self._get_filtered_contact_force_w(
            self.scene.sensors["contact_forces_self_collision_franka"],
            expected_num_envs=self.num_envs,
            filter_indices=arx_filter_indices,
        )
        return torch.linalg.vector_norm(force_w, dim=-1)

    def _get_self_collision_body_count(self) -> torch.Tensor:
        """Number of robot links in self-collision, per env (fine-grained, per-link).

        This is the r_contact term in r = r_target - lambda_l*r_limit - lambda_c*r_contact.
        We count the franka arm, x5/arx camera arm, and mobile-base chassis links whose net
        self-contact force with any other non-adjacent link exceeds the threshold. Finger<->finger
        self-collision is still excluded (it drove finger poses conservative), but the fingers
        ARE checked against the panda_link7 flange (contact_forces_self_collision_hand): the fingers
        curling back into the flange is a real collision we penalize.
        """
        threshold = self.cfg.self_collision_force_threshold
        # Each group sensor is multi-body: get_self_contact_body_force_norm returns
        # [N, group_bodies] (net filtered force per body). Concatenate the groups, then
        # count the bodies whose self-contact force exceeds the threshold.
        force_norm = torch.cat(
            [
                get_self_contact_body_force_norm(self.scene.sensors[name], expected_num_envs=self.num_envs)
                for name in SELF_COLLISION_SENSOR_NAMES
            ],
            dim=-1,
        )
        count = (force_norm > threshold).sum(dim=-1)
        return count.to(dtype=force_norm.dtype)

    def set_train_info(self, env_frames: int, algo=None, **kwargs):
        self._rlgames_env_frames = int(env_frames)

    def _get_curriculum_step_count(self) -> int:
        # Curriculum/reset scheduling should follow actual env progress, not logging side effects.
        return int(self.common_step_counter)

    def _initialize_runtime_event_terms(self):
        if not self.cfg.events:
            return

        # IsaacLab's EventManager initializes class-based terms eagerly for "prestartup",
        # but reset-time class terms still need their play-time processing once physics is live.
        for mode in self.event_manager.available_modes:
            if mode == "prestartup":
                continue
            term_names = self.event_manager._mode_term_names.get(mode, [])
            term_cfgs = self.event_manager._mode_term_cfgs.get(mode, [])
            for term_name, term_cfg in zip(term_names, term_cfgs):
                if inspect.isclass(term_cfg.func):
                    self.event_manager._process_term_cfg_at_play(term_name, term_cfg)

    def _activate_door_contact_reporters(self):
        try:
            from isaaclab.sim.schemas import schemas as sim_schemas
        except ImportError:
            from isaaclab.sim.schemas.schemas import activate_contact_sensors
        else:
            activate_contact_sensors = sim_schemas.activate_contact_sensors

        for env_id in range(self.num_envs):
            activate_contact_sensors(f"/World/envs/env_{env_id}/Door", 1.0)

    def _setup_scene(self):
        configure_multi_door_assets_for_rank(self.cfg.door_cfg, int(self.cfg.scene.num_envs))
        eval_solver_iterations = getattr(self.cfg, "door_eval_solver_position_iterations", None)
        if eval_solver_iterations is not None:
            eval_solver_iterations = int(eval_solver_iterations)
            if eval_solver_iterations < 1:
                raise ValueError("door_eval_solver_position_iterations must be >= 1.")
            spawn_cfg = getattr(self.cfg.door_cfg, "spawn", None)
            asset_cfgs = list(getattr(spawn_cfg, "assets_cfg", None) or [])
            for asset_cfg in asset_cfgs:
                for props_name in ("rigid_props", "articulation_props"):
                    props = getattr(asset_cfg, props_name, None)
                    if props is not None:
                        props.solver_position_iteration_count = eval_solver_iterations
            print(
                "[DOOR-EVAL-SOLVER-OVERRIDE] applied before articulation creation: "
                f"position_iterations={eval_solver_iterations} assets={len(asset_cfgs)}"
            )
        self.robot = Articulation(self.cfg.robot_cfg)
        # Make the robot's per-link `collisions` scopes renderable by the collider debug viz
        # (green overlay); the converter marks them instanceable and the GUI skips instanced
        # colliders. Runs on the spawn source before cloning, so it's free at runtime.
        if self.sim.has_gui():
            disable_collision_scope_instancing(self.cfg.robot_cfg.prim_path)
        self.door = Articulation(self.cfg.door_cfg)
        # Same instancing fix for the door's converted USD, so its collider boxes render too.
        # GUI-only cosmetics: on the heterogeneous multi-door set each SetInstanceable() triggers a
        # USD recomposition (O(N^2) over thousands of unique door colliders) and stalls headless
        # training for many minutes, so skip it entirely when there is no viewer.
        if self.sim.has_gui():
            disable_collision_scope_instancing(self.cfg.door_cfg.prim_path)
        # add ground plane
        ground_plane_usd = Path(__file__).resolve().parents[2] / "assets" / "ground_plane" / "default_environment.usda"
        spawn_ground_plane(
            prim_path="/World/ground", cfg=GroundPlaneCfg(usd_path=str(ground_plane_usd), color=None)
        )
        # Do not clone env_0 over the other envs for heterogeneous multi-door
        # scenes. The MultiAssetSpawner has already populated each env.
        if self.cfg.scene.replicate_physics:
            self.scene.clone_environments(copy_from_source=False)
        # we need to explicitly filter collisions for CPU simulation
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=["/World/ground"])
        # add articulation to scene
        self.scene.articulations["robot"] = self.robot
        self.scene.articulations["door"] = self.door
        self._activate_door_contact_reporters()
        self.pointcloud_camera = None
        pointcloud_render_mode = str(getattr(self.cfg, "pointcloud_render_mode", "none")).lower()
        if pointcloud_render_mode not in {"none", "depth", "lidar"}:
            raise ValueError(
                "Unsupported pointcloud_render_mode "
                f"'{pointcloud_render_mode}'. Expected one of ['none', 'depth', 'lidar']."
            )
        # The render mode is the source of truth: only depth mode enables the x5 pointcloud camera.
        enable_pointcloud_camera = pointcloud_render_mode == "depth"
        if enable_pointcloud_camera:
            self.pointcloud_camera = Camera(self.cfg.pointcloud_camera_cfg)
            self.scene.sensors["pointcloud_camera"] = self.pointcloud_camera
        self.scene.sensors["contact_forces_door2"] = ContactSensor(self.cfg.contact_forces_door2)
        self.scene.sensors["contact_forces_door2_palm"] = ContactSensor(self.cfg.contact_forces_door2_palm)
        self.scene.sensors["contact_forces_door_panel"] = ContactSensor(self.cfg.contact_forces_door_panel)
        # base<->door split one-sensor-per-body (filtered contacts need a single-body prim_path)
        for _name in BASE_DOOR_SENSOR_NAMES:
            self.scene.sensors[_name] = ContactSensor(getattr(self.cfg, _name))
        self.scene.sensors["contact_forces_door_franka_box"] = ContactSensor(self.cfg.contact_forces_door_franka_box)
        self.scene.sensors["contact_forces_door_x5_base"] = ContactSensor(self.cfg.contact_forces_door_x5_base)
        self.scene.sensors["contact_forces_door_x5_link1"] = ContactSensor(self.cfg.contact_forces_door_x5_link1)
        self.scene.sensors["contact_forces_door_x5_link2"] = ContactSensor(self.cfg.contact_forces_door_x5_link2)
        self.scene.sensors["contact_forces_door_x5_link3"] = ContactSensor(self.cfg.contact_forces_door_x5_link3)
        self.scene.sensors["contact_forces_door_x5_link4"] = ContactSensor(self.cfg.contact_forces_door_x5_link4)
        self.scene.sensors["contact_forces_door_x5_link5"] = ContactSensor(self.cfg.contact_forces_door_x5_link5)
        self.scene.sensors["contact_forces_door_x5_camera"] = ContactSensor(self.cfg.contact_forces_door_x5_camera)
        # Self-collision penalty over the franka arm, x5/arx arm, and base -- grouped into 3
        # multi-body sensors (franka / x5 / base) to keep the PhysX contact-view count low.
        for _name in SELF_COLLISION_SENSOR_NAMES:
            self.scene.sensors[_name] = ContactSensor(getattr(self.cfg, _name))
        # add lights
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)    

    def _make_env_buffer_dict(self, keys):
        return {key: torch.zeros((self.num_envs, 1), device=self.device) for key in keys}

    def _custom_param_upper_limit(self, group: str, name: str) -> float:
        return float(self.cfg.adr_custom_cfg_dict[group][name][1])

    def _current_custom_param(self, group: str, name: str) -> float:
        if not self._adr_enabled:
            return 0.0
        return self.dooropening_adr.get_custom_param_value(group, name)

    def _current_event_param(self, term_name: str, param_name: str):
        return self.event_manager.get_term_cfg(term_name).params[param_name]

    def _current_door_handle_effort_limit_range(self) -> tuple[float, float]:
        if not self._adr_enabled:
            effort = float(self.cfg.door_handle_effort_limit_sim)
            return effort, effort
        effort_limits = self._current_event_param(
            "door_hinge_joint_effort_limit", "effort_limit_distribution_params"
        )
        return float(effort_limits[0]), float(effort_limits[1])

    def _current_action_latency_bounds(self) -> tuple[int, int]:
        """Current per-env action-latency sampling bounds, in env/control steps.

        The lower bound is fixed at the configured starting latency; the upper bound ramps with
        ADR from the starting latency up to the configured max. With ADR disabled the latency is
        pinned to the starting value.
        """
        latency_range = self.cfg.adr_custom_cfg_dict["action_latency"]["latency_steps"]
        min_lag = max(1, int(round(float(latency_range[0]))))
        current_max = self._current_custom_param("action_latency", "latency_steps")
        max_lag = max(min_lag, int(round(current_max)))
        max_lag = min(max_lag, self._max_action_latency)
        return min_lag, max_lag

    def _refresh_nominal_door_joint_gains(self, env_ids: torch.Tensor | None = None):
        if env_ids is None:
            self._door_nominal_joint_stiffness.copy_(self.door.data.joint_stiffness)
            self._door_nominal_joint_damping.copy_(self.door.data.joint_damping)
            return
        self._door_nominal_joint_stiffness[env_ids] = self.door.data.joint_stiffness[env_ids]
        self._door_nominal_joint_damping[env_ids] = self.door.data.joint_damping[env_ids]

    def _sample_door_handle_effort_limits(self, env_ids: torch.Tensor):
        effort_min, effort_max = self._current_door_handle_effort_limit_range()
        if effort_max < effort_min:
            raise ValueError(
                f"Door handle effort ADR range must satisfy min <= max, got min={effort_min}, max={effort_max}."
            )
        if effort_max == effort_min:
            self._door_handle_effort_limits[env_ids, 0] = effort_min
            return
        self._door_handle_effort_limits[env_ids, 0] = effort_min + (effort_max - effort_min) * torch.rand(
            len(env_ids), device=self.device
        )

    def _apply_door_handle_effort_limits(self, env_ids: torch.Tensor):
        self.door.write_joint_effort_limit_to_sim(
            self._door_handle_effort_limits[env_ids],
            joint_ids=[self._door_hinge_joint_idx],
            env_ids=env_ids,
        )

    def _apply_door_latch_settings(self, env_ids: torch.Tensor):
        set_door_latch_state(
            self.door,
            env_ids=env_ids,
            locked=self._door_latch_is_locked[env_ids],
            nominal_joint_stiffness=self._door_nominal_joint_stiffness,
            nominal_joint_damping=self._door_nominal_joint_damping,
            unlocked_panel_effort_limit=self._door_panel_effort_limits,
        )

    def _reset_door_latch(self, env_ids: torch.Tensor, door_joint_pos: torch.Tensor):
        """Initialize latch state from each reset pose and apply its drive settings once."""
        panel_closed = door_joint_pos[:, self._door_board_joint_idx].abs() < 0.05
        handle_below_threshold = (
            door_joint_pos[:, self._door_hinge_joint_idx].abs()
            < self._door_latch_hinge_threshold_rad[env_ids]
        )
        self._door_latch_is_locked[env_ids] = panel_closed & handle_below_threshold
        self._apply_door_latch_settings(env_ids)

    def _update_door_latch(self):
        """Unlock environments once when their handle crosses its episode-fixed threshold."""
        crossed = self._door_latch_is_locked & (
            self.door.data.joint_pos[:, self._door_hinge_joint_idx].abs()
            >= self._door_latch_hinge_threshold_rad
        )
        unlocked_ids = torch.nonzero(crossed, as_tuple=False).flatten()
        if unlocked_ids.numel() == 0:
            return
        self._door_latch_is_locked[unlocked_ids] = False
        self._apply_door_latch_settings(unlocked_ids)

    def _current_door_panel_effort_limit_range(self) -> tuple[float, float]:
        start_range = self.cfg.door_panel_effort_limit_start_range_nm
        if not self._adr_enabled:
            return float(start_range[0]), float(start_range[1])
        interpolated = self.dooropening_adr.get_interpolated_range(
            start_range, self.cfg.door_panel_effort_limit_range_nm
        )
        return float(interpolated[0]), float(interpolated[1])

    def _sample_door_panel_effort_limits(self, env_ids: torch.Tensor):
        # The sampled cap is applied to simulator state by _reset_door_latch and on latch transition.
        effort_min, effort_max = self._current_door_panel_effort_limit_range()
        if effort_max < effort_min:
            raise ValueError(
                f"Door panel effort ADR range must satisfy min <= max, got min={effort_min}, max={effort_max}."
            )
        if effort_max == effort_min:
            self._door_panel_effort_limits[env_ids, 0] = effort_min
            return
        self._door_panel_effort_limits[env_ids, 0] = effort_min + (effort_max - effort_min) * torch.rand(
            len(env_ids), device=self.device
        )

    def _compute_curriculum_progress(self, progress_total: float) -> float:
        progress_total = max(float(progress_total), 1.0)
        return min(float(self._get_curriculum_step_count()) / progress_total, 1.0)

    def _mean_completed_metric(self, values) -> float | None:
        if not values:
            return None
        return float(sum(values) / len(values))

    def _update_last_frame_tracker(self):
        if self.ref_motion_lib is None:
            return
        current_frame_idx = torch.clamp(
            self.ref_motion_lib.frame_idx.to(device=self.device, dtype=torch.float32),
            max=self.success_frame_idx,
        )
        self.episode_reached_last_frame |= current_frame_idx >= self.success_frame_idx

    def _get_reached_last_frame_mask(self) -> torch.Tensor:
        if self.ref_motion_lib is None:
            return torch.zeros_like(self.episode_length_buf, dtype=torch.bool)
        current_frame_idx = torch.clamp(
            self.ref_motion_lib.frame_idx.to(device=self.device, dtype=torch.float32),
            max=self.success_frame_idx,
        )
        return current_frame_idx >= self.success_frame_idx

    def _base_dist_past_door(self, base_x_joint: torch.Tensor) -> torch.Tensor:
        """Signed distance the base has moved PAST the door plane, from the base_x JOINT value.
        base_x GROWS as the robot drives toward/through the door (verified from traj.pkl: ~0 at spawn
        -> ~1.5 for pull, ~2.5 for push), i.e. base world x = ROBOT_INITIAL_POS.x - base_x_joint. So
        dist_past = DOOR_INITIAL_POS.x - world_x = base_x_joint + (DOOR_INITIAL_POS.x - ROBOT_INITIAL_POS.x)
        = base_x_joint - 1.0 here (positive => past the door on the far side)."""
        return base_x_joint + self._door_minus_robot_x

    def _get_is_push_env(self) -> torch.Tensor:
        """Per-env push flag as float [num_envs] (1.0 = push, 0.0 = pull), inferred the same way as
        _far_side_target (push refs traverse far past the door). Static per assignment -> cached.

        Gates the direction-specific handle rewards: the new palm-handle reward is push-only, the old
        finger-inclusive hinge_contact reward is pull-only, so the pull pipeline is unchanged.
        """
        cached = getattr(self, "_is_push_env_cached", None)
        if cached is not None:
            return cached
        if self.motion_final_base_rel_x is None:
            is_push = torch.zeros(self.num_envs, device=self.device)
        else:
            env_motion_idx = self.ref_motion_lib.env_to_file_map.to(device=self.device, dtype=torch.long)
            ref_final_base_x_joint = self.motion_final_base_rel_x[env_motion_idx]
            ref_dist_past = self._base_dist_past_door(ref_final_base_x_joint)
            is_push = (ref_dist_past > float(self.cfg.success_far_push_ref_dist)).to(dtype=torch.float32)
        self._is_push_env_cached = is_push.reshape(self.num_envs)
        return self._is_push_env_cached

    def _update_success_metrics(self):
        self._update_last_frame_tracker()

        done_mask = torch.nonzero(self.reset_buf, as_tuple=False).squeeze(-1)
        if done_mask.numel() > 0:
            # Task success = the robot reached the last reference frame during the episode.
            episode_successes_tensor = self.episode_reached_last_frame[done_mask].to(dtype=torch.float32)
            episode_successes = episode_successes_tensor.detach().cpu().tolist()
            self.completed_successes.extend(float(value) for value in episode_successes)
            # Persist for a distillation/eval loop to read after env.step() (survives _reset_idx).
            self.last_success[done_mask] = episode_successes_tensor
            done_family_ids = self.env_family_ids[done_mask].detach().cpu().tolist()
            for family_id, value in zip(done_family_ids, episode_successes):
                family_name = DOOR_FAMILY_NAMES[int(family_id)]
                self.completed_successes_by_family[family_name].append(float(value))
            # Record whether each COMPLETED rollout had any x5-arm / franka-box door collision.
            self.completed_x5_collisions.extend(
                self.episode_x5_collided[done_mask].to(dtype=torch.float32).detach().cpu().tolist()
            )
            self.completed_franka_box_collisions.extend(
                self.episode_franka_box_collided[done_mask].to(dtype=torch.float32).detach().cpu().tolist()
            )

        success_rate = self._mean_completed_metric(self.completed_successes)
        if success_rate is not None:
            self.extras["success/success_rate"] = success_rate
        # Fraction of completed rollouts that experienced ANY x5-arm / franka-box door collision.
        x5_collision_rate = self._mean_completed_metric(self.completed_x5_collisions)
        if x5_collision_rate is not None:
            self.extras["fail/x5_collision_episode_rate"] = x5_collision_rate
        franka_box_collision_rate = self._mean_completed_metric(self.completed_franka_box_collisions)
        if franka_box_collision_rate is not None:
            self.extras["fail/franka_box_collision_episode_rate"] = franka_box_collision_rate

        for family_id, family_name in enumerate(DOOR_FAMILY_NAMES):
            family_success_rate = self._mean_completed_metric(self.completed_successes_by_family[family_name])
            if family_success_rate is not None:
                self.extras[f"success/family_success_rate/{family_name}"] = family_success_rate

    def _log_dr_metrics(self):
        step_count = self._get_curriculum_step_count()
        if step_count % self._dr_metrics_interval != 0:
            return

        progress = self._compute_curriculum_progress(self.adr_reset_progress_total)
        scheduled_increment = int(progress * self.cfg.num_adr_increments)
        scheduled_increment = max(self.cfg.starting_adr_increments, scheduled_increment)
        scheduled_increment = min(self.cfg.num_adr_increments, scheduled_increment)

        robot_stiffness = self._current_event_param(
            "robot_joint_stiffness_and_damping", "stiffness_distribution_params"
        )
        robot_damping = self._current_event_param(
            "robot_joint_stiffness_and_damping", "damping_distribution_params"
        )
        board_stiffness = self._current_event_param(
            "door_board_joint_stiffness_and_damping", "stiffness_distribution_params"
        )
        board_damping = self._current_event_param(
            "door_board_joint_stiffness_and_damping", "damping_distribution_params"
        )
        hinge_stiffness = self._current_event_param(
            "door_hinge_joint_stiffness_and_damping", "stiffness_distribution_params"
        )
        hinge_damping = self._current_event_param(
            "door_hinge_joint_stiffness_and_damping", "damping_distribution_params"
        )
        board_friction = self._current_event_param(
            "door_board_joint_friction", "friction_distribution_params"
        )
        handle_effort_min, handle_effort_max = self._current_door_handle_effort_limit_range()
        panel_effort_min, panel_effort_max = self._current_door_panel_effort_limit_range()

        self.extras["dr/increment"] = float(self.dooropening_adr.increment_counter)
        # Log the two PD-target ADR schedules directly. These scales are distinct
        # from the sampled bias/noise values and make the ramp visible in W&B.
        self.extras["dr/pd_target_arm_bias_scale"] = float(
            self._current_custom_param("pd_targets", "arm_target_bias_scale")
        )
        self.extras["dr/pd_target_arm_step_noise_scale"] = float(
            self._current_custom_param("pd_targets", "arm_target_step_noise_scale")
        )
        self.extras["dr/robot_stiffness_min"] = float(robot_stiffness[0])
        self.extras["dr/robot_stiffness_max"] = float(robot_stiffness[1])
        self.extras["dr/robot_damping_min"] = float(robot_damping[0])
        self.extras["dr/robot_damping_max"] = float(robot_damping[1])
        self.extras["dr/door_board_stiffness_min"] = float(board_stiffness[0])
        self.extras["dr/door_board_stiffness_max"] = float(board_stiffness[1])
        self.extras["dr/door_board_damping_min"] = float(board_damping[0])
        self.extras["dr/door_board_damping_max"] = float(board_damping[1])
        self.extras["dr/door_hinge_stiffness_min"] = float(hinge_stiffness[0])
        self.extras["dr/door_hinge_stiffness_max"] = float(hinge_stiffness[1])
        self.extras["dr/door_hinge_damping_min"] = float(hinge_damping[0])
        self.extras["dr/door_hinge_damping_max"] = float(hinge_damping[1])
        self.extras["dr/door_handle_effort_limit_min"] = float(handle_effort_min)
        self.extras["dr/door_handle_effort_limit_max"] = float(handle_effort_max)
        self.extras["dr/door_board_friction_min"] = float(board_friction[0])
        self.extras["dr/door_board_friction_max"] = float(board_friction[1])
        self.extras["dr/door_panel_effort_limit_min"] = float(panel_effort_min)
        self.extras["dr/door_panel_effort_limit_max"] = float(panel_effort_max)

        self.extras["dr_limit/spawn_arm_joint_pos_noise"] = self._current_custom_param("robot_spawn", "arm_joint_pos_noise")
        self.extras["dr_limit/obs_arm_joint_pos_noise"] = self._current_custom_param(
            "robot_state_noise", "arm_joint_pos_noise"
        )
        self.extras["dr_limit/obs_arm_joint_vel_noise"] = self._current_custom_param(
            "robot_state_noise", "arm_joint_vel_noise"
        )
        self.extras["dr_limit/door_handle_effort_limit_min"] = handle_effort_min
        self.extras["dr_limit/door_handle_effort_limit_max"] = handle_effort_max
        action_latency_min, action_latency_max = self._current_action_latency_bounds()
        self.extras["dr_limit/action_latency_steps_min"] = float(action_latency_min)
        self.extras["dr_limit/action_latency_steps_max"] = float(action_latency_max)
        self.extras["dr_limit/action_latency_steps_mean"] = self._action_latency_buf.float().mean().item()

        # The Franka effort-limit events use fixed uniform bounds (not the ADR
        # increment schedule). Log both those bounds and, below, the limits
        # actually sampled/applied across environments.
        for group, event_name in (
            ("1_4", "franka_effort_limit_1_4"),
            ("5_7", "franka_effort_limit_5_7"),
        ):
            effort_min, effort_max = self._current_event_param(
                event_name, "effort_limit_distribution_params"
            )
            self.extras[f"dr_limit/franka_effort_limit_{group}_min"] = float(effort_min)
            self.extras[f"dr_limit/franka_effort_limit_{group}_max"] = float(effort_max)

        if not self._log_verbose_dr_metrics:
            return

        board_nominal_stiffness = self._door_nominal_joint_stiffness[:, self._door_board_joint_idx]
        board_nominal_damping = self._door_nominal_joint_damping[:, self._door_board_joint_idx]
        hinge_nominal_stiffness = self._door_nominal_joint_stiffness[:, self._door_hinge_joint_idx]
        hinge_nominal_damping = self._door_nominal_joint_damping[:, self._door_hinge_joint_idx]

        # self.extras["dr_sample/spawn_arm_joint_pos_noise_mean"] = self.robot_spawn_noise_widths["arm_joint_pos_noise"].mean().item()
        # self.extras["dr_sample/obs_arm_joint_pos_noise_mean"] = self.robot_state_noise_widths[
        #     "arm_joint_pos_noise"
        # ].mean().item()
        # self.extras["dr_sample/obs_arm_joint_vel_noise_mean"] = self.robot_state_noise_widths[
        #     "arm_joint_vel_noise"
        # ].mean().item()
        self.extras["dr_sample/door_board_stiffness_mean"] = board_nominal_stiffness.mean().item()
        self.extras["dr_sample/door_board_stiffness_min"] = board_nominal_stiffness.min().item()
        self.extras["dr_sample/door_board_stiffness_max"] = board_nominal_stiffness.max().item()
        self.extras["dr_sample/door_board_damping_mean"] = board_nominal_damping.mean().item()
        self.extras["dr_sample/door_board_damping_min"] = board_nominal_damping.min().item()
        self.extras["dr_sample/door_board_damping_max"] = board_nominal_damping.max().item()
        self.extras["dr_sample/door_hinge_stiffness_mean"] = hinge_nominal_stiffness.mean().item()
        self.extras["dr_sample/door_hinge_stiffness_min"] = hinge_nominal_stiffness.min().item()
        self.extras["dr_sample/door_hinge_stiffness_max"] = hinge_nominal_stiffness.max().item()
        self.extras["dr_sample/door_hinge_damping_mean"] = hinge_nominal_damping.mean().item()
        self.extras["dr_sample/door_hinge_damping_min"] = hinge_nominal_damping.min().item()
        self.extras["dr_sample/door_hinge_damping_max"] = hinge_nominal_damping.max().item()
        self.extras["dr_sample/door_handle_effort_limit_mean"] = self._door_handle_effort_limits.mean().item()
        self.extras["dr_sample/door_handle_effort_limit_min"] = self._door_handle_effort_limits.min().item()
        self.extras["dr_sample/door_handle_effort_limit_max"] = self._door_handle_effort_limits.max().item()
        franka_effort_limits = self.robot.data.joint_effort_limits[:, self._robot_arm_dof_idx]
        for group, limits in (("1_4", franka_effort_limits[:, :4]), ("5_7", franka_effort_limits[:, 4:])):
            self.extras[f"dr_sample/franka_effort_limit_{group}_mean"] = limits.mean().item()
            self.extras[f"dr_sample/franka_effort_limit_{group}_min"] = limits.min().item()
            self.extras[f"dr_sample/franka_effort_limit_{group}_max"] = limits.max().item()
        # Actually-applied panel (joint_1) Coulomb friction coefficient in the sim -- proves the
        # door_board_joint_friction EventTerm is taking effect (nonzero once ADR ramps in).
        board_applied_friction = self.door.data.joint_friction_coeff[:, self._door_board_joint_idx]
        self.extras["dr_sample/door_board_friction_mean"] = board_applied_friction.mean().item()
        self.extras["dr_sample/door_board_friction_min"] = board_applied_friction.min().item()
        self.extras["dr_sample/door_board_friction_max"] = board_applied_friction.max().item()
        # Per-env panel effort-limit cap applied at reset/unlatch.
        self.extras["dr_sample/door_panel_effort_limit_mean"] = self._door_panel_effort_limits.mean().item()
        self.extras["dr_sample/door_panel_effort_limit_min"] = self._door_panel_effort_limits.min().item()
        self.extras["dr_sample/door_panel_effort_limit_max"] = self._door_panel_effort_limits.max().item()

    def _update_adr_ranges(self):
        if not self._adr_enabled:
            return

        progress = self._compute_curriculum_progress(self.adr_reset_progress_total)
        target_increment = int(progress * self.cfg.num_adr_increments)
        target_increment = max(self.cfg.starting_adr_increments, target_increment)
        target_increment = min(self.cfg.num_adr_increments, target_increment)
        if target_increment != self.dooropening_adr.increment_counter:
            self.dooropening_adr.set_num_increments(target_increment)

    def _sample_reset_randomization(self, env_ids: torch.Tensor):
        num_ids = len(env_ids)

        # Sample per-env widths and biases once at reset, then reuse them during the whole episode.
        for key in self.robot_spawn_noise_widths:
            value = self._current_custom_param("robot_spawn", key)
            self.robot_spawn_noise_widths[key][env_ids, 0] = value * torch.rand(num_ids, device=self.device)

        for key in self.robot_state_noise_widths:
            value = self._current_custom_param("robot_state_noise", key)
            self.robot_state_noise_widths[key][env_ids, 0] = value * torch.rand(num_ids, device=self.device)

        for key in self.robot_state_biases:
            value = self._current_custom_param("robot_state_noise", key)
            width = value * torch.rand(num_ids, device=self.device)
            self.robot_state_biases[key][env_ids, 0] = width * (torch.rand(num_ids, device=self.device) - 0.5)

        for key in self.door_state_noise_widths:
            value = self._current_custom_param("door_state_noise", key)
            self.door_state_noise_widths[key][env_ids, 0] = value * torch.rand(num_ids, device=self.device)

        for key in self.door_state_biases:
            value = self._current_custom_param("door_state_noise", key)
            width = value * torch.rand(num_ids, device=self.device)
            self.door_state_biases[key][env_ids, 0] = width * (torch.rand(num_ids, device=self.device) - 0.5)

        for key in self.student_joint_pos_noise_widths:
            self.student_joint_pos_noise_widths[key][env_ids, 0] = self._custom_param_upper_limit(
                "robot_state_noise", key
            )

        for key in self.student_joint_pos_biases:
            bias_limit = self._custom_param_upper_limit("robot_state_noise", key)
            self.student_joint_pos_biases[key][env_ids, 0] = bias_limit * (
                torch.rand(num_ids, device=self.device) - 0.5
            )

        min_lag, max_lag = self._current_action_latency_bounds()
        self._action_latency_buf[env_ids] = torch.randint(
            min_lag, max_lag + 1, (num_ids,), device=self.device
        )

    def _uniform_noise_from_buffers(
        self,
        values: torch.Tensor,
        width_buffers: dict[str, torch.Tensor],
        width_key: str,
        bias_buffers: dict[str, torch.Tensor] | None = None,
        bias_key: str | None = None,
    ):
        width = width_buffers[width_key]
        while width.dim() < values.dim():
            width = width.unsqueeze(-1)
        noise = width * 2.0 * (torch.rand_like(values) - 0.5)
        if bias_key is None:
            return values + noise
        if bias_buffers is None:
            raise RuntimeError("Bias buffers must be provided when bias_key is set.")
        bias = bias_buffers[bias_key]
        while bias.dim() < values.dim():
            bias = bias.unsqueeze(-1)
        return values + noise + bias

    def _uniform_noise_like(self, values: torch.Tensor, width_key: str, bias_key: str | None = None):
        return self._uniform_noise_from_buffers(
            values,
            width_buffers=self.robot_state_noise_widths,
            width_key=width_key,
            bias_buffers=self.robot_state_biases,
            bias_key=bias_key,
        )

    def _uniform_door_noise_like(self, values: torch.Tensor, width_key: str, bias_key: str | None = None):
        return self._uniform_noise_from_buffers(
            values,
            width_buffers=self.door_state_noise_widths,
            width_key=width_key,
            bias_buffers=self.door_state_biases,
            bias_key=bias_key,
        )

    @staticmethod
    def _normalize_quat(quat: torch.Tensor) -> torch.Tensor:
        quat_norm = torch.linalg.vector_norm(quat, dim=-1, keepdim=True).clamp_min(1.0e-6)
        return quat / quat_norm

    def get_student_joint_pos_obs(self, use_noise: bool = False) -> torch.Tensor:
        joint_pos = self.robot.data.joint_pos
        if not use_noise:
            return joint_pos

        student_joint_pos = joint_pos.clone()
        student_joint_pos[:, self._robot_base_rot_dof_idx] = self._uniform_noise_from_buffers(
            student_joint_pos[:, self._robot_base_rot_dof_idx],
            width_buffers=self.student_joint_pos_noise_widths,
            width_key="base_rot_joint_pos_noise",
            bias_buffers=self.student_joint_pos_biases,
            bias_key="base_rot_joint_pos_bias",
        )
        student_joint_pos[:, self._robot_base_xy_dof_idx] = self._uniform_noise_from_buffers(
            student_joint_pos[:, self._robot_base_xy_dof_idx],
            width_buffers=self.student_joint_pos_noise_widths,
            width_key="base_xy_joint_pos_noise",
            bias_buffers=self.student_joint_pos_biases,
            bias_key="base_xy_joint_pos_bias",
        )
        student_joint_pos[:, self._robot_arm_dof_idx] = self._uniform_noise_from_buffers(
            student_joint_pos[:, self._robot_arm_dof_idx],
            width_buffers=self.student_joint_pos_noise_widths,
            width_key="arm_joint_pos_noise",
            bias_buffers=self.student_joint_pos_biases,
            bias_key="arm_joint_pos_bias",
        )
        student_joint_pos[:, self._robot_arx_dof_idx] = self._uniform_noise_from_buffers(
            student_joint_pos[:, self._robot_arx_dof_idx],
            width_buffers=self.student_joint_pos_noise_widths,
            width_key="arm_joint_pos_noise",
            bias_buffers=self.student_joint_pos_biases,
            bias_key="arm_joint_pos_bias",
        )
        # The gripper DOF is left clean on purpose (see student_joint_pos_noise_widths).
        return student_joint_pos

    def get_student_base_joint_vel_obs(self, use_noise: bool = False) -> torch.Tensor:
        base_joint_vel = self.robot.data.joint_vel[:, self._robot_base_dof_idx]
        if not use_noise:
            return base_joint_vel

        noisy_base_joint_vel = base_joint_vel.clone()
        noisy_base_joint_vel[:, self._target_base_rot_slice] = self._uniform_noise_from_buffers(
            noisy_base_joint_vel[:, self._target_base_rot_slice],
            width_buffers=self.robot_state_noise_widths,
            width_key="base_rot_joint_vel_noise",
            bias_buffers=self.robot_state_biases,
            bias_key="base_rot_joint_vel_bias",
        )
        noisy_base_joint_vel[:, self._target_base_xy_slice] = self._uniform_noise_from_buffers(
            noisy_base_joint_vel[:, self._target_base_xy_slice],
            width_buffers=self.robot_state_noise_widths,
            width_key="base_xy_joint_vel_noise",
            bias_buffers=self.robot_state_biases,
            bias_key="base_xy_joint_vel_bias",
        )
        return noisy_base_joint_vel

    def _apply_spawn_noise(self, env_ids: torch.Tensor):
        # Reset disturbance is applied around the reference motion state, with separate scales for
        # base and arm. The gripper DOF is spawned exactly on the reference opening: its whole
        # travel is 0.04 m, so any meaningful perturbation would randomize it open-to-closed.
        base_xy_noise = self.robot_spawn_noise_widths["base_xy_joint_pos_noise"][env_ids] * (
            2.0 * torch.rand((len(env_ids), len(self._robot_base_xy_dof_idx)), device=self.device) - 1.0
        )
        base_rot_noise = self.robot_spawn_noise_widths["base_rot_joint_pos_noise"][env_ids] * (
            2.0 * torch.rand((len(env_ids), 1), device=self.device) - 1.0
        )
        arm_noise = self.robot_spawn_noise_widths["arm_joint_pos_noise"][env_ids] * (
            2.0 * torch.rand((len(env_ids), len(self._robot_arm_dof_idx)), device=self.device) - 1.0
        )
        self.joint_pos[env_ids[:, None], self._robot_base_xy_dof_idx[None, :]] += base_xy_noise
        self.joint_pos[env_ids[:, None], self._robot_base_rot_dof_idx[None, :]] += base_rot_noise
        self.joint_pos[env_ids[:, None], self._robot_arm_dof_idx[None, :]] += arm_noise
        if not self.fixed_arx_pose:
            arx_noise = self.robot_spawn_noise_widths["arm_joint_pos_noise"][env_ids] * (
                2.0 * torch.rand((len(env_ids), len(self._robot_arx_dof_idx)), device=self.device) - 1.0
            )
            self.joint_pos[env_ids[:, None], self._robot_arx_dof_idx[None, :]] += arx_noise

        self.joint_pos[env_ids[:, None], self._robot_dof_idx[None, :]] = torch.clamp(
            self.joint_pos[env_ids[:, None], self._robot_dof_idx[None, :]],
            self.robot_dof_lower_limits[None, :],
            self.robot_dof_upper_limits[None, :],
        )

    def _get_policy_target_noise(self):
        target_noise = torch.zeros_like(self.robot_dof_targets)
        base_xy_target_noise = self._current_custom_param("pd_targets", "base_xy_target_noise")
        base_rot_target_noise = self._current_custom_param("pd_targets", "base_rot_target_noise")
        target_noise[:, self._target_base_xy_slice] = base_xy_target_noise * (
            2.0 * torch.rand_like(target_noise[:, self._target_base_xy_slice]) - 1.0
        )
        target_noise[:, self._target_base_rot_slice] = base_rot_target_noise * (
            2.0 * torch.rand_like(target_noise[:, self._target_base_rot_slice]) - 1.0
        )
        target_noise[:, self._target_arm_slice] = (
            self._episode_arm_target_bias + self._arm_target_step_noise
        )
        # No gripper-target noise: the commanded opening is a single actuator setpoint and the old
        # per-substep perturbation was ~12% of the whole 0.04 m stroke.
        return target_noise

    def _scale_actions(self, actions: torch.Tensor) -> torch.Tensor:
        if actions.ndim != 2 or actions.shape[-1] != self.num_policy_actions:
            raise RuntimeError(
                f"Expected policy action shape [N, {self.num_policy_actions}], got {tuple(actions.shape)}."
            )
        clamped_actions = actions.clamp(-1.0, 1.0)
        scaled_actions = torch.zeros(
            (actions.shape[0], self.num_robot_actions),
            device=actions.device,
            dtype=actions.dtype,
        )
        scaled_actions[:, self._target_base_rot_slice.start : self._target_base_xy_slice.stop] = (
            clamped_actions[:, self._policy_base_rot_slice.start : self._policy_base_xy_slice.stop]
            * self.cfg.base_action_scale
        )
        scaled_actions[:, self._target_arm_slice] = (
            clamped_actions[:, self._policy_arm_slice] * self.cfg.arm_action_scale
        )
        scaled_actions[:, self._target_finger_slice] = (
            clamped_actions[:, self._policy_finger_slice] * self.cfg.finger_action_scale
        )
        return scaled_actions

    def base_target_from_scaled_actions(self, scaled_base_actions: torch.Tensor) -> torch.Tensor:
        """Base PD targets: clean measured base pose + dt * scaled velocity action."""
        base_stop = self._target_base_xy_slice.stop
        # CLEAN base pose: robot.data.joint_pos is the raw physics state. Every noisy variant is a
        # .clone() made for the observation only (_build_observations' policy_joint_pos,
        # get_student_joint_pos_obs(use_noise=True)), so nothing writes noise back here. The command
        # must integrate on truth -- feeding it the observation noise would inject an error the sim
        # PD sees but hardware's never does, and it would random-walk the base target.
        q_base = self.robot.data.joint_pos[:, self._robot_base_dof_idx]
        targets = q_base + self.dt * scaled_base_actions
        return torch.clamp(
            targets,
            self.robot_dof_lower_limits[:base_stop],
            self.robot_dof_upper_limits[:base_stop],
        )

    def arm_target_windup_envelope(self) -> torch.Tensor:
        """Maximum allowed target error from measured arm position for each joint."""
        return torch.tensor(
            [0.152930, 0.152930, 0.152930, 0.152930, 0.082317, 0.082317, 0.259616],
            device=self.device,
        )

    def clamp_arm_target_to_effort_envelope(self, arm_targets: torch.Tensor) -> torch.Tensor:
        """Keep the integrated PD target within the arm effort envelope around measured q."""
        envelope = self.arm_target_windup_envelope()
        arm_q = self.robot.data.joint_pos[:, self._robot_arm_dof_idx]
        return torch.clamp(arm_targets, arm_q - envelope, arm_q + envelope)

    def clamp_arm_target_to_distillation_limits(self, arm_targets: torch.Tensor) -> torch.Tensor:
        """Keep every Franka PD command within the configured soft-limit margin."""
        if float(self.cfg.distillation_arm_pd_target_limit_margin_ratio) <= 0.0:
            return arm_targets
        return torch.clamp(
            arm_targets,
            self._distillation_arm_pd_target_lower,
            self._distillation_arm_pd_target_upper,
        )

    def _pin_gripper_target_open(self, target_tensor: torch.Tensor) -> torch.Tensor:
        if not self.fixed_open_gripper or self.num_finger_joints <= 0:
            return target_tensor
        pinned = target_tensor.clone()
        pinned[:, self._target_finger_slice] = torch.clamp(
            torch.as_tensor(GRIPPER_OPEN_WIDTH, device=target_tensor.device, dtype=target_tensor.dtype),
            self.robot_dof_lower_limits[self._target_finger_slice],
            self.robot_dof_upper_limits[self._target_finger_slice],
        )
        return pinned

    def _pin_arx_targets_to_fixed_pose(self, target_tensor: torch.Tensor) -> torch.Tensor:
        if not self.fixed_arx_pose or self.num_arx_joints <= 0:
            return target_tensor
        pinned_targets = target_tensor.clone()
        pinned_targets[:, self._target_arx_slice] = self._robot_arx_tuck_joint_pos_target.to(target_tensor).unsqueeze(0)
        return pinned_targets

    def _enforce_fixed_arx_joint_state(self):
        if not self.fixed_arx_pose or self.num_arx_joints <= 0:
            return
        arx_joint_pos = self._robot_arx_tuck_joint_pos_target.to(self.joint_pos).unsqueeze(0).expand(self.num_envs, -1)
        arx_joint_vel = torch.zeros_like(arx_joint_pos)
        self.joint_pos[:, self._robot_arx_dof_idx] = arx_joint_pos
        self.joint_vel[:, self._robot_arx_dof_idx] = arx_joint_vel
        self.robot_dof_targets[:, self._target_arx_slice] = arx_joint_pos
        self.applied_robot_dof_targets[:, self._target_arx_slice] = arx_joint_pos
        self.robot.write_joint_state_to_sim(arx_joint_pos, arx_joint_vel, joint_ids=self._robot_arx_dof_idx)

    def _enforce_fixed_camera_joint_state(self):
        # Hold the non-arx camera (x5) joints rigidly at their default pose so the wrist-mounted
        # camera viewpoint stays steady. These joints are outside the policy action/observation
        # accounting, so this never touches joint actuation commanding for the policy.
        if not self.fixed_arx_pose or self.num_extra_camera_joints <= 0:
            return
        cam_joint_pos = self._robot_extra_camera_default_pos.to(self.joint_pos).unsqueeze(0).expand(self.num_envs, -1)
        cam_joint_vel = torch.zeros_like(cam_joint_pos)
        self.joint_pos[:, self._robot_extra_camera_dof_idx] = cam_joint_pos
        self.joint_vel[:, self._robot_extra_camera_dof_idx] = cam_joint_vel
        self.robot.write_joint_state_to_sim(cam_joint_pos, cam_joint_vel, joint_ids=self._robot_extra_camera_dof_idx)
        self.robot.set_joint_position_target(cam_joint_pos, joint_ids=self._robot_extra_camera_dof_idx)

    def _apply_action_latency(self, new_targets: torch.Tensor) -> torch.Tensor:
        """Return the target to apply this step after a per-env action delay, then record the new one.

        ``_action_target_history[:, k]`` holds the target computed ``k + 1`` steps ago, so the target
        applied for an env with latency ``L`` is ``_action_target_history[:, L - 1]``. After reading it
        out, the freshly computed ``new_targets`` is pushed to the front of the history and the oldest
        entry is dropped.
        """
        lag_idx = (self._action_latency_buf - 1).clamp(0, self._max_action_latency - 1)
        env_idx = torch.arange(self.num_envs, device=self.device)
        applied = self._action_target_history[env_idx, lag_idx]
        self._action_target_history = torch.cat(
            [new_targets.unsqueeze(1), self._action_target_history[:, :-1]], dim=1
        )
        return applied

    def _pre_physics_step(self, actions: torch.Tensor):
        arm_step_noise_scale = float(
            self._current_custom_param("pd_targets", "arm_target_step_noise_scale")
        )
        self._arm_target_step_noise = arm_step_noise_scale * self._arm_target_step_noise_max * (
            2.0 * torch.rand_like(self._arm_target_step_noise) - 1.0
        )

        # Jerk penalty: the SECOND difference of the CLAMPED action, a_t - 2*a_(t-1) + a_(t-2), in
        # the same bounded [-1, 1] units the policy actually commands in. Zero for a constant action
        # OR a constant rate of change (a steady ramp is NOT penalized, unlike a first-difference
        # action-rate term); only an actual change in rate -- an accel/decel kink, and especially a
        # sign-flipping oscillation -- costs anything. Computed here (not in _compute_penalties)
        # because this is the one place that sees actions from consecutive steps -- self.scaled_actions
        # below is already physical units and integrated into a target, so it no longer isolates the
        # policy's own output shape from the PD dynamics it's driving.
        clamped_actions = actions.clamp(-1.0, 1.0)
        jerk = clamped_actions - 2.0 * self._prev_action + self._prev_prev_action
        self._action_jerk_penalty = jerk.pow(2).sum(dim=-1)
        # Penalize command magnitude across the complete policy action vector: base, arm, and fingers.
        self._action_magnitude_penalty = clamped_actions.pow(2).sum(dim=-1)
        self._prev_prev_action = self._prev_action
        self._prev_action = clamped_actions.detach().clone()

        # Base is re-anchored on measured q; arm delta accumulates on the previous PD target.
        self.scaled_actions = self._scale_actions(actions)
        targets = self.robot_dof_targets + self.dt * self.scaled_actions
        base_stop = self._target_base_xy_slice.stop
        targets[:, :base_stop] = self.base_target_from_scaled_actions(self.scaled_actions[:, :base_stop])
        targets[:, self._target_arm_slice] = self.clamp_arm_target_to_effort_envelope(
            targets[:, self._target_arm_slice]
        )
        targets[:, self._target_arm_slice] = self.clamp_arm_target_to_distillation_limits(
            targets[:, self._target_arm_slice]
        )
        targets = self._pin_arx_targets_to_fixed_pose(targets)
        targets = self._pin_gripper_target_open(targets)
        # NOTE: no explicit contact-sensor update() here. This runs BEFORE the physics step, so it
        # could only ever refresh last step's contacts, and scene.update() (called by
        # DirectRLEnv.step on every decimation substep) re-marks them outdated immediately after.
        # The reward/termination code reads `sensor.data.*` post-step, which pulls fresh buffers on
        # demand. Updating here just bought an extra PhysX readback + CUDA sync per sensor per step.
        self.robot_dof_targets[:] = torch.clamp(targets, self.robot_dof_lower_limits, self.robot_dof_upper_limits)
        self.robot_dof_targets[:] = self._pin_arx_targets_to_fixed_pose(self.robot_dof_targets)
        # Action latency: apply the target the policy produced `_action_latency_buf` env steps ago
        # (sampled per-env at reset, ramping from 1 step up to the ADR max). This replaces the old
        # EMA lag filter with a true delayed-action model of the real robot's control pipeline.
        self.applied_robot_dof_targets[:] = self._apply_action_latency(self.robot_dof_targets)
        self.applied_robot_dof_targets[:] = self._pin_arx_targets_to_fixed_pose(self.applied_robot_dof_targets)
        if self.base_control_mode == "velocity":
            desired = self.scaled_actions[:, :base_stop].clamp(
                -self._base_velocity_limits, self._base_velocity_limits
            )
            lag_idx = (self._action_latency_buf - 1).clamp(0, self._max_action_latency - 1)
            env_idx = torch.arange(self.num_envs, device=self.device)
            delayed = self._base_velocity_history[env_idx, lag_idx]
            self._base_velocity_history = torch.cat(
                (desired.unsqueeze(1), self._base_velocity_history[:, :-1]), dim=1
            )
            max_change = self._base_acceleration_limits * self.dt
            self._base_velocity_target += (delayed - self._base_velocity_target).clamp(
                -max_change, max_change
            )
        # Advance the reference once per RL/env step. IsaacLab will call _apply_action()
        # decimation times, so stepping here keeps replay duration tied to env dt instead
        # of being multiplied by decimation again.
        if self.ref_motion_lib is not None:
            self.ref_motion_lib.step()


    def _apply_action(self):
        # self.ref_motion_lib.step()
        # joint_pos = self.robot.data.default_joint_pos.clone()
        # ref_robot_joint_pos = self.ref_motion_lib.get_robot_joint_pos().to(joint_pos)
        # joint_pos[:, self._robot_dof_idx] = ref_robot_joint_pos[:, self.ref_robot_dof_idx]
        # self.robot.write_joint_position_to_sim(joint_pos)
        # self.robot_dof_targets[:] = joint_pos[:, self._robot_dof_idx]
        # self.applied_robot_dof_targets[:] = self.robot_dof_targets
        # door_pos = self.door.data.joint_pos.clone()
        # door_pos[:] = self.ref_motion_lib.get_door_joint_pos()
        # self.door.write_joint_position_to_sim(door_pos)

        self._update_door_latch()
        # applied_robot_dof_targets already carries the lagged target from _pre_physics_step.
        # Base target noise is resampled per substep; each arm target bias is fixed for its episode.
        applied_targets = self.applied_robot_dof_targets.clone()
        applied_targets += self._get_policy_target_noise()
        applied_targets[:, self._target_arm_slice] = self.clamp_arm_target_to_distillation_limits(
            applied_targets[:, self._target_arm_slice]
        )
        applied_targets = self._pin_arx_targets_to_fixed_pose(applied_targets)
        applied_targets = self._pin_gripper_target_open(applied_targets)
        applied_targets = torch.clamp(applied_targets, self.robot_dof_lower_limits, self.robot_dof_upper_limits)
        applied_targets = self._pin_arx_targets_to_fixed_pose(applied_targets)
        self._last_actual_robot_pd_targets[:] = applied_targets
        self._enforce_fixed_arx_joint_state()
        self._enforce_fixed_camera_joint_state()
        self.robot.set_joint_position_target(applied_targets, joint_ids=self._robot_dof_idx)
        if self.base_control_mode == "velocity":
            self.robot.set_joint_velocity_target(
                self._base_velocity_target, joint_ids=self._robot_base_dof_idx
            )

    def _build_observations(self) -> dict:
        if self.cfg.eureka_pull:
            base, lever, pad_error, bar_axis, jaw_axis = self._pull_geometry()
            fingers, block = self._pull_contacts()
            contacts = torch.cat((fingers, block[:, None]), dim=1)
            # Contact reporters are refreshed by physics after a reset.
            contacts = contacts & (self.episode_length_buf[:, None] > 0)
            door = self.door.data
            stages = torch.nn.functional.one_hot(self._task_stage, len(self.cfg.pull_stages))
            obs = torch.cat((
                self.robot.data.joint_pos[:, self._robot_dof_idx],
                self.robot.data.joint_vel[:, self._robot_dof_idx], self.robot_dof_targets,
                base, lever - base, pad_error, bar_axis, jaw_axis,
                door.joint_pos[:, self._door_joint_idx], door.joint_vel[:, self._door_joint_idx],
                self._door_latch_hinge_threshold_rad[:, None], self._door_latch_is_locked[:, None],
                contacts, stages,
            ), dim=-1)
            obs = torch.where(torch.isfinite(obs).all(dim=1, keepdim=True), obs, 0.0)
            return {"policy": obs, "critic": obs}

        self._get_intermediate_values()
        self.joint_pos = self.robot.data.joint_pos
        self.joint_vel = self.robot.data.joint_vel
        door_to_base_link_pos = world_to_local(
            self.door_link_pos,
            self.robot_base_body_pos,
            self.robot_base_body_quat,
        ).reshape(self.num_envs, 1, -1)
        door_twist_in_robot_base_frame = world_to_local(
            self.ref_door_body_pos_twist,
            self.robot_base_body_pos,
            self.robot_base_body_quat,
        ).reshape(self.num_envs, 1, -1)
        robot_key_body_pos, robot_key_body_euler, base_lin_vel_local, base_ang_vel_local = self.transform_key_bodies_to_base_frame(
            self.robot_key_body_pos,
            self.robot_key_body_quat,
            self.robot_body_lin_vel,
            self.robot_body_ang_vel,
            self._robot_base_body_link_idx,
        )
        key_pos_err = (self.ref_robot_key_body_pos).to(self.robot_key_body_pos) - self.robot_key_body_pos
        key_pos_err = world_to_local(key_pos_err, None, self.robot_base_body_quat).reshape(self.num_envs, 1, -1)

        clean_joint_pos = self.joint_pos[:, self._robot_dof_idx]
        clean_joint_vel = self.joint_vel[:, self._robot_dof_idx]
        policy_joint_pos = clean_joint_pos.clone()
        policy_joint_vel = clean_joint_vel.clone()
        policy_robot_key_body_pos = self._uniform_noise_like(
            self.robot_key_body_pos.clone(),
            "key_body_pos_noise",
            "key_body_pos_bias",
        )
        policy_robot_key_body_quat = self._normalize_quat(
            self._uniform_noise_like(
                self.robot_key_body_quat.clone(),
                "key_body_quat_noise",
                "key_body_quat_bias",
            )
        )
        policy_robot_body_lin_vel = self._uniform_noise_like(
            self.robot_body_lin_vel.clone(),
            "body_lin_vel_noise",
            "body_lin_vel_bias",
        )
        policy_robot_body_ang_vel = self._uniform_noise_like(
            self.robot_body_ang_vel.clone(),
            "body_ang_vel_noise",
            "body_ang_vel_bias",
        )

        policy_joint_pos[:, self._target_base_rot_slice] = self._uniform_noise_like(
            policy_joint_pos[:, self._target_base_rot_slice], "base_rot_joint_pos_noise", "base_rot_joint_pos_bias"
        )
        policy_joint_pos[:, self._target_base_xy_slice] = self._uniform_noise_like(
            policy_joint_pos[:, self._target_base_xy_slice], "base_xy_joint_pos_noise", "base_xy_joint_pos_bias"
        )
        policy_joint_pos[:, self._target_arm_slice] = self._uniform_noise_like(
            policy_joint_pos[:, self._target_arm_slice], "arm_joint_pos_noise", "arm_joint_pos_bias"
        )
        # The gripper opening is observed clean (see the adr_custom_cfg_dict note).
        policy_joint_pos[:, self._target_arx_slice] = self._uniform_noise_like(
            policy_joint_pos[:, self._target_arx_slice], "arm_joint_pos_noise", "arm_joint_pos_bias"
        )

        policy_joint_vel[:, self._target_base_rot_slice] = self._uniform_noise_like(
            policy_joint_vel[:, self._target_base_rot_slice], "base_rot_joint_vel_noise", "base_rot_joint_vel_bias"
        )
        policy_joint_vel[:, self._target_base_xy_slice] = self._uniform_noise_like(
            policy_joint_vel[:, self._target_base_xy_slice], "base_xy_joint_vel_noise", "base_xy_joint_vel_bias"
        )
        policy_joint_vel[:, self._target_arm_slice] = self._uniform_noise_like(
            policy_joint_vel[:, self._target_arm_slice], "arm_joint_vel_noise", "arm_joint_vel_bias"
        )
        policy_joint_vel[:, self._target_arx_slice] = self._uniform_noise_like(
            policy_joint_vel[:, self._target_arx_slice], "arm_joint_vel_noise", "arm_joint_vel_bias"
        )
        policy_robot_key_body_pos_local, policy_robot_key_body_euler, policy_base_lin_vel_local, policy_base_ang_vel_local = self.transform_key_bodies_to_base_frame(
            policy_robot_key_body_pos,
            policy_robot_key_body_quat,
            policy_robot_body_lin_vel,
            policy_robot_body_ang_vel,
            self._robot_base_body_link_idx,
        )
        policy_robot_base_body_pos = policy_robot_key_body_pos[:, self._robot_base_id_in_key_body_idx]
        policy_robot_base_body_quat = policy_robot_key_body_quat[:, self._robot_base_id_in_key_body_idx]
        policy_key_pos_err = (self.ref_robot_key_body_pos).to(policy_robot_key_body_pos) - policy_robot_key_body_pos
        policy_key_pos_err = world_to_local(policy_key_pos_err, None, policy_robot_base_body_quat).reshape(
            self.num_envs, 1, -1
        )
        policy_door_to_base_link_pos = world_to_local(
            self.door_link_pos,
            policy_robot_base_body_pos,
            policy_robot_base_body_quat,
        ).reshape(self.num_envs, 1, -1)
        policy_door_to_base_link_pos = self._uniform_door_noise_like(
            policy_door_to_base_link_pos,
            "door_pos_noise",
            "door_pos_bias",
        )
        policy_door_joint_pos = self._uniform_door_noise_like(
            self.door_joint_pos[:, self._door_joint_idx].clone(),
            "door_joint_pos_noise",
            "door_joint_pos_bias",
        ).unsqueeze(dim=1)

        # twist_obs = torch.cat(
        #     (
        #         self.ref_robot_key_body_pos_twist.reshape(self.num_envs, 1, -1),
        #         self.ref_robot_key_body_quat_twist.reshape(self.num_envs, 1, -1),
        #         self.ref_door_joint_pos_twist.reshape(self.num_envs, 1, -1),
        #         (
        #             self.ref_robot_base_joint_pos_twist
        #             - clean_joint_pos[:, self._target_base_rot_slice.start : self._target_base_xy_slice.stop].unsqueeze(dim=1)
        #         ).reshape(self.num_envs, 1, -1),
        #         (
        #             self.ref_robot_arm_joint_pos_twist - clean_joint_pos[:, self._target_arm_slice].unsqueeze(dim=1)
        #         ).reshape(self.num_envs, 1, -1),
        #         (
        #             self.ref_robot_arx_joint_pos_twist - clean_joint_pos[:, self._target_arx_slice].unsqueeze(dim=1)
        #         ).reshape(self.num_envs, 1, -1),
        #         door_twist_in_robot_base_frame,
        #     ),
        #     dim=-1,
        # )

        # Reference joint-angle error fed to the policy: base + arm only (the gripper opening is
        # NOT differenced against the reference here). Must stay in sync with the critic term below
        # and with the `+ len(base_joints) + len(arm_joints)` line in the cfg's observation_space.
        policy_joint_ref_err = torch.cat(
            (
                policy_joint_pos[:, self._target_base_rot_slice.start : self._target_base_xy_slice.stop]
                - self.ref_robot_base_joint_pos.to(policy_joint_pos),
                policy_joint_pos[:, self._target_arm_slice] - self.ref_robot_arm_joint_pos.to(policy_joint_pos),
            ),
            dim=-1,
        ).unsqueeze(dim=1)
        # policy_joint_ref_err = torch.cat(
        #     (
        #         clean_joint_pos[:, self._target_base_rot_slice.start : self._target_base_xy_slice.stop]
        #         - self.ref_robot_base_joint_pos.to(clean_joint_pos),
        #         clean_joint_pos[:, self._target_arm_slice] - self.ref_robot_arm_joint_pos.to(clean_joint_pos),
        #         clean_joint_pos[:, self._target_finger_slice] - self.ref_robot_finger_joint_pos.to(clean_joint_pos),
        #     ),
        #     dim=-1,
        # ).unsqueeze(dim=1)

        policy_obs = torch.cat(
            (
                policy_joint_pos.unsqueeze(dim=1),
                policy_joint_vel.unsqueeze(dim=1),
                self.robot_dof_targets.unsqueeze(dim = 1),
                policy_joint_ref_err,
                policy_key_pos_err,
                policy_robot_key_body_pos_local.reshape(self.num_envs, 1, -1),
                policy_robot_key_body_euler.reshape(self.num_envs, 1, -1),
                policy_base_lin_vel_local.reshape(self.num_envs, 1, -1),
                policy_base_ang_vel_local.reshape(self.num_envs, 1, -1),
                policy_door_to_base_link_pos,
                policy_door_joint_pos,
                self.ref_door_joint_pos[:, self._door_joint_idx].to(self.door_joint_pos).unsqueeze(dim = 1),
                self.ref_robot_arx_joint_pos.to(self.robot_arx_joint_pos).unsqueeze(dim=1),
                # twist_obs,
            ),
            dim=-1,
        )

        # Reference joint-angle error fed to the critic. Same layout as the policy term above.
        clean_joint_ref_err = torch.cat(
            (
                clean_joint_pos[:, self._target_base_rot_slice.start : self._target_base_xy_slice.stop]
                - self.ref_robot_base_joint_pos.to(clean_joint_pos),
                clean_joint_pos[:, self._target_arm_slice] - self.ref_robot_arm_joint_pos.to(clean_joint_pos),
            ),
            dim=-1,
        ).unsqueeze(dim=1)

        critic_obs = torch.cat(
            (
                clean_joint_pos.unsqueeze(dim=1),
                clean_joint_vel.unsqueeze(dim=1),
                self.robot_dof_targets.unsqueeze(dim=1),
                clean_joint_ref_err,
                key_pos_err,
                robot_key_body_pos.reshape(self.num_envs, 1, -1),
                robot_key_body_euler.reshape(self.num_envs, 1, -1),
                base_lin_vel_local.reshape(self.num_envs, 1, -1),
                base_ang_vel_local.reshape(self.num_envs, 1, -1),
                door_to_base_link_pos,
                self.door_joint_pos[:, self._door_joint_idx].unsqueeze(dim = 1),
                self.ref_door_joint_pos[:, self._door_joint_idx].to(self.door_joint_pos).unsqueeze(dim = 1),
                self.ref_robot_arx_joint_pos.to(self.robot_arx_joint_pos).unsqueeze(dim=1),
                # twist_obs,
            ),
            dim=-1,
        )

        # The actor sees noisy deployment-like inputs; the critic keeps the clean privileged state.
        policy_obs = policy_obs.squeeze(1)
        critic_obs = critic_obs.squeeze(1)

        observations = {"policy": policy_obs, "critic": critic_obs}
        return observations

    def _get_observations(self) -> dict:
        return self._build_observations()


    def normalize_to_base_frame(
        self, 
        base_pos: torch.Tensor,       # (N, 3) Current base position
        base_quat: torch.Tensor,      # (N, 4) Current base orientation
        current_pos: torch.Tensor,    # (N, B, 3) Current key link positions
        current_quat: torch.Tensor,   # (N, B, 4) Current key link orientations
        target_pos: torch.Tensor,     # (N, T, B, 3) Future target positions (Twist)
        target_quat: torch.Tensor     # (N, T, B, 4) Future target orientations (Twist)
    ):
        """
        Calculates the positional and rotational errors between future targets 
        and current link states, expressed in the robot's base frame.
        """
        N, T, B, _ = target_pos.shape

        # ==========================================
        # 1. POSITION ERROR (Expressed in Base Frame)
        # ==========================================
        # World-space error: P_err_world = P_target - P_current
        curr_pos_exp = current_pos.unsqueeze(1)            # (N, 1, B, 3)
        pos_err_world = target_pos - curr_pos_exp          # (N, T, B, 3)

        # Rotate the world-space error vector into the base frame
        base_quat_inv = quat_conjugate(base_quat).view(N, 1, 1, 4)
        base_quat_inv_exp = base_quat_inv.expand(N, T, B, 4)

        pos_err_base = quat_apply(
            base_quat_inv_exp.reshape(-1, 4), 
            pos_err_world.reshape(-1, 3)
        )
        pos_err_base = pos_err_base.view(N, T, B, 3)

        # ==========================================
        # 2. ORIENTATION ERROR
        # ==========================================
        # The relative rotation required to get from current_quat to target_quat.
        # Q_err = Q_current_inv * Q_target
        curr_quat_inv = quat_conjugate(current_quat).unsqueeze(1) # (N, 1, B, 4)
        curr_quat_inv_exp = curr_quat_inv.expand(N, T, B, 4)

        quat_err = quat_mul(
            curr_quat_inv_exp.reshape(-1, 4),
            target_quat.reshape(-1, 4)
        )
        quat_err = quat_err.view(N, T, B, 4)

        return pos_err_base, quat_err

    def transform_key_bodies_to_base_frame(
        self,
        robot_key_body_pos: torch.Tensor,       # (num_envs, num_bodies, 3)
        robot_key_body_quat: torch.Tensor,      # (num_envs, num_bodies, 4)
        robot_body_lin_vel: torch.Tensor,       # (num_envs, num_bodies, 3)
        robot_body_ang_vel: torch.Tensor,       # (num_envs, num_bodies, 3)
        robot_base_id_in_key_body_idx: int,     # index of tidybot_base_link
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Transform robot key body observations from World Frame to Robot Base Frame.
        
        Args:
            robot_key_body_pos: World frame positions of key bodies
            robot_key_body_quat: World frame orientations (quaternions, xyzw)
            robot_body_lin_vel: World frame linear velocities
            robot_body_ang_vel: World frame angular velocities
            robot_base_id_in_key_body_idx: Index of base link in key body list
        
        Returns:
            Tuple containing:
                - body_pos_rel: (num_envs, num_bodies, 3) Positions in Base Frame
                - body_euler_rel: (num_envs, num_bodies, 3) Orientations in Base Frame
                - base_lin_vel_local: (num_envs, 3) Base linear velocity in Base Frame
                - base_ang_vel_local: (num_envs, 3) Base angular velocity in Base Frame
        """
        N = robot_key_body_pos.shape[0]
        B = robot_key_body_pos.shape[1]

        # ---------------------------------------------------
        # 1. Extract base pose
        # ---------------------------------------------------
        base_pos = robot_key_body_pos[:, robot_base_id_in_key_body_idx, :]        # (N,3)
        base_quat = robot_key_body_quat[:, robot_base_id_in_key_body_idx, :]      # (N,4)

        base_quat_inv = quat_conjugate(base_quat)                        # (N,4)

        # ---------------------------------------------------
        # 2. Position transform
        # P_local = R^T (P_world - P_base)
        # ---------------------------------------------------
        pos_diff = robot_key_body_pos - base_pos.unsqueeze(1)      # (N,B,3)

        base_quat_inv_exp = base_quat_inv.unsqueeze(1).expand(-1, B, -1)
        body_pos_rel = quat_apply(base_quat_inv_exp, pos_diff)

        # ---------------------------------------------------
        # 3. Orientation transform
        # Q_local = Q_base_inv * Q_body
        # ---------------------------------------------------
        body_quat_rel = quat_mul(base_quat_inv_exp, robot_key_body_quat)

        # ---------------------------------------------------
        # 4. Base velocities (express in base frame)
        # ---------------------------------------------------
        base_lin_vel_world = robot_body_lin_vel[:, robot_base_id_in_key_body_idx, :]
        base_ang_vel_world = robot_body_ang_vel[:, robot_base_id_in_key_body_idx, :]

        base_lin_vel_local = quat_apply(base_quat_inv, base_lin_vel_world)
        base_ang_vel_local = quat_apply(base_quat_inv, base_ang_vel_world)

        # ---------------------------------------------------
        # 5. Remove base link from outputs
        # ---------------------------------------------------
        keep_mask = torch.ones(B, dtype=torch.bool, device=robot_key_body_pos.device)
        keep_mask[robot_base_id_in_key_body_idx] = False

        body_pos_rel = body_pos_rel[:, keep_mask, :]
        body_quat_rel = body_quat_rel[:, keep_mask, :]

        return (
            body_pos_rel,          # (N, B-1, 3)
            quat_to_6d(body_quat_rel),         # (N, B-1, 6)
            base_lin_vel_local,    # (N, 3)
            base_ang_vel_local,    # (N, 3)
        )

    def compute_door_keypoints(
        self,
    ) -> torch.Tensor:
        """
        Compute 5 keypoints:
            - 2 from joint 0 (handle offsets)
            - 3 from joint 1 (board offsets)

        Returns:
            keypoints_w: [B, 5, 3]
        """

        # ---- Joint 0 (handle) ----
        pos0 = self.door_link_pos[:, self.door_body_names.index("link_2"), :]         # [B, 3]
        quat0 = self.door_link_quat[:, self.door_body_names.index("link_2"), :]       # [B, 4]

        # reshape for batched quat_apply
        handle_offsets_flat = self.handle_offsets.reshape(-1, 3)           # [B*2, 3]
        quat0_rep = quat0.unsqueeze(1).repeat(1, 2, 1).reshape(-1, 4) # [B*2, 4]

        handle_rot = quat_apply(quat0_rep.float(), handle_offsets_flat.float())       # [B*2, 3]
        handle_rot = handle_rot.reshape(self.num_envs, 2, 3)

        handle_kpts = pos0.unsqueeze(1) + handle_rot                  # [B, 2, 3]

        # ---- Joint 1 (board) ----
        pos1 = self.door_link_pos[:, self.door_body_names.index("link_1"), :]
        quat1 = self.door_link_quat[:, self.door_body_names.index("link_1"), :]

        board_offsets_flat = self.board_offsets.reshape(-1, 3)             # [B*3, 3]
        quat1_rep = quat1.unsqueeze(1).repeat(1, 3, 1).reshape(-1, 4) # [B*3, 4]

        board_rot = quat_apply(quat1_rep.float(), board_offsets_flat.float())         # [B*3, 3]
        board_rot = board_rot.reshape(self.num_envs, 3, 3)

        board_kpts = pos1.unsqueeze(1) + board_rot                    # [B, 3, 3]

        # ---- Concatenate ----
        keypoints_w = torch.cat([handle_kpts, board_kpts], dim=1)     # [self.num_envs, 5, 3]

        return keypoints_w

    def get_handle_position_in_base_frame(self) -> torch.Tensor:
        """Return the door handle center position in the robot base frame.

        The handle geometry lives on door body ``link_2``. We approximate the
        handle center using the midpoint of the two precomputed handle offsets,
        then transform that point into the robot base frame.

        Returns:
            torch.Tensor: handle_pos_base with shape (num_envs, 3).
        """
        robot_base_pos_w = self.robot.data.body_pos_w[:, self._robot_base_body_link_idx]
        robot_base_quat_w = self.robot.data.body_quat_w[:, self._robot_base_body_link_idx]

        handle_body_local_idx = self.door_body_names.index("link_2")
        handle_body_idx = int(self._door_body_idx[handle_body_local_idx])
        handle_body_pos_w = self.door.data.body_pos_w[:, handle_body_idx]
        handle_body_quat_w = self.door.data.body_quat_w[:, handle_body_idx]

        handle_center_offset = self.handle_offsets.mean(dim=1)
        handle_center_pos_w = quat_apply(handle_body_quat_w.float(), handle_center_offset.float()) + handle_body_pos_w
        handle_center_pos_base = world_to_local(
            handle_center_pos_w.unsqueeze(1),
            robot_base_pos_w,
            robot_base_quat_w,
        ).squeeze(1)

        return handle_center_pos_base

    def get_closed_handle_position_in_base_frame(self) -> torch.Tensor:
        """Closed-door (joints=0) handle position expressed in the CURRENT robot base frame.

        Simulates a one-shot SAM3 detection of the closed handle in the world, re-expressed in the
        robot base frame as the base moves. The closed-handle position in the door "base" link frame
        is a precomputed URDF constant (``self.closed_handle_pos_door_base``); we compose it with the
        runtime door-base world pose (static, since fix_base) and transform into the robot base
        frame. No simulation capture needed. Shape (num_envs, 3).
        """
        door_base_pos_w = self.door.data.body_pos_w[:, self._door_base_link_idx]
        door_base_quat_w = self.door.data.body_quat_w[:, self._door_base_link_idx]
        handle_center_pos_w = (
            quat_apply(door_base_quat_w.float(), self.closed_handle_pos_door_base.float())
            + door_base_pos_w
        )

        robot_base_pos_w = self.robot.data.body_pos_w[:, self._robot_base_body_link_idx]
        robot_base_quat_w = self.robot.data.body_quat_w[:, self._robot_base_body_link_idx]
        return world_to_local(
            handle_center_pos_w.unsqueeze(1),
            robot_base_pos_w,
            robot_base_quat_w,
        ).squeeze(1)

    def _set_current_state_as_reference(self):
        """Populate reference tensors without loading demonstration trajectories."""

        ref_joint_pos = torch.zeros(
            (self.num_envs, len(FULL_JOINT_NAMES)),
            device=self.device,
            dtype=self.robot.data.joint_pos.dtype,
        )
        ref_joint_vel = torch.zeros_like(ref_joint_pos)
        ref_joint_pos[:, self.ref_robot_dof_idx] = self.robot.data.joint_pos[:, self._robot_dof_idx]
        ref_joint_vel[:, self.ref_robot_dof_idx] = self.robot.data.joint_vel[:, self._robot_dof_idx]

        self.ref_robot_key_body_pos = self.robot_key_body_pos
        self.ref_robot_key_body_quat = self.robot_key_body_quat
        self.ref_robot_reset_key_body_pos = self.robot_reset_key_body_pos
        self.ref_robot_joint_pos = ref_joint_pos
        self.ref_robot_base_joint_pos = ref_joint_pos[:, self.ref_base_joint_idx]
        self.ref_robot_arm_joint_pos = ref_joint_pos[:, self.ref_arm_joint_idx]
        self.ref_robot_finger_joint_pos = ref_joint_pos[:, self.ref_finger_joint_idx]
        self.ref_robot_arx_joint_pos = ref_joint_pos[:, self.ref_arx_joint_idx]
        self.ref_joint_vel = ref_joint_vel
        self.ref_robot_base_joint_vel = ref_joint_vel[:, self.ref_base_joint_idx]
        self.ref_robot_arm_joint_vel = ref_joint_vel[:, self.ref_arm_joint_idx]
        self.ref_robot_finger_joint_vel = ref_joint_vel[:, self.ref_finger_joint_idx]
        self.ref_robot_arx_joint_vel = ref_joint_vel[:, self.ref_arx_joint_idx]
        self.ref_door_joint_pos = self.door_joint_pos.clone()
        self.ref_hinge_contact_mask = torch.zeros(self.num_envs, device=self.device, dtype=self.door_joint_pos.dtype)
        self.ref_grasp_stage_mask = torch.zeros(self.num_envs, device=self.device, dtype=self.door_joint_pos.dtype)
        self.ref_robot_body_lin_vel = self.robot_body_lin_vel
        self.ref_robot_body_ang_vel = self.robot_body_ang_vel
        # Diagnostic contact-force buffers (populated each step in _get_rewards); pre-init so the
        # eval/play scripts can read them before the first reward computation.
        self.franka_arx_contact_force_norm = torch.zeros(self.num_envs, device=self.device)
        self.finger_panel_contact_force_norm = torch.zeros(self.num_envs, device=self.device)
        self.finger_handle_contact_force_norm = torch.zeros(self.num_envs, device=self.device)

        twist_len = len(self.twist_indices) if self.twist_indices is not None else 0
        twist_shape = (self.num_envs, twist_len)
        self.ref_robot_key_body_pos_twist = torch.zeros(
            (*twist_shape, len(self.ref_key_body_idx), 3),
            device=self.device,
            dtype=self.robot_key_body_pos.dtype,
        )
        self.ref_robot_key_body_quat_twist = torch.zeros(
            (*twist_shape, len(self.ref_key_body_idx), 6),
            device=self.device,
            dtype=self.robot_key_body_quat.dtype,
        )
        self.ref_robot_joint_pos_twist = ref_joint_pos.unsqueeze(1).expand(-1, twist_len, -1)
        self.ref_robot_base_joint_pos_twist = self.ref_robot_joint_pos_twist[:, :, self.ref_base_joint_idx]
        self.ref_robot_arm_joint_pos_twist = self.ref_robot_joint_pos_twist[:, :, self.ref_arm_joint_idx]
        self.ref_robot_arx_joint_pos_twist = self.ref_robot_joint_pos_twist[:, :, self.ref_arx_joint_idx]
        self.ref_door_joint_pos_twist = self.ref_door_joint_pos.unsqueeze(1).expand(-1, twist_len, -1)
        self.ref_door_body_pos_twist = torch.zeros(
            (*twist_shape, 3),
            device=self.device,
            dtype=self.door_link_pos.dtype,
        )
        self._override_reference_arx_pose_for_fixed_mode()

    def _override_reference_arx_pose_for_fixed_mode(self):
        if not self.fixed_arx_pose or self.num_arx_joints <= 0:
            return
        fixed_arx_pose = self._robot_arx_tuck_joint_pos_target.to(self.robot.data.joint_pos).unsqueeze(0).expand(
            self.num_envs, -1
        )
        zero_arx_vel = torch.zeros_like(fixed_arx_pose)
        self.ref_robot_arx_joint_pos = fixed_arx_pose
        self.ref_robot_arx_joint_vel = zero_arx_vel
        self.ref_robot_joint_pos[:, self.ref_arx_joint_idx] = fixed_arx_pose
        self.ref_joint_vel[:, self.ref_arx_joint_idx] = zero_arx_vel
        fixed_arx_pose_twist = fixed_arx_pose.unsqueeze(1).expand(-1, self.ref_robot_joint_pos_twist.shape[1], -1)
        self.ref_robot_joint_pos_twist[:, :, self.ref_arx_joint_idx] = fixed_arx_pose_twist
        self.ref_robot_arx_joint_pos_twist = fixed_arx_pose_twist

    def _get_intermediate_values(self):
        self.robot_key_body_pos = self.robot.data.body_pos_w[:, self._robot_key_body_idx]\
             - self.scene.env_origins.repeat((1, 1)).reshape(self.num_envs, 1, 3)
        self.robot_key_body_quat = self.robot.data.body_quat_w[:, self._robot_key_body_idx]

        self.robot_base_body_pos = self.robot_key_body_pos[:, self._robot_base_id_in_key_body_idx]
        self.robot_base_body_quat = self.robot_key_body_quat[:, self._robot_base_id_in_key_body_idx]

        self.robot_palm_body_pos = self.robot_key_body_pos[:, self._robot_palm_id_in_key_body_idx]
        self.robot_palm_body_quat = self.robot_key_body_quat[:, self._robot_palm_id_in_key_body_idx]

        self.robot_reset_key_body_pos = self.robot.data.body_pos_w[:, self._robot_reset_key_body_idx]\
             - self.scene.env_origins.repeat((1, 1)).reshape(self.num_envs, 1, 3)

        self.robot_base_joint_pos = self.robot.data.joint_pos[:, self._robot_base_dof_idx]
        self.robot_arm_joint_pos = self.robot.data.joint_pos[:, self._robot_arm_dof_idx]
        self.robot_finger_joint_pos = self.robot.data.joint_pos[:, self._robot_finger_dof_idx]
        self.robot_arx_joint_pos = self.robot.data.joint_pos[:, self._robot_arx_dof_idx]
        self.door_joint_pos = self.door.data.joint_pos
        # self.door_joint_vel = self.door.data.joint_vel
        self.robot_base_joint_vel = self.robot.data.joint_vel[:, self._robot_base_dof_idx]
        self.robot_arm_joint_vel = self.robot.data.joint_vel[:, self._robot_arm_dof_idx]
        self.robot_finger_joint_vel = self.robot.data.joint_vel[:, self._robot_finger_dof_idx]
        self.robot_arx_joint_vel = self.robot.data.joint_vel[:, self._robot_arx_dof_idx]

        self.door_base_link_pos = self.door.data.body_pos_w[:, self._door_base_link_idx]
        self.door_base_link_quat = self.door.data.body_quat_w[:, self._door_base_link_idx]
        self.door_link_pos = self.door.data.body_pos_w[:, self._door_body_idx]
        self.door_link_pos -= self.scene.env_origins.repeat((1, 1)).reshape(self.num_envs, 1, 3)
        self.door_link_quat = self.door.data.body_quat_w[:, self._door_body_idx]
        # self.door_keypoints = self.compute_door_keypoints()
        self.robot_body_lin_vel = self.robot.data.body_link_lin_vel_w[:, self._robot_key_body_idx]
        self.robot_body_ang_vel = self.robot.data.body_link_ang_vel_w[:, self._robot_key_body_idx]

        if self.ref_motion_lib is None:
            self._set_current_state_as_reference()
            return

        ref_robot_body_pos_twist = self.ref_motion_lib.get_robot_body_pos_twist()
        ref_key_body_idx = self.ref_key_body_idx.to(device=ref_robot_body_pos_twist.device, dtype=torch.long)
        ref_reset_key_body_idx = self.ref_reset_key_body_idx.to(device=ref_robot_body_pos_twist.device, dtype=torch.long)
        if ref_robot_body_pos_twist.shape[-1] != 3 and ref_robot_body_pos_twist.shape[-2] == 3:
            ref_robot_body_pos_twist = ref_robot_body_pos_twist.transpose(-1, -2)
        if ref_key_body_idx.numel() > 0:
            if int(ref_key_body_idx.min().item()) < 0 or int(ref_key_body_idx.max().item()) >= ref_robot_body_pos_twist.shape[2]:
                raise ValueError(
                    f"ref_key_body_idx out of range for robot_body_pos_twist: "
                    f"max_idx={int(ref_key_body_idx.max().item())}, num_bodies={ref_robot_body_pos_twist.shape[2]}."
                )
        self.ref_robot_key_body_pos_twist = ref_robot_body_pos_twist.index_select(2, ref_key_body_idx)
        # It is a misnomer, we are actually sending euler angles as it might be more friendly to MLP
        ref_robot_body_quat_twist = self.ref_motion_lib.get_robot_body_quat_twist()
        if ref_robot_body_quat_twist.shape[-1] != 4 and ref_robot_body_quat_twist.shape[-2] == 4:
            ref_robot_body_quat_twist = ref_robot_body_quat_twist.transpose(-1, -2)
        ref_key_body_idx = ref_key_body_idx.to(device=ref_robot_body_quat_twist.device)
        self.ref_robot_key_body_quat_twist = ref_robot_body_quat_twist.index_select(2, ref_key_body_idx)
        if self.ref_robot_key_body_pos_twist.shape[:3] != self.ref_robot_key_body_quat_twist.shape[:3]:
            raise ValueError(
                "Reference body twist tensors disagree on (env, twist, body) dimensions: "
                f"pos={tuple(self.ref_robot_key_body_pos_twist.shape)}, "
                f"quat={tuple(self.ref_robot_key_body_quat_twist.shape)}."
            )
        self.ref_robot_key_body_pos_twist, self.ref_robot_key_body_quat_twist = self.normalize_to_base_frame(
            self.robot_base_body_pos.squeeze(),
            self.robot_base_body_quat.squeeze(),
            self.robot_key_body_pos, 
            self.robot_key_body_quat, 
            self.ref_robot_key_body_pos_twist, 
            self.ref_robot_key_body_quat_twist
        )
        # self.ref_robot_key_body_pos_twist, self.ref_robot_key_body_quat_twist = self.normalize_to_base_frame(self.robot_base_body_pos, self.robot_base_body_quat, self.ref_robot_key_body_pos_twist, self.ref_robot_key_body_quat_twist)
        self.ref_robot_key_body_quat_twist = quat_to_6d(self.ref_robot_key_body_quat_twist)
        self.ref_robot_joint_pos_twist = self.ref_motion_lib.get_robot_joint_pos_twist()
        self.ref_robot_base_joint_pos_twist = self.ref_robot_joint_pos_twist[:, :, self.ref_base_joint_idx]
        self.ref_robot_arm_joint_pos_twist = self.ref_robot_joint_pos_twist[:, :, self.ref_arm_joint_idx]
        self.ref_robot_arx_joint_pos_twist = self.ref_robot_joint_pos_twist[:, :, self.ref_arx_joint_idx]
        self.ref_door_joint_pos_twist = self.ref_motion_lib.get_door_joint_pos_twist()

        # self.ref_robot_key_body_pos = self.ref_motion_lib.get_robot_body_pos()[:, self._robot_key_body_idx]
        # self.ref_robot_key_body_quat = self.ref_motion_lib.get_robot_body_quat()[:, self._robot_key_body_idx]
        # self.ref_robot_reset_key_body_pos = self.ref_motion_lib.get_robot_body_pos()[:, self._robot_reset_key_body_idx]
        ref_robot_body_pos = self.ref_motion_lib.get_robot_body_pos()
        if ref_robot_body_pos.shape[-1] != 3 and ref_robot_body_pos.shape[-2] == 3:
            ref_robot_body_pos = ref_robot_body_pos.transpose(-1, -2)
        ref_key_body_idx = ref_key_body_idx.to(device=ref_robot_body_pos.device)
        ref_reset_key_body_idx = ref_reset_key_body_idx.to(device=ref_robot_body_pos.device)
        self.ref_robot_key_body_pos = ref_robot_body_pos.index_select(1, ref_key_body_idx)
        ref_robot_body_quat = self.ref_motion_lib.get_robot_body_quat()
        if ref_robot_body_quat.shape[-1] != 4 and ref_robot_body_quat.shape[-2] == 4:
            ref_robot_body_quat = ref_robot_body_quat.transpose(-1, -2)
        ref_key_body_idx = ref_key_body_idx.to(device=ref_robot_body_quat.device)
        self.ref_robot_key_body_quat = ref_robot_body_quat.index_select(1, ref_key_body_idx)
        self.ref_robot_reset_key_body_pos = ref_robot_body_pos.index_select(1, ref_reset_key_body_idx)
        self.ref_robot_joint_pos = self.ref_motion_lib.get_robot_joint_pos()
        self.ref_robot_base_joint_pos = self.ref_robot_joint_pos[:, self.ref_base_joint_idx]
        self.ref_robot_arm_joint_pos = self.ref_robot_joint_pos[:, self.ref_arm_joint_idx]
        self.ref_robot_finger_joint_pos = self.ref_robot_joint_pos[:, self.ref_finger_joint_idx]
        self.ref_robot_arx_joint_pos = self.ref_robot_joint_pos[:, self.ref_arx_joint_idx]
        self.ref_joint_vel = self.ref_motion_lib.get_robot_joint_vel()
        self.ref_robot_base_joint_vel = self.ref_joint_vel[:, self.ref_base_joint_idx]
        self.ref_robot_arm_joint_vel = self.ref_joint_vel[:, self.ref_arm_joint_idx]
        self.ref_robot_finger_joint_vel = self.ref_joint_vel[:, self.ref_finger_joint_idx]
        self.ref_robot_arx_joint_vel = self.ref_joint_vel[:, self.ref_arx_joint_idx]
        self.ref_door_joint_pos = self.ref_motion_lib.get_door_joint_pos()
        self.ref_hinge_contact_mask = self.ref_motion_lib.get_hinge_contact_mask()
        self.ref_grasp_stage_mask = self.ref_motion_lib.get_grasp_stage_mask()
        self.ref_door_body_pos_twist = self.ref_motion_lib.get_door_body_pos_twist()
        ref_motion_dt = max(float(self.ref_motion_lib.frame_dt), 1e-6)
        ref_robot_body_lin_vel = self.ref_motion_lib.get_robot_body_lin_vel()
        if ref_robot_body_lin_vel.shape[-1] != 3 and ref_robot_body_lin_vel.shape[-2] == 3:
            ref_robot_body_lin_vel = ref_robot_body_lin_vel.transpose(-1, -2)
        ref_robot_body_ang_vel = self.ref_motion_lib.get_robot_body_ang_vel()
        if ref_robot_body_ang_vel.shape[-1] != 3 and ref_robot_body_ang_vel.shape[-2] == 3:
            ref_robot_body_ang_vel = ref_robot_body_ang_vel.transpose(-1, -2)
        ref_key_body_idx = ref_key_body_idx.to(device=ref_robot_body_lin_vel.device)
        self.ref_robot_body_lin_vel = ref_robot_body_lin_vel.index_select(1, ref_key_body_idx) / ref_motion_dt
        ref_key_body_idx = ref_key_body_idx.to(device=ref_robot_body_ang_vel.device)
        self.ref_robot_body_ang_vel = ref_robot_body_ang_vel.index_select(1, ref_key_body_idx) / ref_motion_dt
        self._override_reference_arx_pose_for_fixed_mode()

    def _compute_penalties(self) -> torch.Tensor:
        """Compute every per-step penalty (each >= 0) and return their sum, to be SUBTRACTED from the
        reward in _get_rewards. Grouped here (out of _get_rewards, which handles tracking + contact
        rewards) for clarity. Each block also logs its own error/stats and updates its episode latch;
        this must be called exactly once per _get_rewards so those latches/logs stay correct.

        Terms: joint-limit (franka arm only), non-finger self-collision, base<->door, x5/arx-arm<->
        door, and franka control-box<->door contact. There is no finger<->door contact penalty: it
        was hackable, pull never used it and push no longer does, so it went away with the LEAP hand.
        """
        # x5/arx camera arm <-> door contact penalty (frame/panel/handle). Harsh: the slender
        # camera arm striking the door is a serious real-world failure.
        x5_body_force_norm = self._get_x5_body_contact_force_norm(include_franka_box=False)
        unsafe_x5_body_contact = x5_body_force_norm > self.cfg.x5_body_contact_force_threshold
        # Latch: this episode had at least one x5-arm door collision (reported per-rollout at done).
        self.episode_x5_collided |= unsafe_x5_body_contact
        self.extras["stats/x5_body_contact_force_norm_max"] = float(x5_body_force_norm.max().detach().cpu().item())
        self.extras["stats/x5_body_unsafe_contact_frac"] = float(
            unsafe_x5_body_contact.float().mean().detach().cpu().item()
        )
        weighted_x5_door_contact_penalty = self.x5_door_contact_penalty_w * unsafe_x5_body_contact.to(dtype=x5_body_force_norm.dtype)
        self.extras["error/x5_door_contact_penalty"] = weighted_x5_door_contact_penalty.mean().item()

        # Self-collision penalty over non-finger links (franka arm + x5/arx arm + base chassis).
        # The hand is excluded so finger poses are not driven conservative.
        self_collision_body_count = self._get_self_collision_body_count()
        weighted_self_collision_penalty = self.self_collision_penalty_w * self_collision_body_count
        self.extras["error/self_collision_penalty"] = weighted_self_collision_penalty.mean().item()
        self.extras["stats/self_collision_body_count_mean"] = self_collision_body_count.mean().item()

        # Base side panels/chassis against any door body (frame, panel, or handle); count
        # robot bodies whose combined filtered contact force exceeds the threshold.
        base_door_force_norm = self._stacked_self_contact_force_norm(BASE_DOOR_SENSOR_NAMES)
        base_door_contact_count = (base_door_force_norm > self.cfg.base_door_contact_force_threshold).sum(dim=-1)
        if self.cfg.eureka_pull:
            # Once the panel is open, supporting it with the chassis is intentional.
            # Keep penalties for frame and handle contact during the handoff.
            other_forces = torch.stack([
                torch.nan_to_num(self.scene.sensors[name].data.force_matrix_w[:, 0, (0, 2), :]).norm(dim=-1).amax(dim=1)
                for name in BASE_DOOR_SENSOR_NAMES
            ], dim=1)
            forbidden_count = (other_forces > self.cfg.base_door_contact_force_threshold).sum(dim=1)
            base_door_contact_count = torch.where(self._task_stage >= 5, forbidden_count, base_door_contact_count)
        weighted_base_door_contact_penalty = self.base_door_contact_penalty_w * base_door_contact_count.to(dtype=base_door_force_norm.dtype)
        self.extras["error/base_door_contact_penalty"] = weighted_base_door_contact_penalty.mean().item()
        self.extras["stats/base_door_contact_frac"] = float(
            (base_door_contact_count > 0).float().mean().detach().cpu().item()
        )

        # Keep Franka control-box <-> door force and collision diagnostics. Its
        # reward weight is zero, and the box is excluded from arm self-collision.
        franka_box_force_norm = self._get_franka_box_contact_force_norm()
        # Latch: this episode had at least one franka-box door collision (> min_force).
        self.episode_franka_box_collided |= franka_box_force_norm > self.cfg.franka_box_contact_penalty_min_force
        franka_box_penalty_frac = torch.clamp(
            (franka_box_force_norm - self.cfg.franka_box_contact_penalty_min_force)
            / (self.cfg.franka_box_contact_penalty_max_force - self.cfg.franka_box_contact_penalty_min_force),
            min=0.0,
            max=1.0,
        )
        weighted_franka_box_contact_penalty = self.franka_box_contact_penalty_w * franka_box_penalty_frac
        self.extras["error/franka_box_contact_penalty"] = weighted_franka_box_contact_penalty.mean().item()
        self.extras["stats/franka_box_contact_force_norm_max"] = float(franka_box_force_norm.max().detach().cpu().item())
        self.extras["fail/franka_box_contact_frac"] = float(
            (franka_box_force_norm > self.cfg.franka_box_contact_penalty_min_force).float().mean().detach().cpu().item()
        )

        # Joint-limit penalty on the FRANKA ARM DOFs (soft margin near each limit). Scoped by
        # cfg.joint_limit_penalty_joints: the gripper is excluded because fully open and fully
        # closed ARE its limits, so scoring it charged a constant penalty for holding the reference
        # gripper pose and punished every grasp squeeze.
        joint_limit_penalty, joint_limit_active_fraction = compute_joint_limit_penalty(
            joint_pos=self.robot.data.joint_pos[:, self._joint_limit_penalty_dof_idx],
            joint_lower_limits=self.robot_dof_lower_limits[self._joint_limit_penalty_local_idx],
            joint_upper_limits=self.robot_dof_upper_limits[self._joint_limit_penalty_local_idx],
            soft_ratio=self.joint_limit_penalty_margin_ratio,
        )
        weighted_joint_limit_penalty = self.joint_limit_penalty_w * joint_limit_penalty
        self.extras["error/joint_limit_penalty"] = weighted_joint_limit_penalty.reshape(self.num_envs, -1).mean().item()
        self.extras["stats/joint_limit_active_fraction"] = (
            joint_limit_active_fraction.reshape(self.num_envs, -1).mean().item()
        )

        # Jerk penalty, computed in _pre_physics_step (see there for why it has to be measured on
        # the raw clamped action rather than anything derived from it).
        weighted_action_magnitude_penalty = self.action_magnitude_penalty_w * self._action_magnitude_penalty
        weighted_action_jerk_penalty = self.action_jerk_penalty_w * self._action_jerk_penalty
        self.extras["error/action_magnitude_penalty"] = weighted_action_magnitude_penalty.mean().item()
        self.extras["error/action_jerk_penalty"] = weighted_action_jerk_penalty.mean().item()

        return (
            weighted_joint_limit_penalty
            + weighted_self_collision_penalty
            + weighted_base_door_contact_penalty
            + weighted_x5_door_contact_penalty
            + weighted_franka_box_contact_penalty
            + weighted_action_magnitude_penalty
            + weighted_action_jerk_penalty
        )

    def _pull_geometry(self):
        """Live geometry in door axes, with the closed panel center as the local origin."""
        robot, door = self.robot.data, self.door.data
        frame = quat_conjugate(door.root_quat_w)
        center = self._task_door_bbox.mean(dim=1)
        base = quat_apply(frame, robot.body_pos_w[:, self._robot_base_body_link_idx] - door.root_pos_w) - center
        hand_q = robot.body_quat_w[:, self._task_palm_idx]
        pad_w = robot.body_pos_w[:, self._task_palm_idx] + quat_apply(hand_q, self._task_pad_offset)
        handle_q = door.body_quat_w[:, self._task_handle_idx]
        lever_w = door.body_pos_w[:, self._task_handle_idx] + quat_apply(handle_q, self._task_bar_offset)
        lever = quat_apply(frame, lever_w - door.root_pos_w) - center
        pad_error = quat_apply(frame, lever_w - pad_w)
        bar_axis = quat_apply(frame, quat_apply(handle_q, self._task_bar_axis))
        jaw_axis = quat_apply(frame, quat_apply(hand_q, self._task_jaw_axis))
        return base, lever, pad_error, bar_axis, jaw_axis

    def _pull_contacts(self):
        # Keep the opposing fingers separate. Their force vectors cancel in a balanced grasp.
        matrix = self.scene.sensors["contact_forces_door2"].data.force_matrix_w
        finger_forces = torch.nan_to_num(matrix[:, 0, 1:3]).norm(dim=-1)
        fingers = finger_forces > self.cfg.handle_contact_force_threshold
        panel_force = torch.stack([
            torch.nan_to_num(self.scene.sensors[name].data.force_matrix_w[:, 0, 1]).norm(dim=-1)
            for name in BASE_DOOR_SENSOR_NAMES
        ], dim=1)
        return fingers, (panel_force > self.cfg.base_door_contact_force_threshold).any(dim=1)

    def _advance_pull_task(self):
        """Evaluate the post-physics state once, before IsaacLab requests rewards and resets."""
        base, lever, pad_error, bar_axis, jaw_axis = self._pull_geometry()
        fingers, block = self._pull_contacts()
        touch = fingers.any(dim=1)
        panel_matrix = self.scene.sensors["contact_forces_door_panel"].data.force_matrix_w[:, 0]
        panel_force = torch.nan_to_num(panel_matrix).norm(dim=-1).amax(dim=1)
        panel_load = ((panel_force - 2.0) / 18.0).clamp(0, 1)
        distance = pad_error.norm(dim=1)
        alignment = (1 - (bar_axis * jaw_axis).sum(dim=1).abs()).clamp(0, 1)
        # Engage the lever with the fixed-open fingers, as in the pull planner.
        handle_angle = self.door.data.joint_pos[:, self._door_hinge_joint_idx]
        press = (handle_angle / self._door_latch_hinge_threshold_rad.clamp_min(0.05)).clamp(0, 1)
        opening = self.door.data.joint_pos[:, self._door_board_joint_idx]
        swing = (opening / self.cfg.pull_open_angle).clamp(0, 1)
        # Door +x is the far side. Approach from -x with room for the panel to swing.
        # Closed handle anchor is expressed in the door base frame; base and
        # the stored panel bounds use that same frame and origin.
        closed_lever = self.closed_handle_pos_door_base - self._task_door_bbox.mean(dim=1)
        near_base = closed_lever[:, :2].clone()
        near_base[:, 0] -= 0.72
        near_base[:, 1] -= 0.25
        stance_error = base[:, :2] - near_base
        live_stance_x = base[:, 0] - (lever[:, 0] - 0.72)
        base_error = stance_error.norm(dim=1)
        stance = torch.exp(-base_error / 0.18)
        stance_ready = (stance_error.abs() < 0.13).all(dim=1)
        # The canonical spawn faces the door. Score rotation relative to that heading.
        yaw_idx = self._robot_base_dof_idx[0]
        yaw_delta = self.robot.data.joint_pos[:, yaw_idx] - self.robot.data.default_joint_pos[:, yaw_idx]
        heading = yaw_delta.cos()
        facing_door = heading >= math.cos(math.radians(45.0))
        arm_pos = self.robot.data.joint_pos[:, self._robot_arm_dof_idx]
        arm_rest = self.robot.data.default_joint_pos[:, self._robot_arm_dof_idx]
        arm_error = (arm_pos - arm_rest).abs().amax(dim=1)
        base_speed = self.robot.data.joint_vel[:, self._robot_base_dof_idx]
        base_settled = (base_speed[:, 1:].norm(dim=1) <= 0.10) & (base_speed[:, 0].abs() <= 0.20)
        # The planner's wrist targets refer to panda_hand in world axes.
        # Convert its nominal world yaw (-0.8*pi) into the door frame (yaw pi).
        stage = self._task_stage
        unlatch = stage == 3
        wrist = quat_mul(
            quat_conjugate(self.door.data.root_quat_w),
            self.robot.data.body_quat_w[:, self._pull_wrist_idx],
        )
        hard_stop = self.door.data.joint_pos_limits[:, self._door_hinge_joint_idx].abs().amin(dim=1)
        press_pitch = 0.85 * (handle_angle / hard_stop.clamp_min(0.05)).clamp(0, 1)
        # Compare directly to the planner's panda_hand targets. The planner
        # describes offsets in world axes at a door yaw of pi, so flip XY.
        wrist_roll = torch.full_like(handle_angle, math.pi / 2)
        wrist_yaw = torch.full_like(handle_angle, 0.2 * math.pi)
        neutral_target = quat_from_euler_xyz(wrist_roll, torch.zeros_like(press_pitch), wrist_yaw)
        press_target = quat_from_euler_xyz(wrist_roll + 0.27, press_pitch, wrist_yaw)
        neutral_error = 2 * (wrist * neutral_target).sum(dim=1).abs().clamp(0, 1).acos()
        press_error = 2 * (wrist * press_target).sum(dim=1).abs().clamp(0, 1).acos()
        pregrasp_error = 2 * (wrist * self._task_pregrasp_quat).sum(dim=1).abs().clamp(0, 1).acos()
        grasp_error = 2 * (wrist * self._task_grasp_quat).sum(dim=1).abs().clamp(0, 1).acos()
        wrist_error = torch.where(stage == 1, pregrasp_error, neutral_error)
        wrist_error = torch.where(stage == 2, grasp_error, wrist_error)
        wrist_error = torch.where(unlatch, press_error, wrist_error)
        wrist_xyz = quat_apply(
            quat_conjugate(self.door.data.root_quat_w),
            self.robot.data.body_pos_w[:, self._pull_wrist_idx] - self.door.data.root_pos_w,
        ) - self._task_door_bbox.mean(dim=1)
        pregrasp_xyz = closed_lever + self._task_pregrasp_offset
        grasp_xyz = closed_lever + wrist_xyz.new_tensor((-0.065, 0.004, 0.02))
        press_fraction = press_pitch / 0.85
        press_xyz = grasp_xyz + press_fraction[:, None] * wrist_xyz.new_tensor((0.0, -0.005, -0.06))
        pregrasp_wrist_distance = (wrist_xyz - pregrasp_xyz).norm(dim=1)
        grasp_wrist_distance = (wrist_xyz - grasp_xyz).norm(dim=1)
        press_wrist_distance = (wrist_xyz - press_xyz).norm(dim=1)
        grasp_alignment = 1 / (1 + grasp_error / 0.35)
        pregrasp_alignment = 1 / (1 + pregrasp_error / 0.35)
        pregrasp_pose = 1 / (1 + pregrasp_wrist_distance / 0.10) + 2 * pregrasp_alignment
        robot, door = self.robot.data, self.door.data
        press_point_w = door.body_pos_w[:, self._task_handle_idx] + quat_apply(
            door.body_quat_w[:, self._task_handle_idx], self._task_press_point
        )
        finger_q = robot.body_quat_w[:, self._task_finger_indices]
        tip_w = robot.body_pos_w[:, self._task_finger_indices] + quat_apply(
            finger_q, self._task_tip_offset.expand_as(finger_q[..., :3])
        )
        finger_tip_distance = (tip_w - press_point_w[:, None]).norm(dim=-1)
        tip_distance = finger_tip_distance.amin(dim=1)
        # Use the signed position across the finger gap to distinguish a
        # straddled lever from one just outside either fingertip.
        tip_span = tip_w[:, 1] - tip_w[:, 0]
        tip_span_sq = tip_span.square().sum(dim=1)
        point_from_left = press_point_w - tip_w[:, 0]
        gap_fraction = (point_from_left * tip_span).sum(dim=1) / tip_span_sq.clamp_min(1e-8)
        gap_offset = (point_from_left - gap_fraction[:, None] * tip_span).norm(dim=1)
        from_center = (press_point_w - tip_w.mean(dim=1)).norm(dim=1)
        lever_between_tips = (
            (tip_span_sq > 1e-8) & (gap_fraction >= 0.20) & (gap_fraction <= 0.80) & (gap_offset < 0.02)
        )
        # Measure proximity to the physical lever box in the moving handle frame.
        handle_q = door.body_quat_w[:, self._task_handle_idx]
        handle_p = door.body_pos_w[:, self._task_handle_idx]
        handle_inverse = quat_conjugate(handle_q)[:, None, :].expand(-1, 2, -1)
        tip_handle_local = quat_apply(handle_inverse, tip_w - handle_p[:, None])
        patch_outside = (
            (tip_handle_local - self._task_lever_patch_center[:, None]).abs()
            - self._task_lever_patch_half_size[:, None]
        ).clamp_min(0)
        patch_distance = patch_outside.norm(dim=-1)
        tip_box_distance = patch_distance.amin(dim=1)
        contact_proximity = 1 / (1 + tip_box_distance / 0.02)
        grasp_pose = self.cfg.pull_grasp_patch_weight * contact_proximity + grasp_alignment
        inverse_handle_q = handle_inverse[:, 0]
        wrist_local = quat_apply(
            inverse_handle_q, robot.body_pos_w[:, self._pull_wrist_idx] - handle_p
        )
        wrist_local_quat = quat_mul(inverse_handle_q, robot.body_quat_w[:, self._pull_wrist_idx])
        position_error = (wrist_local - self._task_unlatch_wrist_pos).norm(dim=1)
        angle_error = 2 * (wrist_local_quat * self._task_unlatch_wrist_quat).sum(dim=1).abs().clamp(0, 1).acos()
        endpoint_alignment = 0.5 / (1 + position_error / 0.05) + 0.5 / (1 + angle_error / 0.35)
        press_pose = 4 * contact_proximity + self.cfg.pull_unlatch_endpoint_weight * (
            0.25 + 0.75 * contact_proximity
        ) * endpoint_alignment
        pregrasp_yaw_error = yaw_delta - 0.30
        pregrasp_yaw_error = torch.atan2(pregrasp_yaw_error.sin(), pregrasp_yaw_error.cos())
        unlatch_yaw_error = torch.atan2(yaw_delta.sin(), yaw_delta.cos())
        yaw_error = torch.where(unlatch, unlatch_yaw_error, pregrasp_yaw_error)
        yaw_score = torch.exp(-(pregrasp_yaw_error / 0.35).square())
        press_yaw_score = torch.exp(-(unlatch_yaw_error / 0.35).square())
        chassis_q = self.robot.data.body_quat_w[:, self._robot_base_body_link_idx]
        chassis_up_z = 1 - 2 * chassis_q[:, 1:3].square().sum(dim=1)
        chassis_tilt = chassis_up_z.clamp(-1, 1).acos()
        stable = (yaw_error.abs() < 0.35) & (chassis_tilt < 0.14) & base_settled
        patch_contacts = fingers & (patch_distance <= 0.02)
        close_finger_contact = patch_contacts.any(dim=1)
        lever_press_contact = close_finger_contact & (panel_force <= 2.0)
        relative_wrist_angular_speed = (
            robot.body_ang_vel_w[:, self._pull_wrist_idx] - door.body_ang_vel_w[:, self._task_handle_idx]
        ).norm(dim=1)
        wrist_steadiness = 1 / (1 + (relative_wrist_angular_speed / 1.0).square())
        patch_finger_count = patch_contacts.float().sum(dim=1)
        patch_bilateral_contact = patch_contacts.all(dim=1).float()
        grasp_potential = 0.25 * patch_finger_count + 0.75 * patch_bilateral_contact
        grasp_shaping = (
            0.12 * contact_proximity * close_finger_contact
            + 0.05 * patch_finger_count + 0.25 * patch_bilateral_contact
        )
        engagement = contact_proximity * close_finger_contact * (0.35 + 0.65 * patch_bilateral_contact)
        early_pull = ((0.50 - opening) / 0.20).clamp(0, 1)
        pull_stance = torch.exp(-(live_stance_x.abs() / 0.18))
        handoff_target = torch.stack((base[:, 0] + 0.35, base[:, 1]), dim=1)
        handoff = 1 / (1 + 3 * handoff_target.norm(dim=1))
        progress, lateral = base[:, 0], base[:, 1].abs()
        half_width = (self._task_door_bbox[:, 1, 1] - self._task_door_bbox[:, 0, 1]) / 2
        inside = lateral < half_width - self.cfg.pull_edge_clearance
        entered = (progress >= 0) & inside
        exit_progress = (1 - (self.cfg.pull_exit_distance - progress).clamp_min(0)).clamp(0, 1)
        # Positions and bounded angular progress give directional increments, including
        # negative reward for undoing progress. There is no per-step payment for waiting.
        potentials = torch.stack((
            1 / (1 + 2 * base_error) + 0.5 / (1 + 4 * arm_error) + 0.75 * heading,
            pregrasp_pose + 0.5 * yaw_score + stance,
            grasp_potential + 0.5 * yaw_score + stance + grasp_pose,
            0.75 * engagement + stance + press_pose + 0.5 * press_yaw_score,
            2 * swing + pull_stance + early_pull * (contact_proximity + 0.75 * engagement),
            handoff + swing + 0.5 * block,
            (distance / 0.22).clamp(0, 1) + 0.5 * swing,
            (progress + 1).clamp(0, 1) + 0.5 / (1 + 4 * lateral) + 0.35 * swing,
            2 * exit_progress + 0.5 / (1 + 4 * lateral),
        ), dim=1)
        conditions = torch.stack((
            stance_ready & (progress < -0.25) & (arm_error < 0.25),
            (pregrasp_wrist_distance < 0.08) & stable & (panel_force <= 2.0),
            lever_press_contact & stable,
            lever_press_contact & ~self._door_latch_is_locked & (press > 0.92) & stable,
            touch & (opening >= self.cfg.pull_open_angle),
            block & (opening > 0.85) & (progress > -0.75) & (progress < 0.05),
            ~touch & (distance > 0.14) & (opening > 0.72),
            entered & (opening > 0.62),
            (progress >= self.cfg.pull_exit_distance) & inside,
        ), dim=1)
        select = stage[:, None]
        potential = potentials.gather(1, select).squeeze(1)
        delta = torch.where(torch.isfinite(self._task_potential), potential - self._task_potential, 0.0)
        gate = conditions.gather(1, select).squeeze(1) & ((stage >= 2) | facing_door)
        self._task_gate_steps = torch.where(gate, self._task_gate_steps + 1, 0)
        gate_steps_required = torch.where(unlatch, self.cfg.pull_press_hold_steps, 3)
        complete = gate & ((stage >= 4) | (self._task_gate_steps >= gate_steps_required))
        self._task_stage_steps.add_(1)
        stage_timeout = (self._task_stage_steps >= self._task_stage_limits[stage]) & ~complete
        last_stage = len(self.cfg.pull_stages) - 1
        self._task_success = complete & (stage == last_stage)
        # Approaching from the far side or bypassing the jamb cannot satisfy the crossing.
        bypass = (progress >= 0) & ~inside
        premature = (progress > 0.10) & (stage < 7)
        escaped = (base[:, :2].norm(dim=1) > 2.8)
        valid = torch.isfinite(potentials).all(dim=1)
        for asset in (self.robot, self.door):
            valid &= torch.isfinite(asset.data.root_state_w).all(dim=1)
            valid &= torch.isfinite(asset.data.joint_pos).all(dim=1)
            valid &= torch.isfinite(asset.data.joint_vel).all(dim=1)
        valid &= torch.isfinite(self.robot_dof_targets).all(dim=1)
        valid &= torch.isfinite(self._door_latch_hinge_threshold_rad)
        self.extras["task/invalid_state_fraction"] = (~valid).float().mean()
        failure = bypass | premature | escaped | ~valid
        self._task_success &= ~failure
        advance = complete & ~failure & (stage < last_stage)
        self._task_reward = (self.cfg.pull_progress_reward * delta + self.cfg.pull_stage_bonus * advance
                             + self.cfg.pull_success_bonus * self._task_success - self.cfg.pull_failure_cost * failure)
        engagement_stage_weight = (stage == 2).float() + (stage == 3).float()
        engagement_stage_weight += (stage == 4).float() * early_pull
        self._task_reward += torch.where(~failure, engagement_stage_weight * grasp_shaping, 0.0)
        # The latch unlocks on increasing handle angle. Pay only a new peak
        # during verified handle contact, so repeated taps cannot farm reward.
        pressing = ((stage == 2) | (stage == 3)) & lever_press_contact & stable & ~failure
        press_gain = torch.where(pressing, (press - self._pull_press_peak).clamp_min(0), 0.0)
        self._pull_press_peak += press_gain
        self._task_reward += 30.0 * press_gain
        # Pay only for a new best continuous hold. A slip resets the streak, but
        # replaying the same hold duration earns no extra bonus.
        holding_press = unlatch & gate & ~failure
        hold_steps = self._task_gate_steps.clamp_max(self.cfg.pull_press_hold_steps)
        hold_gain = torch.where(holding_press, (hold_steps - self._pull_hold_peak).clamp_min(0), 0)
        self._pull_hold_peak += hold_gain
        hold_reward = self.cfg.pull_press_hold_bonus * hold_gain * wrist_steadiness / self.cfg.pull_press_hold_steps
        self._task_reward += torch.where(holding_press, hold_reward, 0.0)
        unlatch_count = unlatch.sum().clamp_min(1)
        self.extras["task/unlatch_hold_fraction"] = holding_press.sum() / unlatch_count
        self.extras["task/unlatch_hold_steps"] = torch.where(unlatch, hold_steps, 0).sum() / unlatch_count
        self.extras["task/unlatch_hold_reward"] = torch.where(holding_press, hold_reward, 0.0).sum() / unlatch_count
        self.extras["task/unlatch_relative_wrist_speed_rad_s"] = (
            torch.where(unlatch, relative_wrist_angular_speed, 0.0).sum() / unlatch_count
        )
        early_hand_stage = (stage >= 1) & (stage <= 3)
        self._task_reward -= 0.35 * panel_load * early_hand_stage
        self.extras["task/early_finger_panel_contact_fraction"] = (
            (early_hand_stage & (panel_force > 2.0)).sum() / early_hand_stage.sum().clamp_min(1)
        )
        self.extras["task/early_finger_panel_force_n"] = (
            (panel_force * early_hand_stage).sum() / early_hand_stage.sum().clamp_min(1)
        )
        self._task_reward = torch.where(valid, self._task_reward, -self.cfg.pull_failure_cost)
        self.extras["task/eligible_lever_press_fraction"] = (
            pressing.sum() / ((stage == 2) | (stage == 3)).sum().clamp_min(1)
        )
        self.extras["task/wrist_error_rad"] = wrist_error.mean()
        self.extras["task/fingertip_press_distance_m"] = (
            (tip_distance * early_hand_stage).sum() / early_hand_stage.sum().clamp_min(1)
        )
        self.extras["task/chassis_tilt_rad"] = chassis_tilt.mean()
        self.extras["task/chassis_stable_fraction"] = stable.float().mean()
        self.extras["task/grasp_press_progress"] = press_gain.mean()
        target_distance = torch.where(unlatch, press_wrist_distance, grasp_wrist_distance)
        target_distance = torch.where(stage == 1, pregrasp_wrist_distance, target_distance)
        self.extras["task/wrist_target_distance_m"] = target_distance.mean()
        grasp_stage = (stage == 2).float()
        grasp_count = grasp_stage.sum().clamp_min(1)
        self.extras["task/grasp_distance"] = (distance * grasp_stage).sum() / grasp_count
        self.extras["task/grasp_touch_fraction"] = (touch * grasp_stage).sum() / grasp_count
        hand_stage = (stage == 2) | unlatch
        hand_count = hand_stage.sum().clamp_min(1)
        self.extras["task/lever_between_tips_fraction"] = (lever_between_tips & hand_stage).sum() / hand_count
        self.extras["task/lever_to_tip_midpoint_m"] = torch.where(hand_stage, from_center, 0.0).sum() / hand_count
        self.extras["task/grasp_gate_fraction"] = ((lever_press_contact & stable) * grasp_stage).sum() / grasp_count
        self.extras["task/grasp_tip_lever_patch_distance_m"] = torch.where(
            grasp_stage > 0, tip_box_distance, 0.0
        ).sum() / grasp_count
        self.extras["task/grasp_lever_patch_proximity"] = torch.where(
            grasp_stage > 0, contact_proximity, 0.0
        ).sum() / grasp_count
        self.extras["task/grasp_alignment_fraction"] = ((alignment > 0.35) * grasp_stage).sum() / grasp_count
        self.extras["task/grasp_distance_fraction"] = ((distance < 0.06) * grasp_stage).sum() / grasp_count
        self.extras["task/grasp_stance_fraction"] = (stance_ready * grasp_stage).sum() / grasp_count
        self.extras["task/grasp_settled_fraction"] = (base_settled * grasp_stage).sum() / grasp_count
        self.extras["task/grasp_two_finger_fraction"] = (fingers.all(dim=1) * grasp_stage).sum() / grasp_count
        self._task_gate_steps.masked_fill_(advance, 0)
        self._task_stage_steps -= torch.where(advance, self._task_stage_limits[stage], 0)
        stage.add_(advance.long())
        self._task_potential = potentials.gather(1, stage[:, None]).squeeze(1)
        elapsed = self.episode_length_buf + self._pull_elapsed_offset
        timeout = stage_timeout | (elapsed >= self.max_trial_steps - 1)
        self._capture_pull_stage(torch.nonzero(advance & ~timeout, as_tuple=False).flatten())
        self.extras["task/stance_error_m"] = base_error.mean()
        self.extras["task/reach_distance"] = distance.mean()
        self.extras["task/panel_angle_rad"] = opening.mean()
        self.extras["task/handle_press_fraction"] = press.mean()
        for idx, name in enumerate(self.cfg.pull_stages):
            self.extras[f"task/stage_{name}_fraction"] = (stage == idx).float().mean()
        return self._task_success | failure, timeout & valid

    def _get_rewards(self) -> torch.Tensor:
        self._log_dr_metrics()
        if self.cfg.eureka_pull:
            penalties = self._compute_penalties()
            self.episode_reached_last_frame |= self._task_success
            self._update_success_metrics()
            reward = self._task_reward - self.cfg.pull_penalty_scale * penalties
            finite = torch.isfinite(reward)
            self.extras["task/invalid_reward_fraction"] = (~finite).float().mean()
            return torch.where(finite, reward, -self.cfg.pull_failure_cost)

        self._get_intermediate_values()
        key_body_pos_err, key_body_quat_err, door_err, base_joint_pos_err, arm_joint_pos_err, gripper_joint_pos_err, arx_joint_pos_err, base_joint_vel_err, arm_joint_vel_err = compute_tracking_error(
            robot_key_body_pos = self.robot_key_body_pos,
            robot_key_body_quat = self.robot_key_body_quat,
            door_joint_pos = self.door_joint_pos,
            robot_base_joint_pos = self.robot_base_joint_pos,
            robot_arm_joint_pos = self.robot_arm_joint_pos,
            robot_gripper_joint_pos = self.robot_finger_joint_pos,
            robot_arx_joint_pos = self.robot_arx_joint_pos,
            robot_base_joint_vel = self.robot_base_joint_vel,
            robot_arm_joint_vel = self.robot_arm_joint_vel,

            ref_robot_key_body_pos = self.ref_robot_key_body_pos,
            ref_robot_key_body_quat = self.ref_robot_key_body_quat,
            ref_door_joint_pos = self.ref_door_joint_pos,
            ref_robot_base_joint_pos = self.ref_robot_base_joint_pos,
            ref_robot_arm_joint_pos = self.ref_robot_arm_joint_pos,
            ref_robot_gripper_joint_pos = self.ref_robot_finger_joint_pos,
            ref_robot_arx_joint_pos = self.ref_robot_arx_joint_pos,
            ref_robot_base_joint_vel = self.ref_robot_base_joint_vel,
            ref_robot_arm_joint_vel = self.ref_robot_arm_joint_vel,
        )

        self.extras["error/key_body_pos_err"] = math.sqrt(max(key_body_pos_err.reshape(self.num_envs, -1).mean().item(), 0.0))
        self.extras["error/key_body_quat_err"] = math.sqrt(max(key_body_quat_err.reshape(self.num_envs, -1).mean().item(), 0.0))
        self.extras["error/door_err"] = math.sqrt(max(door_err.reshape(self.num_envs, -1).mean().item(), 0.0))
        self.extras["error/base_joint_pos_err"] = math.sqrt(
            max(base_joint_pos_err.reshape(self.num_envs, -1).mean().item() / len(self.cfg.base_joints), 0.0)
        )
        self.extras["error/arm_joint_pos_err"] = math.sqrt(
            max(arm_joint_pos_err.reshape(self.num_envs, -1).mean().item() / len(self.cfg.arm_joints), 0.0)
        )
        self.extras["error/gripper_joint_pos_err"] = math.sqrt(
            max(gripper_joint_pos_err.reshape(self.num_envs, -1).mean().item() / len(self.cfg.finger_joints), 0.0)
        )
        self.extras["error/arx_joint_pos_err"] = math.sqrt(
            max(arx_joint_pos_err.reshape(self.num_envs, -1).mean().item() / max(len(self.cfg.arx_joints), 1), 0.0)
        )
        # self.extras["error/base_joint_vel_err"] = base_joint_vel_err.mean()
        # self.extras["error/arm_joint_vel_err"] = arm_joint_vel_err.mean()

        if self.prob_get_first_key_frame is not None:
            self.extras["reset/prob_get_first_key_frame"] = float(self.prob_get_first_key_frame)

        # Use filtered handle-hand force. Do not use net_forces_w here because
        # net_forces_w includes all contacts acting on Door/link_2.
        contact_forces_door2 = self._get_filtered_contact_force_w(
            self.scene.sensors["contact_forces_door2"],
            expected_num_envs=self.num_envs,
        )
        # gripper<->handle force (panda_hand + both fingers, summed). Feeds the PULL-side
        # gripper<->handle contact reward below, which is binary (any contact above 1 N counts) --
        # nothing here bounds how hard the fingers may squeeze the handle.
        handle_force_norm = torch.linalg.vector_norm(contact_forces_door2, dim=-1)
        self.extras["stats/filtered_handle_force_norm_mean"] = float(handle_force_norm.mean().detach().cpu().item())
        self.extras["stats/filtered_handle_force_norm_max"] = float(handle_force_norm.max().detach().cpu().item())

        # --- PUSH-only palm-handle contact reward ---------------------------------------------------
        # Reward panda_hand pressing the handle (link_2) during the grasp->push-open window
        # (ref_hinge_contact_mask == keyframes 2..5). Binary bonus, push envs only. On PUSH the
        # finger-inclusive hinge_gripper_contact reward below is gated off, so fingers touching the
        # handle are no longer rewarded for pushing. Pull is untouched.
        is_push_env = self._get_is_push_env()  # [num_envs] float (1 push / 0 pull)
        contact_forces_door2_palm = self._get_filtered_contact_force_w(
            self.scene.sensors["contact_forces_door2_palm"],
            expected_num_envs=self.num_envs,
        )
        palm_handle_force_norm = torch.linalg.vector_norm(contact_forces_door2_palm, dim=-1)
        palm_handle_contact = (palm_handle_force_norm > self.cfg.handle_contact_force_threshold).to(
            dtype=palm_handle_force_norm.dtype
        )
        weighted_palm_handle_reward = (
            self.palm_handle_reward_w
            * self.ref_hinge_contact_mask.squeeze()
            * is_push_env
            * palm_handle_contact
        )
        self.extras["reward/palm_handle_push_reward"] = weighted_palm_handle_reward.mean().item()
        self.extras["stats/palm_handle_force_norm_max"] = float(palm_handle_force_norm.max().detach().cpu().item())

        # --- PULL-only gripper<->handle contact reward ----------------------------------------------
        # Separated out of compute_deep_mimic_rewards (this is a task/contact reward, not a tracking
        # term). Binary bonus for the GRIPPER touching the handle (link_2) during the grasp/pull
        # window (ref_hinge_contact_mask), gated to PULL envs (1 - is_push); PUSH uses the palm-only
        # reward above instead. Reuses handle_force_norm computed above (||contact_forces_door2||),
        # whose filter is the whole gripper: panda_hand plus panda_leftfinger/panda_rightfinger (see
        # HANDLE_CONTACT_FILTER_PRIM_PATHS). The force matrix is summed over those three, so this
        # rewards contact by the gripper as a unit, not a two-sided pinch specifically.
        hinge_gripper_contact = (handle_force_norm > self.cfg.handle_contact_force_threshold).to(
            dtype=handle_force_norm.dtype
        )
        weighted_hinge_gripper_contact_reward = (
            self.hinge_gripper_contact_reward_w
            * self.ref_hinge_contact_mask.squeeze()
            * (1.0 - is_push_env)
            * hinge_gripper_contact
        )
        self.extras["reward/hinge_gripper_contact_pull_reward"] = (
            weighted_hinge_gripper_contact_reward.mean().item()
        )

        # finger<->panel force (gripper fingers vs door panel Door/link_1). DIAGNOSTIC ONLY -- it
        # drives no reward term; the old finger<->door contact penalty went away with the LEAP hand.
        contact_forces_door_panel = self._get_filtered_contact_force_w(
            self.scene.sensors["contact_forces_door_panel"],
            expected_num_envs=self.num_envs,
        )
        panel_force_norm = torch.linalg.vector_norm(contact_forces_door_panel, dim=-1)
        self.extras["stats/panel_contact_force_norm_max"] = float(panel_force_norm.max().detach().cpu().item())

        # Diagnostic contact forces surfaced for the eval/play scripts to print: (1) franka<->arx
        # (self-collision of the franka arm against the arx/x5 camera arm) and (2) the fingers
        # <->panel. Store per-env tensors as attributes + max/mean in extras.
        franka_arx_force_norm = self._get_franka_arx_contact_force_norm()
        self.franka_arx_contact_force_norm = franka_arx_force_norm
        self.finger_panel_contact_force_norm = panel_force_norm
        self.finger_handle_contact_force_norm = handle_force_norm
        self.extras["stats/franka_arx_contact_force_norm_max"] = float(franka_arx_force_norm.max().detach().cpu().item())
        self.extras["stats/franka_arx_contact_force_norm_mean"] = float(franka_arx_force_norm.mean().detach().cpu().item())
        self.extras["stats/finger_panel_contact_force_norm_mean"] = float(panel_force_norm.mean().detach().cpu().item())
        # Also REPORT the finger<->panel normal force during the PREGRASP->GRASP stage
        # (ref_grasp_stage_mask, keyframes 1..3) for debugging. Masked mean = 0 when no env is there.
        grasp_stage = (self.ref_grasp_stage_mask.squeeze() > 0).to(panel_force_norm.dtype)
        grasp_denom = grasp_stage.sum().clamp(min=1.0)
        self.extras["finger_panel_normal_forces_mean"] = float(
            ((panel_force_norm * grasp_stage).sum() / grasp_denom).detach().cpu().item()
        )

        deep_mimic_reward = compute_deep_mimic_rewards(
            robot_key_body_pos = self.robot_key_body_pos, 
            robot_key_body_quat = self.robot_key_body_quat, 
            door_joint_pos = self.door_joint_pos,
            robot_base_joint_pos = self.robot_base_joint_pos,
            robot_arm_joint_pos = self.robot_arm_joint_pos,
            robot_gripper_joint_pos = self.robot_finger_joint_pos,
            robot_arx_joint_pos = self.robot_arx_joint_pos,
            robot_base_joint_vel = self.robot_base_joint_vel,
            robot_arm_joint_vel = self.robot_arm_joint_vel,
            robot_body_lin_vel = self.robot_body_lin_vel,
            robot_body_ang_vel = self.robot_body_ang_vel,

            ref_robot_key_body_pos = self.ref_robot_key_body_pos, 
            ref_robot_key_body_quat = self.ref_robot_key_body_quat, 
            ref_door_joint_pos = self.ref_door_joint_pos,
            ref_robot_base_joint_pos = self.ref_robot_base_joint_pos,
            ref_robot_arm_joint_pos = self.ref_robot_arm_joint_pos,
            ref_robot_gripper_joint_pos = self.ref_robot_finger_joint_pos,
            ref_robot_arx_joint_pos = self.ref_robot_arx_joint_pos,
            ref_robot_base_joint_vel = self.ref_robot_base_joint_vel,
            ref_robot_arm_joint_vel = self.ref_robot_arm_joint_vel,
            ref_robot_body_lin_vel = self.ref_robot_body_lin_vel,
            ref_robot_body_ang_vel = self.ref_robot_body_ang_vel,

            robot_key_body_pos_scale = self.robot_key_body_pos_scale, 
            robot_key_body_quat_scale = self.robot_body_quat_scale,
            door_joint_pos_scale = self.door_joint_pos_scale,
            robot_base_joint_pos_scale = self.robot_base_joint_pos_scale,
            robot_arm_joint_pos_scale = self.robot_arm_joint_pos_scale,
            robot_gripper_joint_pos_scale = self.robot_gripper_joint_pos_scale,
            robot_base_joint_vel_scale = self.robot_base_joint_vel_scale,
            robot_arm_joint_vel_scale = self.robot_arm_joint_vel_scale,
            robot_body_lin_vel_scale = self.robot_body_lin_vel_scale,
            robot_body_ang_vel_scale = self.robot_body_ang_vel_scale,

            robot_key_body_pos_w = self.robot_key_body_pos_w, 
            robot_key_body_quat_w = self.robot_body_quat_w,
            door_joint_pos_w = self.door_joint_pos_w,
            robot_base_joint_pos_w = self.robot_base_joint_pos_w,
            robot_arm_joint_pos_w = self.robot_arm_joint_pos_w,
            robot_gripper_joint_pos_w = self.robot_gripper_joint_pos_w,
            robot_arx_joint_pos_w = self.robot_arx_joint_pos_w,
            robot_base_joint_vel_w = self.robot_base_joint_vel_w,
            robot_arm_joint_vel_w = self.robot_arm_joint_vel_w,
            robot_body_lin_vel_w = self.robot_body_lin_vel_w,
            robot_body_ang_vel_w = self.robot_body_ang_vel_w,
        )

        arx_tuck_joint_pos_diff = hinge_angle_diff(
            self._robot_arx_tuck_joint_pos_target.unsqueeze(0),
            self.robot_arx_joint_pos,
        )
        arx_tuck_joint_pos_err = torch.sum(arx_tuck_joint_pos_diff * arx_tuck_joint_pos_diff, dim=-1)
        arx_tuck_reward = torch.exp(-self.robot_arx_tuck_joint_pos_scale * arx_tuck_joint_pos_err)
        weighted_arx_tuck_reward = self.robot_arx_tuck_joint_pos_w * arx_tuck_reward
        self.extras["reward/arx_tuck_reward"] = weighted_arx_tuck_reward.mean().item()

        # All per-step penalties (joint-limit, self-collision, base/x5/franka-box door contact),
        # summed. Grouped in one method so the reward assembly below reads as reward - penalties.
        total_penalty = self._compute_penalties()
        self._update_success_metrics()

        # 1. Base alive reward: small constant for remaining active
        alive_base = self.alive_base 
        
        # 2. Difficulty Bonus: Extra points for staying alive during contact
        # self.ref_hinge_contact_mask is 1.0 when grasping/pulling
        alive_bonus = self.alive_bonus * self.ref_hinge_contact_mask.squeeze()
        
        total_alive_reward = alive_base + alive_bonus

        # 3. Combine with tracking reward and termination penalty
        is_killed = self.reset_terminated
        termination_penalty = self.termination_penalty
        
        final_reward = (
            deep_mimic_reward
            + weighted_arx_tuck_reward
            + total_alive_reward
            + weighted_palm_handle_reward             # PUSH-only palm-handle contact reward
            + weighted_hinge_gripper_contact_reward   # PULL-only gripper<->handle contact reward
            - total_penalty
        )
        final_reward = torch.where(is_killed, final_reward + termination_penalty, final_reward)

        return final_reward

    def _pull_crossing_success(self):
        return self._task_success

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.cfg.eureka_pull:
            return self._advance_pull_task()
        reached_last_frame = self._get_reached_last_frame_mask()
        time_out = (self.episode_length_buf >= self.max_trial_steps - 1) | reached_last_frame
        if not self.early_stopping:
            return torch.zeros_like(time_out), time_out
        self._get_intermediate_values()
        progress = min(self._get_curriculum_step_count() / self.reset_progress_total, 1.0)
        # Diagnostic override: force the drift-threshold curriculum to a fixed progress in [0, 1]
        # (e.g. 1.0 = loosest/highest thresholds) so a teacher test isn't killed by the tight
        # early-schedule deltas. Set via base_env.drift_threshold_progress_override; None = normal.
        _progress_override = getattr(self, "drift_threshold_progress_override", None)
        if _progress_override is not None:
            progress = min(max(float(_progress_override), 0.0), 1.0)
        reset_key_body_pos_delta = self.reset_key_body_pos_delta_min + (self.reset_key_body_pos_delta_max - self.reset_key_body_pos_delta_min) * progress
        reset_key_body_quat_delta = self.reset_key_body_quat_delta_min + (self.reset_key_body_quat_delta_max - self.reset_key_body_quat_delta_min) * progress
        reset_door_joint_pos_delta = self.reset_door_joint_pos_delta_min + (self.reset_door_joint_pos_delta_max - self.reset_door_joint_pos_delta_min) * progress
        self.extras["reset/reset_key_body_pos_delta"] = reset_key_body_pos_delta
        self.extras["reset/reset_key_body_quat_delta"] = reset_key_body_quat_delta
        self.extras["reset/reset_door_joint_pos_delta"] = reset_door_joint_pos_delta
        # reset_key_body_pos_delta = reset_key_body_pos_delta ** 2 * len(self.cfg.robot_reset_key_bodies)
        # reset_key_body_quat_delta = reset_key_body_quat_delta ** 2 * len(self.cfg.robot_reset_key_bodies)
        # reset_door_joint_pos_delta = reset_door_joint_pos_delta ** 2 * len(self.cfg.door_joint_names)
        reset_key_body_pos_delta = reset_key_body_pos_delta ** 2
        reset_key_body_quat_delta = reset_key_body_quat_delta ** 2
        reset_door_joint_pos_delta = reset_door_joint_pos_delta ** 2
        # Termination: robot/door tracking drift only. Neither the x5 arm nor the franka control
        # box ends the episode anymore -- both are discouraged by (high) contact penalties in
        # _get_rewards (x5: x5_door_contact_penalty_w) instead of hard termination. The x5-arm
        # contact is still computed here PURELY to keep logging its fraction to wandb.
        x5_arm_force_norm = self._get_x5_body_contact_force_norm(include_franka_box=False)
        unsafe_x5_arm_contact = x5_arm_force_norm > self.cfg.x5_body_contact_force_threshold
        key_body_pos_err, key_body_quat_err, door_err, base_joint_pos_err, arm_joint_pos_err, gripper_joint_pos_err, arx_joint_pos_err, base_joint_vel_err, arm_joint_vel_err = compute_tracking_error(
            robot_key_body_pos = self.robot_reset_key_body_pos,
            robot_key_body_quat = self.robot_key_body_quat,
            door_joint_pos = self.door_joint_pos,
            robot_base_joint_pos = self.robot_base_joint_pos,
            robot_arm_joint_pos = self.robot_arm_joint_pos,
            robot_gripper_joint_pos = self.robot_finger_joint_pos,
            robot_arx_joint_pos = self.robot_arx_joint_pos,
            robot_base_joint_vel = self.robot_base_joint_vel,
            robot_arm_joint_vel = self.robot_arm_joint_vel,

            ref_robot_key_body_pos = self.ref_robot_reset_key_body_pos,
            ref_robot_key_body_quat = self.ref_robot_key_body_quat,
            ref_door_joint_pos = self.ref_door_joint_pos,
            ref_robot_base_joint_pos = self.ref_robot_base_joint_pos,
            ref_robot_arm_joint_pos = self.ref_robot_arm_joint_pos,
            ref_robot_gripper_joint_pos = self.ref_robot_finger_joint_pos,
            ref_robot_arx_joint_pos = self.ref_robot_arx_joint_pos,
            ref_robot_base_joint_vel = self.ref_robot_base_joint_vel,
            ref_robot_arm_joint_vel = self.ref_robot_arm_joint_vel,
        )
        # Hard-termination failure modes are now robot/door tracking drift only; log each fraction
        # for diagnosis. x5-arm and franka-box door contact are (high) contact penalties in
        # _get_rewards, not terminations (x5 contact fraction is logged there as
        # stats/x5_body_unsafe_contact_frac).
        fail_robot_drift = (key_body_pos_err > reset_key_body_pos_delta) | (key_body_quat_err > reset_key_body_quat_delta)
        fail_door_drift = door_err > reset_door_joint_pos_delta
        self.extras["fail/robot_drift_frac"] = float(fail_robot_drift.float().mean().detach().cpu().item())
        self.extras["fail/door_drift_frac"] = float(fail_door_drift.float().mean().detach().cpu().item())
        # Logged-only (NOT a termination): fraction of envs with unsafe x5-arm door contact.
        self.extras["fail/x5_collision_frac"] = float(unsafe_x5_arm_contact.float().mean().detach().cpu().item())
        # Per-env termination-reason masks + the raw drift magnitudes vs their (curriculum) thresholds.
        # These let an offline diagnostic (scripts/rl_games/test_teacher_diagnose.py) attribute each
        # kill to robot-pose drift vs door-angle drift and see how far over threshold it went.
        self.extras["fail/robot_drift"] = fail_robot_drift.detach()
        self.extras["fail/door_drift"] = fail_door_drift.detach()
        self.extras["fail/key_body_pos_err"] = key_body_pos_err.detach()
        self.extras["fail/key_body_quat_err"] = key_body_quat_err.detach()
        self.extras["fail/door_err"] = door_err.detach()
        self.extras["fail/reset_key_body_pos_delta"] = float(reset_key_body_pos_delta)
        self.extras["fail/reset_key_body_quat_delta"] = float(reset_key_body_quat_delta)
        self.extras["fail/reset_door_joint_pos_delta"] = float(reset_door_joint_pos_delta)
        # Per-body / per-joint drift breakdown (BEFORE the max-reduction that compute_tracking_error
        # applies) so a single-env trace can name WHICH body/joint drifted and by how much. Errors are
        # squared (matching the thresholds above): pos in m^2, door in rad^2.
        pos_diff = self.ref_robot_reset_key_body_pos - self.robot_reset_key_body_pos          # [B, N, 3]
        self.extras["diag/key_body_pos_err_per_body"] = (pos_diff * pos_diff).sum(dim=-1).detach()  # [B, N]
        # Actual (measured) vs desired (reference) world positions per reset key body, so a trace can
        # print exactly where the body IS vs where the reference wants it.
        self.extras["diag/key_body_pos"] = self.robot_reset_key_body_pos.detach()             # [B, N, 3]
        self.extras["diag/ref_key_body_pos"] = self.ref_robot_reset_key_body_pos.detach()     # [B, N, 3]
        quat_diff = quat_diff_angle(self.robot_key_body_quat, self.ref_robot_key_body_quat)   # [B, M]
        self.extras["diag/key_body_quat_err_per_body"] = (quat_diff * quat_diff).detach()     # [B, M]
        door_diff = self.ref_door_joint_pos - self.door_joint_pos                             # [B, D]
        self.extras["diag/door_joint_pos"] = self.door_joint_pos.detach()
        self.extras["diag/ref_door_joint_pos"] = self.ref_door_joint_pos.detach()
        self.extras["diag/door_joint_err_per_joint"] = (door_diff * door_diff).detach()       # [B, D]
        self.extras["diag/reset_key_body_names"] = list(self._robot_reset_key_body_names)
        self.extras["diag/key_body_names"] = list(self._robot_key_body_names)
        return fail_robot_drift | fail_door_drift, time_out

    _pull_controller_fields = (
        "robot_dof_targets", "applied_robot_dof_targets", "_last_actual_robot_pd_targets",
        "_prev_action", "_prev_prev_action", "_action_latency_buf", "_action_target_history",
        "_base_velocity_history", "_base_velocity_target", "_episode_arm_target_bias",
        "_door_latch_is_locked", "_door_latch_hinge_threshold_rad", "_door_handle_effort_limits",
        "_door_panel_effort_limits", "_door_nominal_joint_stiffness", "_door_nominal_joint_damping",
        "_pull_press_peak", "_pull_hold_peak",
    )

    def _capture_pull_stage(self, env_ids: torch.Tensor):
        """Save policy-reached states in a ring for each environment and stage."""
        if not env_ids.numel() or self.cfg.pull_snapshot_reset_probability == 0:
            return
        sources = env_ids
        stage_index = self._task_stage[sources] - 1
        counts = self._pull_snapshot_counts[sources, stage_index]
        slots = (sources * self._pull_snapshot_counts.shape[1] + stage_index)
        slots = slots * self._pull_snapshot_capacity + counts.remainder(self._pull_snapshot_capacity)
        samples = {name: getattr(self, name)[sources] for name in self._pull_controller_fields}
        samples["elapsed"] = (self.episode_length_buf + self._pull_elapsed_offset)[sources]
        samples["stage_steps"] = self._task_stage_steps[sources]
        for name, asset in (("robot", self.robot), ("door", self.door)):
            samples[name + "_q"] = asset.data.joint_pos[sources]
            samples[name + "_qd"] = asset.data.joint_vel[sources]
            root = asset.data.root_state_w[sources].clone()
            root[:, :3] -= self.scene.env_origins[sources]
            samples[name + "_root"] = root
        for name, values in samples.items():
            if name not in self._pull_stage_snapshots:
                self._pull_stage_snapshots[name] = values.new_empty(
                    (self._pull_snapshot_counts.numel() * self._pull_snapshot_capacity, *values.shape[1:])
                )
            self._pull_stage_snapshots[name][slots] = values
        self._pull_snapshot_counts[sources, stage_index] += 1

    def _restore_pull_stage(self, env_ids: torch.Tensor):
        self._pull_start_stage[env_ids] = 0
        probability = self.cfg.pull_snapshot_reset_probability
        if probability == 0 or not self._pull_stage_snapshots:
            return
        counts = self._pull_snapshot_counts[env_ids]
        available = torch.cat((torch.ones_like(counts[:, :1], dtype=torch.bool), counts > 0), dim=1)
        selected = torch.multinomial(available * self._pull_reset_weights, 1).flatten()
        replay = selected > 0
        ids = env_ids[replay]
        if not ids.numel():
            return
        stage_index = selected[replay] - 1
        sample_counts = self._pull_snapshot_counts[ids, stage_index].clamp_max(self._pull_snapshot_capacity)
        sample = (torch.rand(len(ids), device=self.device) * sample_counts).long()
        slots = (ids * counts.shape[1] + stage_index) * self._pull_snapshot_capacity + sample
        cache = self._pull_stage_snapshots
        self._pull_elapsed_offset[ids] = cache["elapsed"][slots]
        self._task_stage_steps[ids] = cache["stage_steps"][slots]
        for name, asset in (("robot", self.robot), ("door", self.door)):
            root = cache[name + "_root"][slots]
            root[:, :3] += self.scene.env_origins[ids]
            asset.write_root_pose_to_sim(root[:, :7], ids)
            asset.write_root_velocity_to_sim(root[:, 7:], ids)
            asset.write_joint_state_to_sim(cache[name + "_q"][slots], cache[name + "_qd"][slots], env_ids=ids)
        for name in self._pull_controller_fields:
            getattr(self, name)[ids] = cache[name][slots]
        self.robot.set_joint_position_target(
            self._last_actual_robot_pd_targets[ids], joint_ids=self._robot_dof_idx, env_ids=ids
        )
        if self.base_control_mode == "velocity":
            self.robot.set_joint_velocity_target(
                self._base_velocity_target[ids], joint_ids=self._robot_base_dof_idx, env_ids=ids
            )
        self._apply_door_handle_effort_limits(ids)
        self._apply_door_latch_settings(ids)
        self._pull_start_stage[ids] = self._task_stage[ids] = stage_index + 1

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES

        # Count only finished episodes, before the simulator or curriculum resets their state.
        if hasattr(self, "_pull_episode_totals") and hasattr(self, "_pull_start_stage"):
            lengths = self.episode_length_buf[env_ids]
            completed = lengths > 0
            stage = self._pull_start_stage[env_ids]
            success = self._pull_crossing_success()[env_ids] & completed
            normal = completed & (stage == 0)
            reached = normal[:, None] & (
                self._task_stage[env_ids, None] >= self._pull_episode_stage_ids
            )
            outcomes = torch.cat(
                (torch.stack((completed.long(), success.long(), lengths), dim=1), reached.long()),
                dim=1,
            )
            self._pull_episode_totals.index_add_(0, stage, outcomes)

        arm_target_bias_scale = float(self._current_custom_param("pd_targets", "arm_target_bias_scale"))
        self._episode_arm_target_bias[env_ids] = arm_target_bias_scale * self._arm_target_bias_max * (
            2.0 * torch.rand((len(env_ids), self.num_arm_joints), device=self.device) - 1.0
        )
        self._arm_target_step_noise[env_ids] = 0.0

        # Each asset owns its positive mechanical hard stop; the shared environment mirrors it
        # below zero. Randomize the gap from the symmetric stop to the magnitude threshold.
        if not hasattr(self, "_door_latch_hinge_threshold_rad"):
            self._door_latch_hinge_threshold_rad = torch.empty(
                self.num_envs, device=self.device, dtype=torch.float32
            )
        gap_range = getattr(self.cfg, "door_handle_limit_margin_range_rad", None)
        if gap_range is None:
            raise ValueError("door_handle_limit_margin_range_rad must define the stop-to-threshold gap range.")
        margin_low, margin_high = map(float, gap_range)
        if margin_low < 0.0 or margin_high < margin_low:
            raise ValueError(
                "door_handle_limit_margin_range_rad must satisfy 0 <= MIN <= MAX, "
                f"got {gap_range!r}."
            )
        handle_joint_idx = int(self._door_hinge_joint_idx)
        handle_limits = self.door.data.joint_pos_limits[env_ids, handle_joint_idx]
        negative_stop = handle_limits[:, 0].abs()
        positive_stop = handle_limits[:, 1]
        if not torch.allclose(negative_stop, positive_stop, rtol=1e-5, atol=1e-6):
            raise RuntimeError(
                "Door joint_2 limits must be symmetric after environment initialization; "
                f"negative stops={negative_stop.tolist()}, positive stops={positive_stop.tolist()}."
            )
        hard_stop = torch.minimum(negative_stop, positive_stop)
        if torch.any(hard_stop < margin_low):
            raise ValueError(
                "A door's symmetric joint_2 stop is smaller than the minimum stop-to-threshold gap: "
                f"min_stop={float(hard_stop.min().item()):.4f} rad, gap_min={margin_low:.4f} rad."
            )
        margin = margin_low + (margin_high - margin_low) * torch.rand(
            len(env_ids), device=self.device
        )
        self._door_latch_hinge_threshold_rad[env_ids] = hard_stop - margin

        self._update_adr_ranges()
        if not self.use_motion_ref:
            self.prob_get_first_key_frame = None
            default_trial_steps = max(1, math.ceil(float(self.cfg.episode_length_s) / max(float(self.dt), 1e-6)))
            self.max_trial_steps[env_ids] = default_trial_steps
            self._sample_reset_randomization(env_ids)

            default_root_state = self.robot.data.default_root_state[env_ids]
            default_root_state[:, :3] += self.scene.env_origins[env_ids]

            self.joint_pos[env_ids] = self.robot.data.default_joint_pos[env_ids]
            self.joint_vel[env_ids] = self.robot.data.default_joint_vel[env_ids]
            if self.cfg.eureka_pull:
                idx = self._robot_base_xy_dof_idx
                xy = self._pull_initial_xy[self.env_asset_indices[env_ids]]
                self.joint_pos[env_ids[:, None], idx] += xy
            else:
                self._apply_spawn_noise(env_ids)
            if self.fixed_arx_pose and self.num_arx_joints > 0:
                self.joint_pos[env_ids[:, None], self._robot_arx_dof_idx[None, :]] = (
                    self._robot_arx_tuck_joint_pos_target.to(self.joint_pos).unsqueeze(0)
                )
                self.joint_vel[env_ids[:, None], self._robot_arx_dof_idx[None, :]] = 0.0
            if self.fixed_arx_pose and self.num_extra_camera_joints > 0:
                self.joint_pos[env_ids[:, None], self._robot_extra_camera_dof_idx[None, :]] = (
                    self._robot_extra_camera_default_pos.to(self.joint_pos).unsqueeze(0)
                )
                self.joint_vel[env_ids[:, None], self._robot_extra_camera_dof_idx[None, :]] = 0.0

            self.robot.write_root_pose_to_sim(default_root_state[:, :7], env_ids)
            self.robot.write_root_velocity_to_sim(default_root_state[:, 7:], env_ids)
            self.robot.write_joint_state_to_sim(self.joint_pos[env_ids], self.joint_vel[env_ids], None, env_ids)
            reset_pd_targets = self.joint_pos[env_ids].clone()
            reset_pd_targets[:, self._robot_arm_dof_idx] = self.clamp_arm_target_to_distillation_limits(
                reset_pd_targets[:, self._robot_arm_dof_idx]
            )
            self.robot.set_joint_position_target(reset_pd_targets, env_ids=env_ids)

            door_joint_pos = self.door.data.default_joint_pos[env_ids].clone()
            door_joint_vel = self.door.data.default_joint_vel[env_ids].clone()
            self.door.write_joint_state_to_sim(door_joint_pos, door_joint_vel, None, env_ids)

            self.robot_dof_targets[env_ids, :] = reset_pd_targets[:, self._robot_dof_idx]
            self.applied_robot_dof_targets[env_ids, :] = self.robot_dof_targets[env_ids, :]
            self._action_target_history[env_ids] = self.robot_dof_targets[env_ids].unsqueeze(1)
            self._base_velocity_history[env_ids] = 0.0
            self._base_velocity_target[env_ids] = 0.0
            if self.base_control_mode == "velocity":
                self.robot.set_joint_velocity_target(
                    self._base_velocity_target[env_ids], joint_ids=self._robot_base_dof_idx, env_ids=env_ids
                )
            self._prev_action[env_ids] = 0.0
            self._prev_prev_action[env_ids] = 0.0
            self.episode_reached_last_frame[env_ids] = False
            if self.cfg.eureka_pull:
                self._task_stage[env_ids] = 0
                self._task_gate_steps[env_ids] = 0
                self._pull_press_peak[env_ids] = 0
                self._pull_hold_peak[env_ids] = 0
                self._task_stage_steps[env_ids] = 0
                self._pull_elapsed_offset[env_ids] = 0
                self._task_potential[env_ids] = float("nan")
                self._task_success[env_ids] = False
                self._task_reward[env_ids] = 0
            self.episode_x5_collided[env_ids] = False
            self.episode_franka_box_collided[env_ids] = False
            super()._reset_idx(env_ids)
            self._sample_door_handle_effort_limits(env_ids)
            self._apply_door_handle_effort_limits(env_ids)
            self._sample_door_panel_effort_limits(env_ids)
            self._refresh_nominal_door_joint_gains(env_ids)
            self._reset_door_latch(env_ids, door_joint_pos)
            if self.cfg.eureka_pull:
                self._last_actual_robot_pd_targets[env_ids] = self.robot_dof_targets[env_ids]
                self._restore_pull_stage(env_ids)
            return

        reset_frame_idx, self.prob_get_first_key_frame = self.ref_motion_lib.reset(
            env_ids,
            step_count=self._get_curriculum_step_count(),
            reset_progress_total=self.reset_progress_total,
        )
        remaining_frames = torch.clamp(
            float(self.ref_motion_lib.num_frames - 1) - reset_frame_idx.to(dtype=torch.float32),
            min=0.0,
        )
        required_steps = torch.ceil(remaining_frames / max(float(self.ref_motion_lib.frame_step), 1e-6)).long() + 1
        self.max_trial_steps[env_ids] = torch.clamp(required_steps, min=1)
        self._sample_reset_randomization(env_ids)

        deep_mimic_initial_joint_pos = self.ref_motion_lib.get_robot_joint_pos(env_ids)
        deep_mimic_initial_joint_vel = torch.zeros_like(deep_mimic_initial_joint_pos)

        default_root_state = self.robot.data.default_root_state[env_ids]
        default_root_state[:, :3] += self.scene.env_origins[env_ids]

        self.joint_pos[env_ids] = self.robot.data.default_joint_pos[env_ids]
        self.joint_vel[env_ids] = self.robot.data.default_joint_vel[env_ids]
        self.joint_vel[env_ids[:, None], self._robot_dof_idx[None, :]] = deep_mimic_initial_joint_vel.to(self.joint_vel)[..., self.ref_robot_dof_idx]
        self.joint_pos[env_ids[:, None], self._robot_dof_idx[None, :]] = deep_mimic_initial_joint_pos.to(self.joint_pos)[..., self.ref_robot_dof_idx]
        self._apply_spawn_noise(env_ids)
        if self.fixed_arx_pose and self.num_arx_joints > 0:
            self.joint_pos[env_ids[:, None], self._robot_arx_dof_idx[None, :]] = (
                self._robot_arx_tuck_joint_pos_target.to(self.joint_pos).unsqueeze(0)
            )
            self.joint_vel[env_ids[:, None], self._robot_arx_dof_idx[None, :]] = 0.0
        if self.fixed_arx_pose and self.num_extra_camera_joints > 0:
            self.joint_pos[env_ids[:, None], self._robot_extra_camera_dof_idx[None, :]] = (
                self._robot_extra_camera_default_pos.to(self.joint_pos).unsqueeze(0)
            )
            self.joint_vel[env_ids[:, None], self._robot_extra_camera_dof_idx[None, :]] = 0.0

        self.robot.write_root_pose_to_sim(default_root_state[:, :7], env_ids)
        self.robot.write_root_velocity_to_sim(default_root_state[:, 7:], env_ids)
        self.robot.write_joint_state_to_sim(self.joint_pos[env_ids], self.joint_vel[env_ids], None, env_ids)
        reset_pd_targets = self.joint_pos[env_ids].clone()
        reset_pd_targets[:, self._robot_arm_dof_idx] = self.clamp_arm_target_to_distillation_limits(
            reset_pd_targets[:, self._robot_arm_dof_idx]
        )
        self.robot.set_joint_position_target(reset_pd_targets, env_ids=env_ids)

        door_joint_pos = self.ref_motion_lib.get_door_joint_pos(env_ids).to(self.door.data.joint_pos)
        door_joint_vel = self.door.data.default_joint_vel[env_ids].clone()

        self.door.write_joint_state_to_sim(door_joint_pos, door_joint_vel, None, env_ids)
        # self.door.set_joint_position_target(door_joint_pos, None, env_ids)

        self._prev_action[env_ids] = 0.0
        self._prev_prev_action[env_ids] = 0.0
        self.robot_dof_targets[env_ids, :] = reset_pd_targets[:, self._robot_dof_idx]
        self.applied_robot_dof_targets[env_ids, :] = self.robot_dof_targets[env_ids, :]
        self._action_target_history[env_ids] = self.robot_dof_targets[env_ids].unsqueeze(1)
        self._base_velocity_history[env_ids] = 0.0
        self._base_velocity_target[env_ids] = 0.0
        if self.base_control_mode == "velocity":
            self.robot.set_joint_velocity_target(
                self._base_velocity_target[env_ids], joint_ids=self._robot_base_dof_idx, env_ids=env_ids
            )
        self.episode_reached_last_frame[env_ids] = False
        self.episode_x5_collided[env_ids] = False
        self.episode_franka_box_collided[env_ids] = False
        super()._reset_idx(env_ids)
        self._sample_door_handle_effort_limits(env_ids)
        self._apply_door_handle_effort_limits(env_ids)
        self._sample_door_panel_effort_limits(env_ids)
        self._refresh_nominal_door_joint_gains(env_ids)
        self._reset_door_latch(env_ids, door_joint_pos)

    def close(self):
        return super().close()

@torch.jit.script
def compute_deep_mimic_rewards(
    robot_key_body_pos: torch.Tensor,
    robot_key_body_quat: torch.Tensor,
    door_joint_pos: torch.Tensor,
    robot_base_joint_pos: torch.Tensor,
    robot_arm_joint_pos: torch.Tensor,
    robot_gripper_joint_pos: torch.Tensor,
    robot_arx_joint_pos: torch.Tensor,
    robot_base_joint_vel: torch.Tensor,
    robot_arm_joint_vel: torch.Tensor,
    robot_body_lin_vel: torch.Tensor,
    robot_body_ang_vel: torch.Tensor,

    ref_robot_key_body_pos: torch.Tensor,
    ref_robot_key_body_quat: torch.Tensor,
    ref_door_joint_pos: torch.Tensor,
    ref_robot_base_joint_pos: torch.Tensor,
    ref_robot_arm_joint_pos: torch.Tensor,
    ref_robot_gripper_joint_pos: torch.Tensor,
    ref_robot_arx_joint_pos: torch.Tensor,
    ref_robot_base_joint_vel: torch.Tensor,
    ref_robot_arm_joint_vel: torch.Tensor,
    ref_robot_body_lin_vel: torch.Tensor,
    ref_robot_body_ang_vel: torch.Tensor,

    robot_key_body_pos_scale: float,
    robot_key_body_quat_scale: float,
    door_joint_pos_scale: float,
    robot_base_joint_pos_scale: float,
    robot_arm_joint_pos_scale: float,
    robot_gripper_joint_pos_scale: float,
    robot_base_joint_vel_scale: float,
    robot_arm_joint_vel_scale: float,
    robot_body_lin_vel_scale: float,
    robot_body_ang_vel_scale: float,

    robot_key_body_pos_w: float,
    robot_key_body_quat_w: float,
    door_joint_pos_w: float,
    robot_base_joint_pos_w: float,
    robot_arm_joint_pos_w: float,
    robot_gripper_joint_pos_w: float,
    robot_arx_joint_pos_w: float,
    robot_base_joint_vel_w: float,
    robot_arm_joint_vel_w: float,
    robot_body_lin_vel_w: float,
    robot_body_ang_vel_w: float,
) -> torch.Tensor:
    # ----------------------------------
    # Robot body position error
    # ----------------------------------
    # [B, N, 3]
    key_body_pos_diff = ref_robot_key_body_pos - robot_key_body_pos
    key_body_pos_err = torch.sum(key_body_pos_diff * key_body_pos_diff, dim=-1)  # [B, N]
    key_body_pos_err = torch.sum(key_body_pos_err, dim=-1)

    if robot_body_lin_vel_w != 0:
        robot_body_lin_vel_diff = ref_robot_body_lin_vel - robot_body_lin_vel
        robot_body_lin_vel_err = torch.sum(robot_body_lin_vel_diff * robot_body_lin_vel_diff, dim=-1)  # [B, N]
        robot_body_lin_vel_err = torch.sum(robot_body_lin_vel_err, dim=-1)
    else:
        robot_body_lin_vel_err = None
    if robot_body_ang_vel_w != 0:
        robot_body_ang_vel_diff = ref_robot_body_ang_vel - robot_body_ang_vel
        robot_body_ang_vel_err = torch.sum(robot_body_ang_vel_diff * robot_body_ang_vel_diff, dim=-1)  # [B, N]
        robot_body_ang_vel_err = torch.sum(robot_body_ang_vel_err, dim=-1)
    else:
        robot_body_ang_vel_err = None
    # ----------------------------------
    # Robot body orientation error
    # ----------------------------------
    # [B, N]
    key_body_quat_diff = quat_diff_angle(robot_key_body_quat, ref_robot_key_body_quat)
    key_body_quat_err = torch.sum(key_body_quat_diff * key_body_quat_diff, dim=-1)  # [B]
    # ----------------------------------
    # Door joint error
    # ----------------------------------
    door_diff = hinge_angle_diff(ref_door_joint_pos, door_joint_pos)
    door_err = torch.sum(door_diff * door_diff, dim=-1)  # [B]
    # ----------------------------------
    # Robot joint position error
    # ----------------------------------
    base_joint_pos_diff = ref_robot_base_joint_pos - robot_base_joint_pos
    base_joint_pos_err = torch.sum(base_joint_pos_diff * base_joint_pos_diff, dim=-1)  # [B]
    arm_joint_pos_diff = hinge_angle_diff(ref_robot_arm_joint_pos, robot_arm_joint_pos)
    arm_joint_pos_err = torch.sum(arm_joint_pos_diff * arm_joint_pos_diff, dim=-1)  # [B]
    # The gripper DOF is PRISMATIC (an opening in metres), so its error is a plain difference --
    # hinge_angle_diff would wrap it into [-pi, pi], which is meaningless for a linear joint.
    gripper_joint_pos_diff = ref_robot_gripper_joint_pos - robot_gripper_joint_pos
    gripper_joint_pos_err = torch.sum(gripper_joint_pos_diff * gripper_joint_pos_diff, dim=-1)  # [B]
    arx_joint_pos_diff = hinge_angle_diff(ref_robot_arx_joint_pos, robot_arx_joint_pos)
    arx_joint_pos_err = torch.sum(arx_joint_pos_diff * arx_joint_pos_diff, dim=-1)  # [B]

    base_joint_vel_diff = ref_robot_base_joint_vel - robot_base_joint_vel
    base_joint_vel_err = torch.sum(base_joint_vel_diff * base_joint_vel_diff, dim=-1)  # [B]
    arm_joint_vel_diff = ref_robot_arm_joint_vel - robot_arm_joint_vel
    arm_joint_vel_err = torch.sum(arm_joint_vel_diff * arm_joint_vel_diff, dim=-1)  # [B]

    # ----------------------------------
    # Exponential rewards (DeepMimic style)
    # ----------------------------------
    key_body_pos_r = torch.exp(-robot_key_body_pos_scale * key_body_pos_err)
    key_body_quat_r = torch.exp(-robot_key_body_quat_scale * key_body_quat_err)
    door_r = torch.exp(-door_joint_pos_scale * door_err)
    base_joint_pos_r = torch.exp(-robot_base_joint_pos_scale * base_joint_pos_err)
    arm_joint_pos_r = torch.exp(-robot_arm_joint_pos_scale * arm_joint_pos_err)
    gripper_joint_pos_r = torch.exp(-robot_gripper_joint_pos_scale * gripper_joint_pos_err)
    arx_joint_pos_r = torch.exp(-robot_arm_joint_pos_scale * arx_joint_pos_err)
    base_joint_vel_r = torch.exp(-robot_base_joint_vel_scale * base_joint_vel_err)
    arm_joint_vel_r = torch.exp(-robot_arm_joint_vel_scale * arm_joint_vel_err)
    if robot_body_lin_vel_err is not None:
        robot_body_lin_vel_r = torch.exp(-robot_body_lin_vel_scale * robot_body_lin_vel_err)
    else:
        robot_body_lin_vel_r = torch.zeros_like(key_body_pos_r)
    if robot_body_ang_vel_err is not None:
        robot_body_ang_vel_r = torch.exp(-robot_body_ang_vel_scale * robot_body_ang_vel_err)
    else:
        robot_body_ang_vel_r = torch.zeros_like(key_body_pos_r)

    # ----------------------------------
    # Final reward (pure DeepMimic tracking; contact/handle rewards live in _get_rewards)
    # ----------------------------------
    reward = robot_key_body_pos_w * key_body_pos_r\
         + robot_key_body_quat_w * key_body_quat_r\
         + door_joint_pos_w * door_r\
         + robot_base_joint_pos_w * base_joint_pos_r\
         + robot_arm_joint_pos_w * arm_joint_pos_r\
         + robot_gripper_joint_pos_w * gripper_joint_pos_r\
         + robot_arx_joint_pos_w * arx_joint_pos_r\
         + robot_base_joint_vel_w * base_joint_vel_r\
         + robot_arm_joint_vel_w * arm_joint_vel_r\
         + robot_body_lin_vel_w * robot_body_lin_vel_r\
         + robot_body_ang_vel_w * robot_body_ang_vel_r
    return reward

def compute_tracking_error(
    robot_key_body_pos: torch.Tensor,
    robot_key_body_quat: torch.Tensor,
    door_joint_pos: torch.Tensor,
    robot_base_joint_pos: torch.Tensor,
    robot_arm_joint_pos: torch.Tensor,
    robot_gripper_joint_pos: torch.Tensor,
    robot_arx_joint_pos: torch.Tensor,
    robot_base_joint_vel: torch.Tensor,
    robot_arm_joint_vel: torch.Tensor,

    ref_robot_key_body_pos: torch.Tensor,
    ref_robot_key_body_quat: torch.Tensor,
    ref_door_joint_pos: torch.Tensor,
    ref_robot_base_joint_pos: torch.Tensor,
    ref_robot_arm_joint_pos: torch.Tensor,
    ref_robot_gripper_joint_pos: torch.Tensor,
    ref_robot_arx_joint_pos: torch.Tensor,
    ref_robot_base_joint_vel: torch.Tensor,
    ref_robot_arm_joint_vel: torch.Tensor,
) -> torch.Tensor:
    # ----------------------------------
    # Robot body position error
    # ----------------------------------
    # [B, N, 3]
    key_body_pos_diff = ref_robot_key_body_pos - robot_key_body_pos
    key_body_pos_err = torch.sum(key_body_pos_diff * key_body_pos_diff, dim=-1)  # [B, N]
    key_body_pos_err = torch.max(key_body_pos_err, dim=-1).values
    # ----------------------------------
    # Robot body orientation error
    # ----------------------------------
    # [B, N]
    key_body_quat_diff = quat_diff_angle(robot_key_body_quat, ref_robot_key_body_quat)
    # key_body_quat_err = torch.sum(key_body_quat_diff * key_body_quat_diff, dim=-1)  # [B]
    key_body_quat_err = torch.max(key_body_quat_diff * key_body_quat_diff, dim=-1).values
    # ----------------------------------
    # Door joint error
    # ----------------------------------
    door_diff = ref_door_joint_pos - door_joint_pos
    # door_err = torch.sum(door_diff * door_diff, dim=-1)  # [B]
    door_err = torch.max(door_diff * door_diff, dim=-1).values
    # ----------------------------------
    # Robot joint position error
    # ----------------------------------
    base_joint_pos_diff = ref_robot_base_joint_pos - robot_base_joint_pos
    base_joint_pos_err = torch.sum(base_joint_pos_diff * base_joint_pos_diff, dim=-1)  # [B]
    # root_pos_diff = ref_robot_base_joint_pos[:, :2] - robot_base_joint_pos[:, :2]
    # root_pos_err = torch.sum(root_pos_diff * root_pos_diff, dim=-1)  # [B]
    # root_rot_diff = hinge_angle_diff(ref_robot_base_joint_pos[:, 2:], robot_base_joint_pos[:, 2:])
    # root_rot_err = torch.sum(root_rot_diff * root_rot_diff, dim=-1)  # [B]
    arm_joint_pos_diff = ref_robot_arm_joint_pos - robot_arm_joint_pos
    arm_joint_pos_err = torch.sum(arm_joint_pos_diff * arm_joint_pos_diff, dim=-1)  # [B]
    gripper_joint_pos_diff = ref_robot_gripper_joint_pos - robot_gripper_joint_pos
    gripper_joint_pos_err = torch.sum(gripper_joint_pos_diff * gripper_joint_pos_diff, dim=-1)  # [B]
    arx_joint_pos_diff = ref_robot_arx_joint_pos - robot_arx_joint_pos
    arx_joint_pos_err = torch.sum(arx_joint_pos_diff * arx_joint_pos_diff, dim=-1)  # [B]
    base_joint_vel_diff = ref_robot_base_joint_vel - robot_base_joint_vel
    base_joint_vel_err = torch.sum(base_joint_vel_diff * base_joint_vel_diff, dim=-1)  # [B]
    arm_joint_vel_diff = ref_robot_arm_joint_vel - robot_arm_joint_vel
    arm_joint_vel_err = torch.sum(arm_joint_vel_diff * arm_joint_vel_diff, dim=-1)  # [B]
    return (
        key_body_pos_err,
        key_body_quat_err,
        door_err,
        base_joint_pos_err,
        arm_joint_pos_err,
        gripper_joint_pos_err,
        arx_joint_pos_err,
        base_joint_vel_err,
        arm_joint_vel_err,
    )

def compute_joint_limit_penalty(
    joint_pos: torch.Tensor,
    joint_lower_limits: torch.Tensor,
    joint_upper_limits: torch.Tensor,
    soft_ratio: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    zeros = torch.zeros(joint_pos.shape[0], device=joint_pos.device, dtype=joint_pos.dtype)
    if soft_ratio <= 0.0:
        return zeros, zeros

    finite_limit_mask = torch.isfinite(joint_lower_limits) & torch.isfinite(joint_upper_limits)
    valid_limit_mask = finite_limit_mask & (joint_upper_limits > joint_lower_limits)

    joint_range = torch.where(valid_limit_mask, joint_upper_limits - joint_lower_limits, torch.ones_like(joint_lower_limits))
    soft_zone = torch.clamp(joint_range * soft_ratio, min=1e-6)

    dist_to_lower = joint_pos - joint_lower_limits.unsqueeze(0)
    dist_to_upper = joint_upper_limits.unsqueeze(0) - joint_pos
    dist_to_limit = torch.minimum(dist_to_lower, dist_to_upper)

    normalized_penalty = torch.clamp(
        (soft_zone.unsqueeze(0) - dist_to_limit) / soft_zone.unsqueeze(0),
        min=0.0,
        max=1.0,
    )
    valid_limit_mask = valid_limit_mask.unsqueeze(0)
    normalized_penalty = torch.where(valid_limit_mask, normalized_penalty, torch.zeros_like(normalized_penalty))

    num_tracked_joints = valid_limit_mask.to(joint_pos.dtype).sum(dim=-1).clamp(min=1.0)
    joint_limit_penalty = normalized_penalty.square().sum(dim=-1) / num_tracked_joints
    active_joint_fraction = (normalized_penalty > 0.0).to(joint_pos.dtype).sum(dim=-1) / num_tracked_joints
    return joint_limit_penalty, active_joint_fraction
