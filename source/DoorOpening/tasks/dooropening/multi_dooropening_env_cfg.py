# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import inspect
import os

import torch

from DoorOpening.assets.door.multi_door_cfg import ALL_DOOR_CONFIGS
from DoorOpening.assets.glorbot.glorbot_cfg import GLORBOT_CONFIG, GRIPPER_VELOCITY_LIMIT
from DoorOpening.constants.env_constants import ROBOT_INITIAL_POS, ROBOT_INITIAL_ROT
from DoorOpening.constants.door_constants import DOOR_BODY_NAMES, DOOR_JOINT_NAMES
from DoorOpening.constants.robot_constants import (
    CAMERA_JOINT_NAMES,
    DEFAULT_JOINT_POS,
    DRIVEN_FINGER_JOINT_NAME,
    ROBOT_KEY_BODY_NAMES,
    ROBOT_RESET_KEY_BODY_NAMES,
    ROBOT_PALM_LINK_NAME,
    ROBOT_BASE_BODY_LINK_NAME,
)
from DoorOpening.tasks.dooropening.contact_force_utils import (
    BASE_DOOR_CONTACT_BODY_NAMES,
    DOOR_BODY_CONTACT_FILTER_PRIM_PATHS,
    DOOR_FRAME_FILTER_PRIM_PATH,
    FRANKA_BOX_DOOR_CONTACT_PRIM_PATH,
    HANDLE_CONTACT_FILTER_PRIM_PATHS,
    PALM_ONLY_HANDLE_CONTACT_FILTER_PRIM_PATHS,
    PANEL_CONTACT_FILTER_PRIM_PATHS,
    SELF_COLLISION_FRANKA_FILTER_PRIM_PATHS,
    SELF_COLLISION_FRANKA_PRIM_PATH,
    SELF_COLLISION_HAND_FILTER_PRIM_PATHS,
    SELF_COLLISION_HAND_PRIM_PATH,
    X5_BODY_NAMES,
)
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.envs.mdp.events import (
    randomize_actuator_gains,
    randomize_joint_parameters,
    randomize_rigid_body_mass,
    randomize_rigid_body_material,
)
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg, PhysxCfg
from isaaclab.utils import configclass
from isaaclab.sim.spawners.materials.physics_materials_cfg import RigidBodyMaterialCfg

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ManagerTermBase, SceneEntityCfg


def randomize_base_impedance_correlated(
    env,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    translation_damping_range: tuple[float, float] = (200.0, 500.0),
    translation_k_over_d_range: tuple[float, float] = (0.8, 1.2),
    yaw_damping_range: tuple[float, float] = (15.0, 45.0),
    yaw_k_over_d_range: tuple[float, float] = (0.8, 1.2),
    translation_damping_override: float | None = None,
    yaw_damping_override: float | None = None,
    translation_nominal_stiffness: float | None = None,
    translation_nominal_damping: float | None = None,
    yaw_nominal_stiffness: float | None = None,
    yaw_nominal_damping: float | None = None,
    base_impedance_multiplier_range: tuple[float, float] = (0.5, 2.0),
):
    """Sample fixed position-drive gains independently of the policy action scale.

    The K/D range is anchored to the equivalent real-base estimate at action
    scale 1. Changing the action scale changes the requested target displacement,
    not the sampled actuator physics.
    """
    asset = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=asset.device, dtype=torch.long)
    else:
        env_ids = env_ids.to(device=asset.device, dtype=torch.long)
    n = int(env_ids.numel())
    base_joint_names = {"base_x_joint", "base_y_joint", "base_rotation_joint"}
    target_joint_ids = set(int(i) for i in asset_cfg.joint_ids)

    def uniform(bounds: tuple[float, float]) -> torch.Tensor:
        low, high = (float(bounds[0]), float(bounds[1]))
        return low + (high - low) * torch.rand(n, device=asset.device)

    base_multiplier = uniform(base_impedance_multiplier_range)
    if translation_nominal_stiffness is not None and translation_nominal_damping is not None:
        # One shared per-env multiplier keeps base stiffness and damping correlated.
        trans_k = float(translation_nominal_stiffness) * base_multiplier
        trans_d = float(translation_nominal_damping) * base_multiplier
    else:
        trans_d = uniform(translation_damping_range)
        trans_ratio = uniform(translation_k_over_d_range)
        if translation_damping_override is not None:
            trans_d.fill_(float(translation_damping_override))
        trans_k = trans_d * 1.5 * trans_ratio
    if yaw_nominal_stiffness is not None and yaw_nominal_damping is not None:
        yaw_k = float(yaw_nominal_stiffness) * base_multiplier
        yaw_d = float(yaw_nominal_damping) * base_multiplier
    else:
        yaw_d = uniform(yaw_damping_range)
        yaw_ratio = uniform(yaw_k_over_d_range)
        if yaw_damping_override is not None:
            yaw_d.fill_(float(yaw_damping_override))
        yaw_k = yaw_d * 1.5 * yaw_ratio
    if getattr(env.cfg, "base_control_mode", "position") == "velocity":
        # A velocity servo actively resists velocity error, including a zero-speed
        # command. It has no base-coordinate position spring.
        trans_k.zero_()
        yaw_k.zero_()

    for actuator in asset.actuators.values():
        actuator_joint_ids = [int(i) for i in actuator.joint_indices]
        stiffness = actuator.stiffness[env_ids].clone()
        damping = actuator.damping[env_ids].clone()
        changed = False
        for local_idx, global_idx in enumerate(actuator_joint_ids):
            if global_idx not in target_joint_ids:
                continue
            joint_name = asset.joint_names[global_idx]
            if joint_name not in base_joint_names:
                continue
            if joint_name == "base_rotation_joint":
                stiffness[:, local_idx] = yaw_k
                damping[:, local_idx] = yaw_d
            else:
                stiffness[:, local_idx] = trans_k
                damping[:, local_idx] = trans_d
            changed = True
        if not changed:
            continue
        actuator.stiffness[env_ids] = stiffness
        actuator.damping[env_ids] = damping
        asset.write_joint_stiffness_to_sim(stiffness, joint_ids=actuator.joint_indices, env_ids=env_ids)
        asset.write_joint_damping_to_sim(damping, joint_ids=actuator.joint_indices, env_ids=env_ids)

    # Keep sampled values available for evaluation metadata and interactive inspection.
    if not hasattr(env, "base_impedance_randomization_samples"):
        env.base_impedance_randomization_samples = {}
    trans_k_cpu = trans_k.detach().cpu().tolist()
    trans_d_cpu = trans_d.detach().cpu().tolist()
    yaw_k_cpu = yaw_k.detach().cpu().tolist()
    yaw_d_cpu = yaw_d.detach().cpu().tolist()
    for row, env_id in enumerate(env_ids.tolist()):
        env.base_impedance_randomization_samples[int(env_id)] = {
            "translation_stiffness_N_per_m": trans_k_cpu[row],
            "translation_damping_Ns_per_m": trans_d_cpu[row],
            "yaw_stiffness_Nm_per_rad": yaw_k_cpu[row],
            "yaw_damping_Nms_per_rad": yaw_d_cpu[row],
        }
from isaaclab.managers import SceneEntityCfg
import isaaclab.utils.math as math_utils
from isaaclab.envs.common import ViewerCfg
import torch
import numpy as np
from isaaclab.sensors import CameraCfg, ContactSensorCfg
from isaaclab.utils.math import quat_from_euler_xyz

import isaaclab.sim as sim_utils


def _physx_kwargs():
    """PhysxCfg kwargs, adding solve_articulation_contact_last only if this IsaacLab build has it.

    Older IsaacLab (2.2.x, the Isaac Sim 4.5-compatible line) doesn't expose this PhysxCfg field --
    PhysxCfg(solve_articulation_contact_last=...) raises TypeError there. Everything else is
    identical either way, so this keeps the tuned solver settings on newer IsaacLab (2.3.2.post1,
    Isaac Sim 5.x) while degrading gracefully instead of crashing on the older one.
    """
    kwargs = dict(
        min_position_iteration_count=4,
        max_position_iteration_count=64,
        min_velocity_iteration_count=2,
        max_velocity_iteration_count=16,
        enable_ccd=True,
        bounce_threshold_velocity=0.2,
        gpu_max_rigid_patch_count=4 * 5 * 2**15,
        # Keep PhysX's fixed GPU allocations modest enough for 400 parallel envs on
        # 24 GiB cards. The heap grows on demand if a scene needs more.
        gpu_found_lost_aggregate_pairs_capacity=2**23,
        gpu_heap_capacity=2**24,
    )
    if "solve_articulation_contact_last" in inspect.signature(PhysxCfg.__init__).parameters:
        kwargs["solve_articulation_contact_last"] = True
    return kwargs


# Camera mount orientation on x5_camera_link as (roll, pitch, yaw).
#   roll  = -45deg  -> compensates for the 45deg-tilted RealSense bracket on the ARX x5 wrist
#                      (rotation in the yz plane, about the link x-axis).
#   pitch = small   -> tilts the optical axis DOWN so the camera looks down a bit (rotation in the xz
#                      plane, about the link y-axis), keeping the handle inside the vertical FoV during
#                      approach. If a visual check shows it tilting UP instead of down, flip this sign.
CAMERA_MOUNT_ROLL_RAD = -np.pi / 4
# CAMERA_MOUNT_PITCH_RAD = float(np.deg2rad(10.0))  # look-down pitch, disabled for now
CAMERA_MOUNT_PITCH_RAD = float(np.deg2rad(0.0))
euler_angles = torch.tensor([CAMERA_MOUNT_ROLL_RAD, CAMERA_MOUNT_PITCH_RAD, 0.0])  # (roll, pitch, yaw) in radians
POINTCLOUD_CAMERA_QUAT = quat_from_euler_xyz(euler_angles[0], euler_angles[1], euler_angles[2])
POINTCLOUD_CAMERA_QUAT = tuple(POINTCLOUD_CAMERA_QUAT.tolist())


# NOTE on `history_length=0` (used by EVERY contact sensor in this file): it is a throughput knob,
# not a semantics change. SensorBase.update() takes an UNCONDITIONAL `_update_outdated_buffers()`
# branch whenever `history_length > 0`, which defeats IsaacLab's lazy sensor evaluation -- and that
# refresh opens with `_is_outdated.nonzero()`, a data-dependent shape, i.e. a blocking CUDA sync.
# DirectRLEnv.step() calls scene.update() INSIDE the decimation loop, so at history_length=1 every
# sensor did a full PhysX contact-matrix readback + a sync on all `decimation` substeps while only
# the last one is ever read. At 0, `force_matrix_w` / `net_forces_w` are still populated exactly the
# same way (ContactSensor just aliases the `*_history` buffers as an unsqueezed view) and the fetch
# happens lazily, once, when the reward code first touches `.data`. Raise this back above 0 only if
# something starts reading `net_forces_w_history` / `force_matrix_w_history` -- nothing does today.
def _robot_body_contact_sensor(body_name: str, filter_prim_paths) -> ContactSensorCfg:
    """A single-body filtered contact sensor on a robot body.

    IsaacLab reports filtered contacts (``force_matrix_w``) correctly only when the sensor
    ``prim_path`` matches a SINGLE body per env (see ContactSensorCfg docs). So contact
    groups that used to be one multi-body sensor (base<->door, self-collision) are declared
    one sensor per body here and aggregated in the env. Field names must stay
    ``contact_forces_<group>_<body>`` -- the env builds the sensor keys from the same body-name
    lists, so a missing field fails loudly at scene setup.
    """
    return ContactSensorCfg(
        prim_path=f"/World/envs/env_.*/Robot/{body_name}",
        update_period=0.0,
        history_length=0,
        debug_vis=False,
        filter_prim_paths_expr=list(filter_prim_paths),
    )


def randomize_joint_effort_limits(
    env,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    effort_limit_distribution_params: tuple[float, float],
    operation: str = "abs",
    distribution: str = "uniform",
    shared_across_joints: bool = False,
):
    """Randomize joint effort limits directly in PhysX for the selected articulation joints."""

    if operation != "abs":
        raise ValueError(f"randomize_joint_effort_limits only supports operation='abs', got {operation!r}.")
    if distribution != "uniform":
        raise ValueError(
            f"randomize_joint_effort_limits only supports distribution='uniform', got {distribution!r}."
        )

    asset = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=asset.device)
    if len(env_ids) == 0:
        return

    joint_ids = asset_cfg.joint_ids
    if joint_ids is None:
        joint_ids = slice(None)
    if isinstance(joint_ids, slice):
        current_limits = asset.data.joint_effort_limits[env_ids, joint_ids]
        num_joints = current_limits.shape[1]
    else:
        joint_ids = torch.as_tensor(joint_ids, device=asset.device, dtype=torch.long)
        num_joints = int(joint_ids.numel())

    low, high = float(effort_limit_distribution_params[0]), float(effort_limit_distribution_params[1])
    if high < low:
        raise ValueError(
            "randomize_joint_effort_limits requires effort_limit_distribution_params[0] <= "
            f"effort_limit_distribution_params[1], got {(low, high)}."
        )
    sample_shape = (len(env_ids), 1 if shared_across_joints else num_joints)
    sampled_limits = low + (high - low) * torch.rand(sample_shape, device=asset.device)
    if shared_across_joints:
        sampled_limits = sampled_limits.expand(-1, num_joints)
    asset.write_joint_effort_limit_to_sim(sampled_limits, joint_ids=joint_ids, env_ids=env_ids)


class randomize_body_material_subset(ManagerTermBase):
    """Randomize the physics material of a SUBSET of an articulation's bodies.

    The stock ``randomize_rigid_body_material`` cannot randomize a single body of these generated
    door assets: its per-body shape-count parse fails ("Expected total shapes: 8, but got: 7") on the
    convex-decomposition door colliders, because summing the per-link shape counts does not equal
    ``root_physx_view.max_shapes``. This term sidesteps that assertion by writing the flat material
    buffer directly over just the target body's shape slice. It reuses the SHARED ``root_physx_view``
    (no per-env view creation), so it does not reintroduce the host-RAM OOM the old custom per-body
    panel term caused at num_envs=4096.

    It must run AFTER a door-wide material term so the non-target shapes keep the door-wide sample and
    only the target body (the handle) is overwritten with the slipperier range.
    """

    def __init__(self, cfg: EventTerm, env):
        super().__init__(cfg, env)
        self.asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
        self.asset = env.scene[self.asset_cfg.name]

        view = self.asset.root_physx_view
        link_paths = view.link_paths[0]
        self._total_shapes = view.max_shapes
        # Per-link shape counts (same source IsaacLab uses) but WITHOUT the strict sum==total assert
        # that crashes on this asset. For a trailing body we extend its slice to the buffer end so a
        # shape the per-link parse misses is still covered by the handle material.
        counts = [
            self.asset._physics_sim_view.create_rigid_body_view(link_path).max_shapes
            for link_path in link_paths
        ]
        body_ids = self.asset_cfg.body_ids
        if isinstance(body_ids, slice):
            body_ids = list(range(len(link_paths)))
        elif not isinstance(body_ids, (list, tuple)):
            body_ids = [int(b) for b in torch.as_tensor(body_ids).flatten().tolist()]

        self._shape_slices: list[tuple[int, int]] = []
        for body_id in body_ids:
            start = sum(counts[:body_id])
            end = self._total_shapes if body_id == len(link_paths) - 1 else start + counts[body_id]
            start = max(0, min(start, self._total_shapes))
            end = max(start, min(end, self._total_shapes))
            self._shape_slices.append((start, end))

        static_friction_range = cfg.params.get("static_friction_range", (1.0, 1.0))
        dynamic_friction_range = cfg.params.get("dynamic_friction_range", (1.0, 1.0))
        restitution_range = cfg.params.get("restitution_range", (0.0, 0.0))
        num_buckets = int(cfg.params.get("num_buckets", 1))
        ranges = torch.tensor([static_friction_range, dynamic_friction_range, restitution_range], device="cpu")
        self.material_buckets = math_utils.sample_uniform(ranges[:, 0], ranges[:, 1], (num_buckets, 3), device="cpu")

    def __call__(
        self,
        env,
        env_ids: torch.Tensor | None,
        static_friction_range: tuple[float, float],
        dynamic_friction_range: tuple[float, float],
        restitution_range: tuple[float, float],
        num_buckets: int,
        asset_cfg: SceneEntityCfg,
    ):
        if env_ids is None:
            env_ids = torch.arange(env.scene.num_envs, device="cpu")
        else:
            env_ids = env_ids.cpu()

        # Read the CURRENT buffer (already carries the door-wide sample) and overwrite only the
        # target body's shape slice, then write the whole buffer back.
        materials = self.asset.root_physx_view.get_material_properties()
        for start, end in self._shape_slices:
            width = end - start
            if width <= 0:
                continue
            bucket_ids = torch.randint(0, num_buckets, (len(env_ids), width), device="cpu")
            materials[env_ids, start:end] = self.material_buckets[bucket_ids]
        self.asset.root_physx_view.set_material_properties(materials, env_ids)


@configclass
class EventCfg:
    """Configuration for reset-time physics randomization."""

    robot_physics_material = EventTerm(
        func=randomize_rigid_body_material,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "static_friction_range": (0.8, 1.25),
            "dynamic_friction_range": (0.9, 1.1),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 250,
        },
    )

    # Keep the fingers and palm in the same friction range as the rest of the robot.
    # This term runs after robot_physics_material and resamples only these three bodies.
    robot_gripper_physics_material = EventTerm(
        func=randomize_body_material_subset,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="panda_(leftfinger|rightfinger|hand)"),
            "static_friction_range": (0.8, 1.25),
            "dynamic_friction_range": (0.9, 1.1),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 250,
        },
    )

    # Door-wide friction/restitution for the frame + panel (link_1). The panel is subsequently
    # overridden by door_panel_physics_material so it can use its higher 1.4..5.0 range; the handle
    # is likewise overridden below with its slippery material. This stock event still defines the
    # frame's material without introducing the old per-body host-RAM OOM at num_envs=4096.
    door_physics_material = EventTerm(
        func=randomize_rigid_body_material,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("door"),
            "static_friction_range": (0.7, 4.5),
            "dynamic_friction_range": (0.7, 4.5),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 250,
        },
    )

    # Handle-only (link_2) surface friction. Keep the handle surface slippery; the separate joint
    # friction term below is the intended resistance knob for the lever itself.
    door_handle_physics_material = EventTerm(
        func=randomize_body_material_subset,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("door", body_names="link_2"),
            "static_friction_range": (0.0, 0.05),
            "dynamic_friction_range": (0.0, 0.05),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 250,
        },
    )

    door_board_mass = EventTerm(
        func=randomize_rigid_body_mass,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("door", body_names="link_1"),
            # Control the door board mass directly in kilograms.
            "mass_distribution_params": (80.0, 80.0),
            "operation": "abs",
            "distribution": "uniform",
            "recompute_inertia": True,
        },
    )

    # Franka-only multiplicative ADR around the nominal 400/80 gains.
    robot_joint_stiffness_and_damping = EventTerm(
        func=randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=["panda_joint1", "panda_joint2", "panda_joint3", "panda_joint4", "panda_joint5", "panda_joint6", "panda_joint7"]),
            "stiffness_distribution_params": (1.0, 1.0),
            "damping_distribution_params": (1.0, 1.0),
            "operation": "scale",
        },
    )

    # Randomize total simulated Franka effort caps per joint and episode around the URDF
    # limits (87 Nm on joints 1-4, 12 Nm on joints 5-7). The lower side covers
    # gravity consuming actuator headroom; the upper side covers uncertainty in the
    # effective command-side limit when gravity compensation is applied separately.
    franka_effort_limit_1_4 = EventTerm(
        func=randomize_joint_effort_limits,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=["panda_joint1", "panda_joint2", "panda_joint3", "panda_joint4"]
            ),
            "effort_limit_distribution_params": (60.9, 113.1),
            "shared_across_joints": False,
        },
    )
    franka_effort_limit_5_7 = EventTerm(
        func=randomize_joint_effort_limits,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=["panda_joint5", "panda_joint6", "panda_joint7"]
            ),
            "effort_limit_distribution_params": (8.4, 15.6),
            "shared_across_joints": False,
        },
    )

    # Match the Vision9 position-drive gains by default. The target displacement
    # still scales with the policy action; effort limits are randomized separately.
    base_impedance_correlated = EventTerm(
        func=randomize_base_impedance_correlated,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=["base_x_joint", "base_y_joint", "base_rotation_joint"]
            ),
            "translation_damping_range": (200.0, 500.0),
            "translation_k_over_d_range": (0.8, 1.2),
            "yaw_damping_range": (15.0, 45.0),
            "yaw_k_over_d_range": (0.8, 1.2),
            "translation_nominal_stiffness": 60000.0,
            "translation_nominal_damping": 9000.0,
            "yaw_nominal_stiffness": 8250.0,
            "yaw_nominal_damping": 900.0,
            "base_impedance_multiplier_range": (1.0, 1.0),
        },
    )

    base_translation_effort_limit = EventTerm(
        func=randomize_joint_effort_limits,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=["base_x_joint", "base_y_joint"]),
            # Match Vision9's reset-time randomized base translation effort limit.
            "effort_limit_distribution_params": (110.0, 160.0),
            "shared_across_joints": True,
        },
    )
    base_yaw_effort_limit = EventTerm(
        func=randomize_joint_effort_limits,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=["base_rotation_joint"]),
            # Match Vision9's reset-time randomized base yaw effort limit.
            "effort_limit_distribution_params": (35.0, 55.0),
        },
    )

    # NOTE: there is deliberately NO gripper-armature randomization term. The Franka hand is a
    # single-actuator screw drive whose reflected inertia is a fixed property of the mechanism, and
    # the LEAP-era term that used to live here randomized it in ROTATIONAL units (kg-m^2) on what is
    # now a PRISMATIC DOF (where armature is added MASS in kg). The nominal 0.05 kg is set once, in
    # glorbot_cfg's GRIPPER_ARMATURE.

    # ADR-ramped panel-swing spring. Design intent: the panel is deliberately allowed to be very stiff,
    # and the door's perceived HEAVINESS is governed by the effort-limit cap
    # (door_panel_effort_limit_range_nm), not by stiffness. Restoring torque k*theta saturates at that
    # cap, so a stiff panel means a sharp breakaway that then holds a constant resistance in Nm, while
    # the low-stiffness end still gives a soft, freer-swinging door.
    #
    # Both gains are sampled LOG-uniformly in absolute physical units: the stiffness range spans 120x
    # (5..600 Nm/rad at full ADR), and uniform sampling would put almost every door at the stiff end
    # and almost never visit the soft regime.
    door_board_joint_stiffness_and_damping = EventTerm(
        func=randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("door", joint_names="joint_1"),
            # Start band 8..140 Nm/rad; ADR endpoint widens to 8..800. The FLOOR is the same at both
            # ends, so genuinely free-swinging doors are in the mix from step 0 and ADR only widens
            # the stiff side. Raised across the board (5..100 -> 8..140) because the policy was
            # failing on the stiff doors: log-uniform, so lifting the floor moves the geometric mean
            # more than lifting the ceiling does.
            "stiffness_distribution_params": (8.0, 140.0),  # was (5.0, 100.0), temp update
            # Raised with the stiffness (3..30 -> 4..45). zeta = c/(2*sqrt(k*I)) with I ~= 24 kg*m^2,
            # so at the new k floor of 8 a damping of 4 is zeta ~= 0.14 -- the soft end stays light
            # and free-swinging, which is the whole point of the floor. The ceiling adds real drag on
            # the stiff doors instead of letting them swing freely once broken away.
            "damping_distribution_params": (4.0, 45.0),  # was (3.0, 30.0), temp update
            # Absolute physical gains, not multipliers of the board actuator defaults.
            "operation": "abs",
            # "uniform" (was "log_uniform"): log-uniform spreads density evenly across decades, which
            # keeps most draws well below the ceiling on a wide range like 8..800 (half the draws land
            # below sqrt(8*800)=~80). Plain uniform puts most of the numeric span -- and therefore most
            # draws -- in the upper part of the range, so stiff/heavy doors get sampled far more often.
            "distribution": "uniform",  # was "log_uniform", temp update
        },
    )

    # Dry/Coulomb friction on the panel swing (joint_1) -- the "breakaway" resistance the door otherwise
    # lacks (default joint friction is 0), added after real doors were seen to be hard to crack open then
    # free once moving. This is a load-dependent COEFFICIENT, not a torque in Nm, so its effective drag
    # scales with the hinge's constraint load (an ~80 kg panel makes even small coefficients bite). Base
    # starts at 0 (no friction early); the ADR endpoint widens to (0..0.7). 0.5 reproduced the real
    # behavior, so 0.7 over-covers it -- if late-curriculum doors weld shut, lower the adr_cfg_dict
    # endpoint toward 0.5.
    door_board_joint_friction = EventTerm(
        func=randomize_joint_parameters,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("door", joint_names="joint_1"),
            # Coulomb breakaway friction: starts at 0, ADR endpoint widens to (0..0.7). Coefficient, not Nm.
            "friction_distribution_params": (0.0, 0.0),
            "operation": "abs",
        },
    )

    door_hinge_joint_stiffness_and_damping = EventTerm(
        func=randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("door", joint_names="joint_2"),
            # Tuned for a lever that SPRINGS BACK FAST on release. The two gains pull opposite ways
            # here, so they move opposite ways:
            #  - stiffness UP (35 -> 45). The effort limit caps return torque at 1..5 Nm, so k only
            #    matters where k*theta is still below the cap -- i.e. the last stretch back to zero.
            #    45 keeps the spring saturated down to theta = 0.11 rad instead of 0.14, so the lever
            #    drives itself fully home instead of creeping the final few degrees.
            #  - damping DOWN (0.6 -> 0.35). Return speed is roughly torque/damping, so damping is
            #    what throttles the snap-back: at the 2.5 Nm mid-band this takes terminal lever speed
            #    from ~4 rad/s to ~7 rad/s, halving the time to travel the 0.95 rad back to closed.
            #    Not lower than this -- the floor is what keeps the lever from slamming its hard stop
            #    at zero and chattering.
            "stiffness_distribution_params": (45.0, 45.0),  # was (35.0, 35.0), temp update
            "damping_distribution_params": (0.35, 0.35),  # was (0.6, 0.6), temp update
            "operation": "abs",
        },
    )

    # Dry friction of the handle/lever joint itself (joint_2). This is a joint-space coefficient,
    # not the contact-material friction of the handle surface above.
    # door_hinge_joint_friction = EventTerm(
    #     func=randomize_joint_parameters,
    #     mode="reset",
    #     params={
    #         "asset_cfg": SceneEntityCfg("door", joint_names="joint_2"),
    #         "friction_distribution_params": (0.3, 0.3),
    #         "operation": "abs",
    #     },
    # )

    door_hinge_joint_effort_limit = EventTerm(
        func=randomize_joint_effort_limits,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("door", joint_names="joint_2"),
            "effort_limit_distribution_params": (1.0, 1.0),
            "operation": "abs",
            "distribution": "uniform",
        },
    )

@configclass
class DooropeningEnvCfg(DirectRLEnvCfg):
    sim_dt = 1/120
    decimation = 8
    episode_length_s = 36.
    num_sim_steps_to_render=4
    # - spaces definition
    state_space = 0
    num_states = 0
    # Actor gets noisy deployment-style observations while the critic keeps the clean privileged state.
    asymmetric_obs = True

    viewer: ViewerCfg = ViewerCfg(eye=(1.5, -2.0, 1.0), lookat=(0.4, 0.0, 0.7), origin_type="env")
    # Hold the gripper at GRIPPER_OPEN_WIDTH and ignore the policy's finger action. The DOF stays in
    # the action space, so checkpoints keep loading -- its command is just overwritten.
    fixed_open_gripper = True
    # Lever (joint_2) return-spring torque cap: the torque the robot has to overcome to press the
    # handle. Ceiling cut 5 -> 3 Nm. It converts straight into press force at the grip, torque /
    # moment arm, and the arm is only 0.06..0.14 m long: 5 Nm needed 50 N on a mean lever and 100 N
    # on the shortest, against a Franka that sustains ~30 N at the end effector. For reference a real
    # lever spring is 1..2 Nm, and the ADA 22 N hardware limit at a 0.10 m grip IS 2.2 Nm -- so 5 Nm
    # was 2-3x a code-compliant door and unpressable on the short levers.
    door_handle_effort_limit_range_nm = (1.0, 3.0)
    door_handle_effort_limit_sim = door_handle_effort_limit_range_nm[0]

    # Panel-swing (joint_1) effort-limit CAP applied while unlatched (the latch-state transition switches
    # it to 1e6 while latched so the latch still holds). It caps the high-stiffness restoring torque so the
    # door plateaus at a constant "heaviness" in Nm instead of growing unbounded with opening angle. The
    # cap is sampled per-env at reset (uniformly, see _sample_door_panel_effort_limits) and ADR-ramped
    # from a narrow start band out to the full outer range, so heavy/light doors spread out only as the
    # curriculum advances.
    #
    # This is the PRIMARY door-difficulty knob: panel stiffness is sampled wide (see
    # door_board_joint_stiffness_and_damping) precisely so that the restoring torque saturates here,
    # making the door feel like a constant-torque load of this many Nm.
    #
    door_panel_effort_limit_start_range_nm = (10.0, 15.0)  # was (5.0, 15.0), temp update
    # Floor 8 -> 3 Nm: below the start band's 10 Nm floor again, so ADR re-introduces lighter doors
    # as it widens (not just adds heavier ones -- see the start-band note above). Ceiling trimmed
    # back down 75 -> 70 Nm.
    door_panel_effort_limit_range_nm = (3.0, 40.0)

    # Each door URDF supplies its own positive joint_2 hard stop. DooropeningEnv mirrors that stop
    # to negative travel; randomize the gap below the symmetric stop for an absolute-angle
    # unlatching threshold (about 0.6..6.9 degrees in either direction).
    door_handle_limit_margin_range_rad: tuple[float, float] | None = (0.01, 0.04)
    # Optional eval-only door solver override, also applied before articulation conversion.
    door_eval_solver_position_iterations: int | None = None

    # simulation
    sim: SimulationCfg = SimulationCfg(
        dt=sim_dt,
        render_interval=num_sim_steps_to_render,
        physics_material=RigidBodyMaterialCfg(
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        physx=PhysxCfg(**_physx_kwargs()),
    )

    # Useful constants

    base_link_name = "base_link"

    base_joints = [
        'base_rotation_joint',
        'base_x_joint',
        'base_y_joint',
    ]

    arm_joints = [
        'panda_joint1',
        'panda_joint2',
        'panda_joint3',
        'panda_joint4',
        'panda_joint5',
        'panda_joint6',
        'panda_joint7',
    ]

    # The gripper is ONE commanded DOF, so the action space carries a single finger entry. The
    # follower (panda_finger_joint2) tracks it through the mimic coupling and must never get a
    # target of its own. NOTE this makes the action space 1-wide here where the LEAP hand was 12,
    # so policies/checkpoints trained on that hand are not loadable against this robot.
    finger_joints = [
        DRIVEN_FINGER_JOINT_NAME,
    ]


    arx_joints = CAMERA_JOINT_NAMES[:4]

    contact_forces_door2 = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Door/link_2",
        update_period=0.0,
        history_length=0,
        debug_vis=False,
        filter_prim_paths_expr=list(HANDLE_CONTACT_FILTER_PRIM_PATHS),
    )
    # PUSH-door hand-only handle contact sensor: only panda_hand vs the handle (link_2).
    # Drives the push palm-handle reward (fingers excluded).
    contact_forces_door2_palm = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Door/link_2",
        update_period=0.0,
        history_length=0,
        debug_vis=False,
        filter_prim_paths_expr=list(PALM_ONLY_HANDLE_CONTACT_FILTER_PRIM_PATHS),
    )
    # Finger<->panel contact sensor: the gripper fingers against the door panel (Door/link_1).
    # DIAGNOSTIC ONLY -- it feeds stats/finger_panel_contact_force_norm_* and the per-env
    # `finger_panel_contact_force_norm` the play/eval scripts print. It drives no reward term
    # (the old finger<->door contact penalty was removed along with the LEAP hand).
    contact_forces_door_panel = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Door/link_1",
        update_period=0.0,
        history_length=0,
        debug_vis=False,
        filter_prim_paths_expr=list(PANEL_CONTACT_FILTER_PRIM_PATHS),
    )
    # Base side panels + chassis against the fixed door frame only. Contact with the moving
    # panel/handle is not part of this frame-clearance penalty. Split one sensor per robot body
    # because filtered contacts require a single-body prim_path; the env aggregates these sensors.
    # Base side panels/chassis contact against every door body: frame, panel, and handle.
    BASE_DOOR_CONTACT_FILTER_PRIM_PATHS = DOOR_BODY_CONTACT_FILTER_PRIM_PATHS
    contact_forces_base_door_left_panel = _robot_body_contact_sensor("left_panel", BASE_DOOR_CONTACT_FILTER_PRIM_PATHS)
    contact_forces_base_door_right_panel = _robot_body_contact_sensor("right_panel", BASE_DOOR_CONTACT_FILTER_PRIM_PATHS)
    contact_forces_base_door_tidybot2_base_link = _robot_body_contact_sensor("tidybot2_base_link", BASE_DOOR_CONTACT_FILTER_PRIM_PATHS)
    # Franka control box <-> door: diagnostic sensing only.
    contact_forces_door_franka_box = ContactSensorCfg(
        prim_path=FRANKA_BOX_DOOR_CONTACT_PRIM_PATH,
        update_period=0.0,
        history_length=0,
        debug_vis=False,
        filter_prim_paths_expr=list(DOOR_BODY_CONTACT_FILTER_PRIM_PATHS),
    )
    contact_forces_door_x5_base = ContactSensorCfg(
        prim_path=f"/World/envs/env_.*/Robot/{X5_BODY_NAMES[0]}",
        update_period=0.0,
        history_length=0,
        debug_vis=False,
        filter_prim_paths_expr=list(DOOR_BODY_CONTACT_FILTER_PRIM_PATHS),
    )
    contact_forces_door_x5_link1 = ContactSensorCfg(
        prim_path=f"/World/envs/env_.*/Robot/{X5_BODY_NAMES[1]}",
        update_period=0.0,
        history_length=0,
        debug_vis=False,
        filter_prim_paths_expr=list(DOOR_BODY_CONTACT_FILTER_PRIM_PATHS),
    )
    contact_forces_door_x5_link2 = ContactSensorCfg(
        prim_path=f"/World/envs/env_.*/Robot/{X5_BODY_NAMES[2]}",
        update_period=0.0,
        history_length=0,
        debug_vis=False,
        filter_prim_paths_expr=list(DOOR_BODY_CONTACT_FILTER_PRIM_PATHS),
    )
    contact_forces_door_x5_link3 = ContactSensorCfg(
        prim_path=f"/World/envs/env_.*/Robot/{X5_BODY_NAMES[3]}",
        update_period=0.0,
        history_length=0,
        debug_vis=False,
        filter_prim_paths_expr=list(DOOR_BODY_CONTACT_FILTER_PRIM_PATHS),
    )
    contact_forces_door_x5_link4 = ContactSensorCfg(
        prim_path=f"/World/envs/env_.*/Robot/{X5_BODY_NAMES[4]}",
        update_period=0.0,
        history_length=0,
        debug_vis=False,
        filter_prim_paths_expr=list(DOOR_BODY_CONTACT_FILTER_PRIM_PATHS),
    )
    contact_forces_door_x5_link5 = ContactSensorCfg(
        prim_path=f"/World/envs/env_.*/Robot/{X5_BODY_NAMES[5]}",
        update_period=0.0,
        history_length=0,
        debug_vis=False,
        filter_prim_paths_expr=list(DOOR_BODY_CONTACT_FILTER_PRIM_PATHS),
    )
    contact_forces_door_x5_camera = ContactSensorCfg(
        prim_path=f"/World/envs/env_.*/Robot/{X5_BODY_NAMES[6]}",
        update_period=0.0,
        history_length=0,
        debug_vis=False,
        filter_prim_paths_expr=list(DOOR_BODY_CONTACT_FILTER_PRIM_PATHS),
    )
    # Self-collision penalty (r_contact): THREE multi-body group sensors (franka arm / x5 arm /
    # base) instead of one filtered sensor per body. 15 single-body filtered sensors created 15
    # PhysX contact views (+ Warp kernels + buffers x num_envs) and OOM'd host RAM at 4096 envs.
    # Each group's force_matrix_w is [N, group_bodies, num_filters, 3]; the env reduces it to a
    # per-body force and counts bodies over threshold. Each group filters against the OTHER groups
    # + the fixed door frame (see contact_force_utils).
    # Only the moving franka arm needs self-collision sensing: the x5 arm and mobile base are fixed
    # relative to each other (can't self-collide), and their door-frame contacts are already caught
    # by the x5_door / base_door sensors. So a single franka sensor (filtered vs x5 + base + frame).
    contact_forces_self_collision_franka = ContactSensorCfg(
        prim_path=SELF_COLLISION_FRANKA_PRIM_PATH,
        update_period=0.0,
        history_length=0,
        debug_vis=False,
        filter_prim_paths_expr=list(SELF_COLLISION_FRANKA_FILTER_PRIM_PATHS),
    )
    # Finger<->flange self-collision: the two gripper fingers filtered ONLY against the
    # franka panda_link7 flange. Counted with the same self_collision_penalty_w. Intra-hand
    # contacts are not in the filter set, so finger<->finger contact is NOT penalized.
    contact_forces_self_collision_hand = ContactSensorCfg(
        prim_path=SELF_COLLISION_HAND_PRIM_PATH,
        update_period=0.0,
        history_length=0,
        debug_vis=False,
        filter_prim_paths_expr=list(SELF_COLLISION_HAND_FILTER_PRIM_PATHS),
    )
    handle_contact_force_threshold = 1.0
    # Base side panel/chassis contact with the fixed door frame is penalized above this force.
    base_door_contact_force_threshold = 2.5
    x5_body_contact_force_threshold = 1.5
    # (Removed franka_box_contact_force_threshold: the franka control box no longer terminates the
    # episode. It is handled by the graded franka_box_contact_penalty_* params above instead.)
    # Self-collision penalty (r_contact): per step we count the self-collision links whose
    # net self-contact force exceeds this threshold, then scale by self_collision_penalty_w.
    self_collision_force_threshold = 1.0

    # Pointcloud render mode:
    # - "none": no on-robot pointcloud camera sensor (default).
    # - "depth": enable the x5 depth camera sensor and use its depth map.
    # - "lidar": no pointcloud camera sensor; render from the lidar body pose.
    pointcloud_render_mode = "none"
    pointcloud_lidar_body_name = "lidar"
    enable_pointcloud_camera = False
    pointcloud_camera_height = 480
    pointcloud_camera_width = 640
    pointcloud_camera_update_period = 0.1  # Depth camera refreshes at 10 Hz; replay frames still follow env dt.
    pointcloud_camera_data_types = ["distance_to_image_plane"]
    pointcloud_camera_cfg = CameraCfg(
        prim_path="/World/envs/env_.*/Robot/x5_camera_link/cam",
        update_period=pointcloud_camera_update_period,
        update_latest_camera_pose=True,
        height=pointcloud_camera_height,
        width=pointcloud_camera_width,
        data_types=pointcloud_camera_data_types,
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=8.0,
            clipping_range=(0.1, 20.0),
        ),
        offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=POINTCLOUD_CAMERA_QUAT, convention="world"),
    )

    door_body_names = DOOR_BODY_NAMES

    door_base_frame_name = "base"

    door_joint_names = DOOR_JOINT_NAMES

    robot_key_bodies = ROBOT_KEY_BODY_NAMES
    robot_reset_key_bodies = ROBOT_RESET_KEY_BODY_NAMES

    robot_palm_link_name = ROBOT_PALM_LINK_NAME
    robot_base_body_link_name = ROBOT_BASE_BODY_LINK_NAME

    # robot(s)
    robot_cfg: ArticulationCfg = GLORBOT_CONFIG.replace(
        prim_path="/World/envs/env_.*/Robot",
        init_state=ArticulationCfg.InitialStateCfg(
            # Keep both the Panda arm and the x5 camera arm in an explicit pose at spawn.
            joint_pos=DEFAULT_JOINT_POS,
            pos=ROBOT_INITIAL_POS,
            rot=ROBOT_INITIAL_ROT
        ),
    )

    twist_indices = [1, 5, 20]

    # door(s)
    door_cfg: ArticulationCfg = ALL_DOOR_CONFIGS.replace(prim_path="/World/envs/env_.*/Door")

    actuated_joints_num = len(arm_joints) + len(base_joints) + len(finger_joints) + len(arx_joints)
    # action_space = actuated_joints_num * 1
    action_space = len(arm_joints) + len(base_joints) + len(finger_joints)
    # Per twist index we concatenate:
    # - future robot key-body positions: `len(robot_key_bodies) * 3`
    # - future robot key-body 6D rotations: `len(robot_key_bodies) * 6`
    # - future door body position in the robot base frame: `3`
    # - future door joint positions: `len(door_joint_names)`
    # - future Panda arm joint deltas: `len(arm_joints)`
    # - future ARX joint deltas: `len(arx_joints)`
    # - future base joint deltas: `len(base_joints)`
    twist_observation_space = len(twist_indices) * (
        len(robot_key_bodies) * 3 +
        len(robot_key_bodies) * 6 +
        3 +
        len(door_joint_names) +
        len(arm_joints) +
        len(arx_joints) +
        len(base_joints)
    )

    # Observation layout:
    # - proprioception: current actuated joint positions + joint velocities + PD targets
    #   => `actuated_joints_num * 3`
    #   Adding the 4 ARX joints increases this block by `4 * 3 = 12` dims.
    # - current base and arm joint diffs to the reference motion (ENABLED in _build_observations)
    #   => `len(base_joints) + len(arm_joints)`, counted at the bottom of observation_space.
    #      NOT joint_reference_error_observation_space: that constant still includes the gripper
    #      DOF, which the observation no longer carries.
    # - key-body position tracking error in the base frame
    #   => `len(robot_key_bodies) * 3`
    # - non-base key-body poses in the base frame:
    #   local position (3) + 6D rotation (6) for each key body except the base body itself
    #   => `(len(robot_key_bodies) - 1) * (3 + 6)`
    # - base linear/angular velocity in the base frame
    #   => `6`
    # - door body positions in the base frame
    #   => `len(door_body_names) * 3`
    # - current and reference door joint positions
    #   => `len(door_joint_names) * 2`
    # - reference ARX/x5 joint positions
    #   => `len(arx_joints)`
    # - future reference motion summary at twist indices
    #   => currently disabled in _build_observations(), so not counted in observation_space
    proprioception_observation_space = actuated_joints_num * 3
    joint_reference_error_observation_space = len(base_joints) + len(arm_joints) + len(finger_joints)
    key_body_error_observation_space = len(robot_key_bodies) * 3
    robot_pose_observation_space = (len(robot_key_bodies) - 1) * (3 + 6)
    base_velocity_observation_space = 6
    door_body_observation_space = len(door_body_names) * 3
    door_joint_observation_space = len(door_joint_names) * 2
    arx_joint_reference_observation_space = len(arx_joints)

    observation_space = (
        proprioception_observation_space
        + key_body_error_observation_space
        + robot_pose_observation_space
        + base_velocity_observation_space
        + door_body_observation_space
        + door_joint_observation_space
        + arx_joint_reference_observation_space
        # base + arm reference joint-angle error (policy_joint_ref_err / clean_joint_ref_err).
        + len(base_joints)
        + len(arm_joints)
    )
    pull_snapshot_capacity: int = 8  # Per simulator environment and destination stage.
    pull_snapshot_reset_probability: float = float(os.environ.get("DOOROPENING_PULL_SNAPSHOT_RESET_PROB", "0.5"))
    pull_initial_pose_seed: int = 42
    eureka_pull = os.environ.get("DOOROPENING_PULL_TASK_REWARD") == "1"
    pull_stages = ("approach", "pregrasp", "grasp", "unlatch", "swing", "block", "release", "enter", "traverse")
    # Policy steps at 15 Hz, in pull_stages order. Based on the Vision9
    # 1,440-frame DoorMimic reference with about 13% overall slack.
    pull_stage_limits = (20, 14, 14, 36, 82, 55, 73, 237, 79)
    if eureka_pull:
        episode_length_s = sum(pull_stage_limits) * decimation * sim_dt
    pull_open_angle = 1.05  # radians of panel travel towards the robot
    pull_edge_clearance = 0.15  # chassis center clearance from either jamb, in meters
    pull_exit_distance = 0.40  # meters beyond the closed panel
    pull_progress_reward = 20.0
    pull_press_hold_steps = 8
    pull_press_hold_bonus = 4.0
    pull_grasp_patch_weight: float = 4.0
    pull_unlatch_endpoint_weight: float = 1.0
    pull_stage_bonus = 12.0
    pull_success_bonus = 80.0
    pull_failure_cost = 12.0
    pull_penalty_scale = 0.05
    if eureka_pull:
        # Five spatial vectors, door angles/rates, latch threshold/lock, contacts, current stage.
        observation_space = proprioception_observation_space + 15 + 2 * len(door_joint_names) + 2 + 3 + len(pull_stages)
    state_space = observation_space
    num_observations = observation_space
    num_states = state_space
    
    # scene
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=4096, env_spacing=4.0, replicate_physics=False)  # Glorbot2 laptop long-schedule run

    # Franka target: measured q + dt * scale * full joint range * normalized action.
    # Bias magnitude is set in target radians from the requested nominal torque and Kp.
    base_action_scale = 1.0
    base_control_mode = "position"
    base_velocity_limit_xy = 0.2
    base_velocity_limit_yaw = 0.7
    base_acceleration_limit_xy = 0.2
    base_acceleration_limit_yaw = 0.79
    arm_action_scale = 0.6
    # Optional fraction of each Franka soft joint range excluded at either end for PD targets.
    # Zero disables the clamp by default; distillation/eval CLIs can opt in explicitly.
    distillation_arm_pd_target_limit_margin_ratio = 0.0
    franka_arm_nominal_stiffness = (400.0, 400.0, 400.0, 400.0, 80.0, 80.0, 25.0)
    # Per-joint episode-fixed PD-target bias magnitudes in torque-equivalent Nm:
    # panda_joint1..7; joints 2 and 6 are drift-prone, so retain a larger offset.
    franka_arm_target_bias_max_torque_nm = (0.9, 1.25, 0.9, 0.9, 0.9, 1.25, 0.9)
    # Small zero-mean per-control-step target perturbation, in nominal torque-equivalent units.
    franka_arm_target_step_noise_max_torque_nm = 0.15
    gripper_action_speed_headroom = 2.0
    finger_action_scale = gripper_action_speed_headroom * GRIPPER_VELOCITY_LIMIT
    arx_action_scale = 0.6

    # Deep Mimic Reward Parameters
    robot_body_quat_w = 2.0
    robot_key_body_pos_w = 2.0
    robot_base_joint_pos_w = 3.0
    robot_arm_joint_pos_w = 3.0
    # Gripper-opening tracking (the single driven finger DOF). There is deliberately no matching
    # VELOCITY term: the gripper is a 1-DOF open/close command whose speed is already capped at the
    # hardware limit, so tracking the reference's finger velocity added a term that was numerically
    # constant and shaped nothing.
    robot_gripper_joint_pos_w = 1.5
    robot_arx_joint_pos_w = 5.0
    robot_arx_tuck_joint_pos_w = 2.0
    robot_base_joint_vel_w = 1.0
    robot_arm_joint_vel_w = 2.0
    door_joint_pos_w = 4.0
    # PULL-only binary bonus for the GRIPPER (panda_hand + the two fingers, see
    # HANDLE_CONTACT_FILTER_PRIM_PATHS) touching the handle during the grasp/pull window.
    hinge_gripper_contact_reward_w = 1.5
    # PUSH-only palm-handle contact reward: +palm_handle_reward_w per step whenever palm_center/
    # panda_hand presses the handle (> handle_contact_force_threshold) during the grasp->push-open window
    # (hinge_contact_mask, keyframes 2..5). Binary. For PULL this is inactive (is_push gate = 0), and
    # for PUSH the finger-inclusive hinge_gripper_contact reward is disabled -- fingers on the handle
    # are no longer rewarded on push.
    palm_handle_reward_w = 5.0
    robot_body_lin_vel_w = 1.0
    robot_body_ang_vel_w = 0.5
    # Joint-limit penalty, applied to the FRANKA ARM JOINTS ONLY (see joint_limit_penalty_joints).
    joint_limit_penalty_w = 40.0
    joint_limit_penalty_margin_ratio = 0.05
    # Which DOFs the joint-limit penalty is scored over. Everything else is excluded on purpose:
    #  - base x/y/rotation are virtual chassis DOFs whose limits are the arena, not the hardware;
    #  - the arx/x5 joints are pinned to a fixed tuck pose and never driven by the policy;
    #  - the gripper's limits ARE its operating points. Fully open (0.04) and fully closed (0.0) are
    #    exactly the URDF limits, so including it charged a constant penalty for simply holding the
    #    reference gripper pose and punished every real grasp squeeze.
    joint_limit_penalty_joints = list(arm_joints)
    # lambda_c in r = r_target - lambda_l*r_limit - lambda_c*r_contact
    self_collision_penalty_w = 10.0
    # Per-step penalty per base side panel/chassis body contacting the fixed door frame.
    # Strongly discourage frame impacts to protect the base and door frame.
    base_door_contact_penalty_w = 40.0
    # Penalty weight for the x5/arx camera arm contacting any door body (frame/panel/handle).
    # Harsh: the slender camera arm hitting the door is a serious real-world failure.
    x5_door_contact_penalty_w = 40.0
    # Keep control-box <-> door contact sensing for diagnostics, with no reward penalty.
    franka_box_contact_penalty_w = 0.0
    franka_box_contact_penalty_min_force = 10.0
    franka_box_contact_penalty_max_force = 40.0

    # Jerk penalty: sum((a_t - 2*a_t-1 + a_t-2)^2) over the whole policy action vector (base rot +
    # base xy + arm + finger), each component in [-1, 1]. Targets the SHAPE of the policy's own
    # output, not just its raw step-to-step size: a first-difference action-rate term also charges a
    # smooth, deliberate ramp (e.g. a steady acceleration into the pull), while jerk is zero for any
    # constant rate of change and only costs an actual kink or a sign-flipping oscillation -- the
    # thing that reads as "shaky" on hardware. Nothing else in this reward discourages it (the
    # *_joint_vel_w terms track the REFERENCE velocity, which says nothing about how smoothly the
    # policy's own commands change).
    #
    # Starting guess -- tune it. Different scale from a first-difference term: a single-step sign
    # flip (e.g. rate -1 -> +1) produces a jerk of up to 4 per dim (16 squared) instead of 2, so at
    # ~11 action dims a policy that is merely noisy sits under ~0.1 total per step, while one that is
    # actually oscillating near full-scale costs several units/step.
    action_jerk_penalty_w = 0.8
    # Penalize large normalized commands across all policy actions (base, arm, and fingers).
    # Kept modest so the teacher can still make purposeful reaches, pulls, and base motion.
    action_magnitude_penalty_w = 0.1

    robot_body_quat_scale = 1.0
    robot_key_body_pos_scale = 3.0
    robot_base_joint_pos_scale = 0.5
    robot_arm_joint_pos_scale = 0.2
    # Gripper tracking sharpness for exp(-scale * err^2). The error is a PRISMATIC opening in
    # METRES, so the LEAP-era 1.0 (tuned for radians over a ~1.5 rad finger sweep) made the term
    # numerically constant: the worst possible error is the 0.04 m stroke, i.e. err^2 = 1.6e-3, and
    # exp(-1.6e-3) = 0.998 for every state. Scale is therefore derived from the stroke instead of
    # hand-picked: 4 / stroke^2 puts a half-stroke error (0.02 m) at exp(-1) = 0.37.
    gripper_stroke_m = 0.04
    robot_gripper_joint_pos_scale = 4.0 / (gripper_stroke_m ** 2)
    robot_arx_tuck_joint_pos_scale = 0.2
    robot_base_joint_vel_scale = 0.5
    robot_arm_joint_vel_scale = 0.5
    door_joint_pos_scale = 5.0
    robot_body_lin_vel_scale = 10.0
    robot_body_ang_vel_scale = 10.0

    # Curriculum drift-termination thresholds (larger = looser = less likely to reset on drift). The
    # `_min` end is the EARLY-exploration setting (curriculum progress 0); the POSITION mins were
    # relaxed (key-body pos 0.5->0.7, door 0.5->0.7) so the policy is not killed so aggressively while
    # exploring, but the quat min was left at 1.8. The `_max` end (progress 1) is what distillation
    # pins to directly.
    reset_key_body_pos_delta_min = 0.7
    reset_key_body_quat_delta_min = 1.8
    reset_key_body_pos_delta_max = 0.9
    reset_key_body_quat_delta_max = 3.0
    reset_door_joint_pos_delta_min = 0.7
    reset_door_joint_pos_delta_max = 0.8
    # Task-based success: the robot must end up traversed to the FAR side of the door (measured as
    # distance the base has moved past the door plane along the approach axis, +x -> door -> far side).
    # Push refs traverse well past the door, so they need a real clearance; pull refs only end just
    # past (or at) the doorway, so they use a lenient threshold. Push vs pull is inferred from how far
    # the reference motion's final base moves past the door (> success_far_push_ref_dist => push).
    success_far_push_dist = 0.5
    success_far_pull_dist = 0.0
    success_far_push_ref_dist = 0.75
    # We are slowly increasing our tolerance on base position drift and slowly only resettting the env from the first key frame
    # This variable is used to indicate when we stop increasing the tolerance and reset the env from the first key frame for the greatest probability
    reset_progress_total = 2.5e5  # Long reset curriculum
    use_motion_ref = not eureka_pull
    # ADR should ramp faster than the reference-motion reset curriculum so physics randomization is not lagging behind.
    adr_reset_progress_total = 1e5  # Long active ADR ramp

    alive_base = 10.0
    alive_bonus = 20.0
    termination_penalty = -100.0

    # Keep DR opt-in so the default task is the clean baseline.
    enable_adr = True
    num_adr_increments = 20
    starting_adr_increments = 0
    dr_metrics_interval = 100
    log_verbose_dr_metrics = True

    events: EventCfg = EventCfg()

    # These are the ADR endpoints for simulator parameters handled by EventTerms at reset.
    # Door-board mass and door gains are specified in physical units, while robot gains use multipliers.
    # The door board starts at stiffness=63 and damping=8.8 (~midpoint of its ADR endpoints).
    adr_cfg_dict = {
        "num_increments": num_adr_increments,
        "door_board_mass": {
            "mass_distribution_params": (60.0, 150.0),
        },
        "robot_joint_stiffness_and_damping": {
            # Full-ADR multipliers: 0.5..2x nominal Franka stiffness and damping.
            "stiffness_distribution_params": (0.5, 2.0),
            "damping_distribution_params": (0.5, 2.0),
        },
        # Give the mobile base the same ADR progression and gain multipliers as the Franka.
        "base_impedance_correlated": {
            # One shared ADR-ramped multiplier for all base K/D gains (X/Y and yaw).
            "base_impedance_multiplier_range": (0.5, 2.0),
        },
        "door_board_joint_stiffness_and_damping": {
            # FINAL (full-ADR) stiffness band, UNIFORM (not log-uniform -- see the "distribution"
            # field on the EventCfg term itself, which ADR never touches) over 5..500 Nm/rad.
            "stiffness_distribution_params": (5.0, 200.0),  # final full-ADR panel stiffness cap
            # Nm*s/rad. zeta = c/(2*sqrt(k*I)), I ~= 24 kg*m^2. Rescaled with the stiffness band to
            # hold the same damping ratios as before: zeta ~= 0.11 at the floor (free-swinging soft
            # doors), ~= 0.32 at the ceiling (real drag on stiff doors).
            "damping_distribution_params": (2.5, 70.0),  # was (3.0, 90.0), temp update
        },
        "door_board_joint_friction": {
            # Coulomb breakaway friction on the panel swing. Ramps from the (0, 0) EventTerm base out to
            # (0, 0.7); 0.5 reproduced real, so 0.7 over-covers it. Coefficient (load-dependent), not Nm.
            # Coulomb breakaway friction endpoint; 0.5 reproduced real, 0.7 over-covers.
            "friction_distribution_params": (0.0, 0.7),
        },
        "door_hinge_joint_stiffness_and_damping": {
            # Floor raised and ceiling trimmed (15..90 -> 25..70): the weak end was the problem, not
            # the strong end. Below ~25 Nm/rad the spring stays UNDER the 1..5 Nm effort cap for most
            # of the lever's travel, so those handles crept home instead of snapping; 25 keeps every
            # door saturated down to theta = 0.2 rad. The ceiling buys nothing above that -- past
            # saturation more stiffness only moves the onset -- so it comes back to 70.
            "stiffness_distribution_params": (25.0, 70.0),  # was (10.0, 60.0), temp update
            # Ceiling CUT 1.0 -> 0.5, same reasoning as the start band: the old ceiling let ADR draw
            # handles that took ~1 s to return, which is a sluggish lever, not a hard one. Floor left
            # near zero so nearly free-returning handles stay in the mix.
            "damping_distribution_params": (0.02, 0.5),  # was (0.03, 1.0), temp update
        },
        "door_hinge_joint_effort_limit": {
            "effort_limit_distribution_params": door_handle_effort_limit_range_nm,
        },
    }

    # These terms are sampled inside the env because they perturb reset state, observations, and controller targets.
    #
    # NOTE: the gripper DOF is deliberately absent from EVERY group here. All four LEAP-era finger
    # entries were in radians against a ~1.5 rad finger sweep, which on the 0.04 m prismatic gripper
    # meant spawn noise of 2.5x the whole stroke, observation noise of half the stroke, and velocity
    # noise 3x the joint's own speed limit -- i.e. randomization far larger than the signal. The real
    # hand is a single actuator with an accurate width encoder, so it now carries no reset,
    # observation, or PD-target noise at all.
    adr_custom_cfg_dict = {
        "robot_spawn": {
            "base_xy_joint_pos_noise": (0.0, 0.1),
            "base_rot_joint_pos_noise": (0.0, 0.05),
            "arm_joint_pos_noise": (0.0, 0.15),
        },
        "robot_state_noise": {
            "base_xy_joint_pos_noise": (0.0, 0.003),
            "base_xy_joint_pos_bias": (0.0, 0.002),
            "base_rot_joint_pos_noise": (0.0, 0.01),
            "base_rot_joint_pos_bias": (0.0, 0.006),
            "arm_joint_pos_noise": (0.0, 0.01),
            "arm_joint_pos_bias": (0.0, 0.006),
            "key_body_pos_noise": (0.0, 0.01),
            "key_body_pos_bias": (0.0, 0.005),
            "key_body_quat_noise": (0.0, 0.01),
            "key_body_quat_bias": (0.0, 0.005),
            "base_xy_joint_vel_noise": (0.0, 0.03),
            "base_xy_joint_vel_bias": (0.0, 0.015),
            "base_rot_joint_vel_noise": (0.0, 0.08),
            "base_rot_joint_vel_bias": (0.0, 0.04),
            "arm_joint_vel_noise": (0.0, 0.1),
            "arm_joint_vel_bias": (0.0, 0.05),
            "body_lin_vel_noise": (0.0, 0.05),
            "body_lin_vel_bias": (0.0, 0.03),
            "body_ang_vel_noise": (0.0, 0.1),
            "body_ang_vel_bias": (0.0, 0.05),
        },
        "door_state_noise": {
            "door_pos_noise": (0.0, 0.01),
            "door_pos_bias": (0.0, 0.005),
            "door_joint_pos_noise": (0.0, 0.01),
            "door_joint_pos_bias": (0.0, 0.005),
        },
        "pd_targets": {
            "base_xy_target_noise": (0.0, 0.0015),
            "base_rot_target_noise": (0.0, 0.005),
            "arm_target_bias_scale": (0.0, 1.0),
            "arm_target_step_noise_scale": (0.0, 1.0),
        },
        # Action latency (in env/control steps; env dt = sim_dt * decimation = 1/15 s).
        # The PD target applied on a given step is the one the policy produced `latency` steps
        # earlier. ADR ramps the upper bound from 1 step up to 3 steps (~3/15 s = 200 ms); the
        # lower bound stays at 1, so latency is sampled uniformly in [1, current_max] per env at
        # each reset. Index [0] is the starting/minimum latency, index [1] the max at full ADR.
        "action_latency": {
            "latency_steps": (1, 3),
        },
    }

    # Change this to where you store your motions
    motion_file = "trajectory.pkl"
