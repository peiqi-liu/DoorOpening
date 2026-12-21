import math
import xml.etree.ElementTree as ET
from typing import Literal

import torch
from isaaclab.utils.math import euler_xyz_from_quat, quat_apply, quat_from_euler_xyz, quat_mul, quat_inv

from DoorOpening.constants.robot_constants import FRANKA_DEFAULT_JOINT_POS, FRANKA_JOINT_NAMES
from DoorOpening.utils.state_machine.api import get_board_interior_contact_pos, get_board_pos, get_hinge_pos, solve_ik
from DoorOpening.utils.extract_pointcloud_from_articulation import sample_pointcloud_from_link_name
from DoorOpening.constants.robot_constants import (
    DRIVEN_FINGER_JOINT_NAME,
    FULL_JOINT_NAMES,
    GRIPPER_CLOSED_WIDTH,
    GRIPPER_OPEN_WIDTH,
)

HandleSide = Literal["right", "left"]
TRAVERSE_YAW_OFFSET_RAD = math.radians(18.0)

# Null-space posture anchor for the LEFT pull planner's IK (see api.solve_ik).
#
# The stock FRANKA_DEFAULT_JOINT_POS anchors panda_joint2 at -0.25*pi, which resolves the arm's
# redundancy into a SHOULDER-DOWN branch: panda_link2's far end (the panda_link3 origin) sinks to
# z = 0.70 m, straight into the arx camera arm's band (z 0.65..0.75, |xy| <= 0.282 off the base
# axis). Measured over the first 8 PartNetv5_plusplus doors, the closest franka<->arx approach on
# the reference trajectory was 1 mm -- i.e. the reference itself interpenetrates, on essentially
# every door, and no reward penalty can fix a demo that is already inside the camera arm.
#
# Anchoring the shoulder at +0.15*pi instead lifts that branch. Only panda_joint2 moves; every
# other joint keeps the stock anchor, and the spawn pose (DEFAULT_JOINT_POS) is a separate constant
# and is untouched. This is ONE of three changes that had to land together -- see the retract and
# pull_base_y_offset notes in the left planner; the anchor alone tops out at -0.028 m (still
# interpenetrating), because it cannot move a waypoint that is itself sitting on the base.
LEFT_PULL_IK_ANCHOR_JOINT_POS = {
    **FRANKA_DEFAULT_JOINT_POS,
    "panda_joint2": 0.15 * math.pi,
}


def _read_handle_hard_stop_rad(door_urdf_path: str) -> float:
    """Read this asset's joint_2 upper limit for its reference unlatch target."""
    root = ET.parse(door_urdf_path).getroot()
    joint = next((item for item in root.findall("joint") if item.get("name") == "joint_2"), None)
    limit = None if joint is None else joint.find("limit")
    upper = None if limit is None else limit.get("upper")
    if upper is None:
        raise ValueError(f"Door URDF {door_urdf_path!r} has no finite joint_2 upper hard stop.")
    hard_stop = float(upper)
    if not math.isfinite(hard_stop) or hard_stop <= 0.0:
        raise ValueError(f"Door URDF {door_urdf_path!r} has invalid joint_2 upper limit {upper!r}.")
    return hard_stop


# The Franka gripper is ONE commanded DOF, at this index of FULL_JOINT_NAMES -- NOT the 16-joint
# LEAP block the old code wrote. q_robot is laid out base(3) + panda(7) + finger(1) + x5 camera(6)
# = 17, so the old `q_robot[10:26] = open_hand(...)` both mismatched shape (7 slots vs 2 values)
# and, had it fitted, would have overwritten all six x5 CAMERA joints along with the gripper.
GRIPPER_Q_IDX = FULL_JOINT_NAMES.index(DRIVEN_FINGER_JOINT_NAME)


def _set_gripper(q_robot: torch.Tensor, width: float) -> None:
    """Command the single driven finger joint. The follower finger mimics it in the model."""
    q_robot[GRIPPER_Q_IDX] = width


def _seed_ik_from_anchor(
    q_robot: torch.Tensor,
    anchor_joint_pos: dict[str, float],
) -> torch.Tensor:
    """Return an IK seed whose arm joints come from a deliberate posture anchor.

    The base is intentionally left at its current value; ``solve_ik`` recomputes it from
    ``base_pose``.  This is used only at the first pull waypoint so the planner can sacrifice
    continuity at the grasp-to-pull transition, then continue from the newly solved posture.
    """
    q_seed = q_robot.clone()
    for joint_name in FRANKA_JOINT_NAMES:
        q_seed[FULL_JOINT_NAMES.index(joint_name)] = q_robot.new_tensor(anchor_joint_pos[joint_name])
    return q_seed


def get_rotation_quat(roll, pitch, yaw, device):
    return quat_from_euler_xyz(
        roll=torch.tensor([[roll]], device=device),
        pitch=torch.tensor([[pitch]], device=device),
        yaw=torch.tensor([[yaw]], device=device),
    ).squeeze(0)


def _make_pose(position: torch.Tensor, quat: torch.Tensor) -> torch.Tensor:
    return torch.cat([position, quat], dim=-1)


# FRAME: every palm_pose below is a panda_hand pose, because that is what solve_ik drives
# (api.py builds PinocchioIKSolver with ee_link_name="panda_hand").
#
# panda_hand is the WRIST MOUNT, not the contact point -- glorbot.urdf hangs palm_center, the grasp
# centre between the fingers, off it at xyz (0, 0, 0.1034), i.e. 103.4 mm further along the
# approach axis. So a target here places the wrist, and the fingers close ~10 cm beyond it. The
# offsets in each step are tuned against THAT convention; they are not contact points, and the
# LEAP-era palm_lower values they grew from meant something different again.


def _identity_quat(device) -> torch.Tensor:
    return torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=device)


def _append_state(
    robot_traj: list[torch.Tensor],
    door_traj: list[torch.Tensor],
    key_indices: list[int],
    q_robot: torch.Tensor,
    q_door: torch.Tensor,
    *,
    mark_keyframe: bool,
) -> None:
    # print(f"Appending state: {q_robot}, {q_door}")
    robot_traj.append(q_robot.clone())
    door_traj.append(q_door.clone())
    if mark_keyframe:
        key_indices.append(len(robot_traj) - 1)


def _traverse_after_panel_push(
    robot_urdf_path,
    robot_initial_pose,
    robot_traj,
    door_traj,
    key_indices,
    q_robot,
    q_door,
    base_target_pos,
    palm_target_pose,
    blocking_yaw,
    initial_yaw,
    mid_y,
    franka_default_q,
    device,
    reference_joint_pos=None,
    palm_slide_distance=0.25,
    moving_yaw_reset=False,
    crossing_distance=0.40,
    door_angle_at_yaw_reset=None,
    backup_distance=0.15,
    backup_left_distance=0.15,
    arm_reset_during_crossing=False,
):
    """Clear the panel, turn, cross while sliding the hand, then release it."""
    backup_steps = 3
    turn_steps = 4
    forward_steps = 8
    start_base_pos = base_target_pos.clone()
    fixed_palm_pose = palm_target_pose.clone()
    traverse_yaw = initial_yaw + TRAVERSE_YAW_OFFSET_RAD
    ik_kwargs = {"num_attempts": 1}
    if reference_joint_pos is not None:
        ik_kwargs["reference_joint_pos"] = reference_joint_pos

    # Back away and move left to disengage, without moving the hand target in
    # world coordinates. For the nominal -x facing direction, left is -y.
    for step in range(1, backup_steps + 1):
        base_target_pos = start_base_pos.clone()
        frac = step / backup_steps
        base_target_pos[:, 0] += backup_distance * frac
        base_target_pos[:, 1] -= backup_left_distance * frac
        base_target_pose = _make_pose(
            base_target_pos, get_rotation_quat(0.0, 0.0, blocking_yaw, device)
        )
        q_robot[:10] = solve_ik(
            robot_urdf_path, q_robot[:10], palm_pose=fixed_palm_pose,
            base_pose=base_target_pose, robot_initial_pose=robot_initial_pose,
            **ik_kwargs,
        )[0]
        _set_gripper(q_robot, GRIPPER_OPEN_WIDTH)
        _append_state(robot_traj, door_traj, key_indices, q_robot, q_door,
                      mark_keyframe=(step == backup_steps))

    # Face the neutral initial yaw before crossing, holding the hand in place.
    for step in range(1, turn_steps + 1):
        yaw = blocking_yaw + (initial_yaw - blocking_yaw) * step / turn_steps
        base_target_pose = _make_pose(
            base_target_pos, get_rotation_quat(0.0, 0.0, yaw, device)
        )
        q_robot[:10] = solve_ik(
            robot_urdf_path, q_robot[:10], palm_pose=fixed_palm_pose,
            base_pose=base_target_pose, robot_initial_pose=robot_initial_pose,
            **ik_kwargs,
        )[0]
        _set_gripper(q_robot, GRIPPER_OPEN_WIDTH)
        _append_state(robot_traj, door_traj, key_indices, q_robot, q_door,
                      mark_keyframe=(step == turn_steps))

    # Cross to the inner side before releasing the arm.
    mid_base_pos = start_base_pos.clone()
    mid_base_pos[:, 0] -= crossing_distance
    mid_base_pos[:, 1] = mid_y
    backed_up_pos = base_target_pos.clone()
    for step in range(1, forward_steps + 1):
        frac = step / forward_steps
        base_target_pos = backed_up_pos + frac * (mid_base_pos - backed_up_pos)
        # Start forward before moving right. The first two forward waypoints
        # retain the left clearance, then recover it over the remaining six.
        lateral_recovery_frac = max(0.0, (step - 2) / (forward_steps - 2))
        base_target_pos[:, 1] = backed_up_pos[:, 1] + lateral_recovery_frac * (
            mid_base_pos[:, 1] - backed_up_pos[:, 1]
        )
        base_target_pose = _make_pose(
            base_target_pos, get_rotation_quat(0.0, 0.0, initial_yaw, device)
        )
        step_palm_pose = fixed_palm_pose.clone()
        step_palm_pose[:, 0] -= palm_slide_distance * frac
        q_robot[:10] = solve_ik(
            robot_urdf_path, q_robot[:10], palm_pose=step_palm_pose,
            base_pose=base_target_pose, robot_initial_pose=robot_initial_pose,
            **ik_kwargs,
        )[0]
        _set_gripper(q_robot, GRIPPER_OPEN_WIDTH)
        _append_state(robot_traj, door_traj, key_indices, q_robot, q_door,
                      mark_keyframe=False)

    # Turn to +25 degrees only after crossing, holding the hand at slide end.
    crossed_palm_pose = fixed_palm_pose.clone()
    crossed_palm_pose[:, 0] -= palm_slide_distance
    for step in range(1, turn_steps + 1):
        yaw = initial_yaw + (traverse_yaw - initial_yaw) * step / turn_steps
        base_target_pose = _make_pose(
            base_target_pos, get_rotation_quat(0.0, 0.0, yaw, device)
        )
        q_robot[:10] = solve_ik(
            robot_urdf_path, q_robot[:10], palm_pose=crossed_palm_pose,
            base_pose=base_target_pose, robot_initial_pose=robot_initial_pose,
            **ik_kwargs,
        )[0]
        _set_gripper(q_robot, GRIPPER_OPEN_WIDTH)
        _append_state(robot_traj, door_traj, key_indices, q_robot, q_door,
                      mark_keyframe=(step == turn_steps))

    # On the left-pull motion, start the arm return as the base resumes crossing
    # instead of inserting a stationary arm-reset waypoint.
    if not arm_reset_during_crossing:
        q_robot[3:10] = franka_default_q
        _append_state(robot_traj, door_traj, key_indices, q_robot, q_door,
                      mark_keyframe=True)

    # Return to the initial yaw while continuing to cross the doorway.
    far_base_pos = mid_base_pos.clone()
    far_base_pos[:, 0] = -0.75
    far_base_pos[:, 1] = 0.0
    if moving_yaw_reset:
        reset_base_pos = mid_base_pos + 0.55 * (far_base_pos - mid_base_pos)
        reset_base_pose = _make_pose(
            reset_base_pos, get_rotation_quat(0.0, 0.0, initial_yaw, device)
        )
        q_robot[:10] = solve_ik(
            robot_urdf_path, q_robot[:10], palm_pose=None,
            base_pose=reset_base_pose, robot_initial_pose=robot_initial_pose,
            **ik_kwargs,
        )[0]
        q_robot[3:10] = franka_default_q
        if door_angle_at_yaw_reset is not None:
            # The hand has released the panel. Let the door close against the
            # traversing base while the base keeps moving through the frame.
            q_door = torch.tensor([door_angle_at_yaw_reset, 0.0], device=device)
        _append_state(robot_traj, door_traj, key_indices, q_robot, q_door,
                      mark_keyframe=True)
    far_base_pose = _make_pose(
        far_base_pos,
        get_rotation_quat(0.0, 0.0, initial_yaw if moving_yaw_reset else traverse_yaw, device),
    )
    q_robot[:10] = solve_ik(
        robot_urdf_path, q_robot[:10], palm_pose=None,
        base_pose=far_base_pose, robot_initial_pose=robot_initial_pose,
        **ik_kwargs,
    )[0]
    q_robot[3:10] = franka_default_q
    _set_gripper(q_robot, GRIPPER_OPEN_WIDTH)
    q_door = torch.tensor([0.0, 0.0], device=device)
    _append_state(robot_traj, door_traj, key_indices, q_robot, q_door,
                  mark_keyframe=True)


def _pull_hinge_angle(
    theta: float,
    unlatch_angle: float,
    hold_until_theta: float,
    release_by_theta: float,
) -> float:
    """Lever (joint_2) angle to command at panel angle ``theta`` during the pull sweep.

    The lever is HELD down at ``unlatch_angle`` (i.e. against its mechanical stop) until the panel
    has opened to ``hold_until_theta``, then ramps linearly back to 0 by ``release_by_theta``.

    This replaces dropping the lever to 0 on the first pull frame, which was wrong in three ways:

    1. Mechanically, a depressed lever resting on its hard stop is what gives the pull a RIGID
       reaction point. Released to 0, the lever is free to swing back down through its whole travel,
       so a gripper pulling on the handle first re-rotates the lever (up to the stop again) before
       any of that force reaches the panel. The handle turns under the grasp instead of moving the
       door -- which matters far more for a 2-finger pinch than it did for a wrapped hand.
    2. It is what a person does: you keep the lever pressed while you are still holding the handle
       and let it spring back only as you release, which is now Step 5.
    3. It keeps ``edit_door_articulation``'s relock test (panel near closed AND lever below the
       unlatch threshold) decisively false through the early pull, so the latch cannot re-catch if
       the panel drifts back toward closed.
    """
    if theta <= hold_until_theta:
        return unlatch_angle
    if theta >= release_by_theta:
        return 0.0
    span = release_by_theta - hold_until_theta
    return unlatch_angle * (release_by_theta - theta) / span


def _rotate_xy_clockwise(x_offset: float, y_offset: float, theta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    c = torch.cos(theta)
    s = torch.sin(theta)
    return x_offset * c + y_offset * s, -x_offset * s + y_offset * c


def _rotate_xy_counterclockwise(x_offset: float, y_offset: float, theta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    c = torch.cos(theta)
    s = torch.sin(theta)
    return x_offset * c - y_offset * s, x_offset * s + y_offset * c


def _init_planner_state(robot_initial_q, door_initial_q):
    robot_traj: list[torch.Tensor] = []
    door_traj: list[torch.Tensor] = []
    key_idx_in_key_indices: list[int] = []

    q_robot = robot_initial_q.clone()
    q_door = door_initial_q.clone()

    _append_state(
        robot_traj,
        door_traj,
        key_idx_in_key_indices,
        q_robot,
        q_door,
        mark_keyframe=False,
    )

    return q_robot, q_door, robot_traj, door_traj, key_idx_in_key_indices


def state_machine_offline_right_pull_door(
    robot_urdf_path,
    door_urdf_path,
    robot_initial_pose,   # (1, 7) world
    door_initial_pose,    # (1, 7) world
    robot_initial_q,      # (ndof,)
    door_initial_q,       # (2,) [board, hinge]
    device="cpu",
):
    """
    Offline planner for a right-side handle, pull-type door.

    This is intentionally separate from the left-door function so all
    right-door tuning stays local and obvious.
    """

    q_robot, q_door, robot_traj, door_traj, key_idx_in_key_indices = _init_planner_state(
        robot_initial_q, door_initial_q
    )

    base_target_rot = robot_initial_pose[:, 3:].to(device).clone()
    default_palm_rot = get_rotation_quat(math.pi, math.pi, math.pi, device)

    _append_state(
        robot_traj,
        door_traj,
        key_idx_in_key_indices,
        q_robot,
        q_door,
        mark_keyframe=True,
    )

    franka_default_q = torch.tensor(
        [FRANKA_DEFAULT_JOINT_POS[name] for name in FRANKA_JOINT_NAMES],
        device=device,
    )

    # -------------------------
    # Step 1: Pregrasp
    # -------------------------
    handle_pos = get_hinge_pos(
        door_urdf_path,
        door_initial_pose,
        q_door.unsqueeze(0),
    ).to(device)

    # Unified with the push-right planner so pregrasp/grasp base + palm offsets match
    # (keeps the base off the side wall, like the push planner).
    # Base pulled back for more grasp standoff (0.67); the robot grasps from a bit more standoff (palm offsets
    # unchanged -> the arm just reaches slightly further forward).
    # Base stands 5 cm further BACK from the door (0.67 -> 0.72; +x is away from the panel, the
    # robot faces -x). Shared by pregrasp, grasp AND unlatch -- Steps 2 and 3 reuse this same
    # base_target_pose -- so this one value backs the whole approach off. Palm offsets are
    # unchanged and measured from the handle, so the arm simply reaches 5 cm further forward.
    pregrasp_base_x_offset = 0.72
    pregrasp_base_y_offset = -0.35
    # Moved back (0.40 -> 0.45): larger palm<->door x gap to compensate for removing the
    # finger<->panel contact penalty (the demo grasps from further out so fingers don't press panel).
    pregrasp_palm_x_offset = 0.4
    pregrasp_palm_y_offset = -0.15
    pregrasp_palm_z_offset = 0.25

    base_target_pos = handle_pos.clone()
    base_target_pos[:, 0] += pregrasp_base_x_offset
    base_target_pos[:, 1] += pregrasp_base_y_offset
    base_target_pose = _make_pose(base_target_pos, base_target_rot)

    palm_target_pos = handle_pos.clone()
    palm_target_pos[:, 0] += pregrasp_palm_x_offset
    palm_target_pos[:, 1] += pregrasp_palm_y_offset
    palm_target_pos[:, 2] += pregrasp_palm_z_offset
    palm_target_pose = _make_pose(palm_target_pos, default_palm_rot)

    q_robot[:10] = solve_ik(
        robot_urdf_path,
        q_robot[:10],
        palm_pose=palm_target_pose,
        base_pose=base_target_pose,
        robot_initial_pose=robot_initial_pose,
    )[0]
    

    _append_state(
        robot_traj,
        door_traj,
        key_idx_in_key_indices,
        q_robot,
        q_door,
        mark_keyframe=True,
    )

    # -------------------------
    # Step 2: Move to grasp
    # -------------------------
    # Unified with the push-right planner so grasp palm<->handle offsets match.
    # Right-handle door: nudge grasp EE ~2.5 cm LEFT (-y, toward door center) and ~1.5 cm FORWARD
    # (-x, toward the handle/door). Robot faces -x, so right=+y / left=-y / forward=-x.
    # Palm<->door x gap kept at 0.035: enough clearance that the grasp doesn't drive fingers into
    # the panel, without reaching as deep as the 0.025 tuned for the thicker HEAD lever bars.
    grasp_palm_x_offset = 0.035
    grasp_palm_y_offset = -0.085
    grasp_palm_z_offset = 0.10
    grasp_open_ratio = 0.70

    palm_target_pos = handle_pos.clone()
    palm_target_pos[:, 0] += grasp_palm_x_offset
    palm_target_pos[:, 1] += grasp_palm_y_offset
    palm_target_pos[:, 2] += grasp_palm_z_offset
    palm_target_pose = _make_pose(palm_target_pos, default_palm_rot)

    q_robot[:10] = solve_ik(
        robot_urdf_path,
        q_robot[:10],
        palm_pose=palm_target_pose,
        base_pose=base_target_pose,
        robot_initial_pose=robot_initial_pose,
    )[0]
    _set_gripper(q_robot, GRIPPER_OPEN_WIDTH)

    _append_state(
        robot_traj,
        door_traj,
        key_idx_in_key_indices,
        q_robot,
        q_door,
        mark_keyframe=True,
    )

    # -------------------------
    # Step 3: Rotate hinge (unlatch)
    # -------------------------
    # Press this asset's own mechanical stop, not a shared angle: the unlatch threshold in sim is
    # sampled below this URDF limit by the configured stop-to-threshold gap.
    unlatch_hinge_angle = _read_handle_hard_stop_rad(door_urdf_path)
    unlatch_palm_y_delta = 0.0
    unlatch_palm_z_delta = -0.08
    unlatch_rot_roll = math.pi
    unlatch_rot_pitch = math.pi
    unlatch_rot_yaw = math.pi + 0.25

    q_door = torch.tensor([0.0, unlatch_hinge_angle], device=device)

    palm_target_pose = palm_target_pose.clone()
    palm_target_pose[:, 1] += unlatch_palm_y_delta
    palm_target_pose[:, 2] += unlatch_palm_z_delta
    palm_target_pose[:, 3:] = get_rotation_quat(
        unlatch_rot_roll,
        unlatch_rot_pitch,
        unlatch_rot_yaw,
        device,
    )

    q_robot[:10] = solve_ik(
        robot_urdf_path,
        q_robot[:10],
        palm_pose=palm_target_pose,
        base_pose=base_target_pose,
        robot_initial_pose=robot_initial_pose,
    )[0]

    _append_state(
        robot_traj,
        door_traj,
        key_idx_in_key_indices,
        q_robot,
        q_door,
        mark_keyframe=True,
    )

    # -------------------------
    # Step 4: Pull door open
    # -------------------------
    pull_theta_start = 0.3
    pull_theta_stop = 1.25
    pull_theta_step = 0.10

    # Held flat while the panel is not yet confidently open (0.3 rad -- matches pull_theta_start, well
    # past the door_closed_range=0.05 rad relock boundary), then released QUICKLY rather than dragged
    # out across the rest of the sweep: the never-closing gripper has no reason to keep pressing once
    # the panel is swinging on its own, and doing so was the main slip-risk driver.
    pull_hinge_hold_until_theta = 0.3  # was 0.15, temp update
    pull_hinge_release_by_theta = 0.5  # was pull_theta_stop (1.25), temp update

    # Base held a further 10 cm back through the pull sweep. This offset is measured from the
    # handle, which travels TOWARD the robot as the panel swings, so the whole sweep is where the
    # chassis is most crowded by the opening leaf. The palm offsets are handle-relative and
    # unchanged, so the arm simply reaches 10 cm further forward.
    pull_base_x_offset = 0.70  # was 0.60, temp update
    pull_base_y_gain = -0.25 / 1.45

    pull_palm_x_offset_closed = 0.05
    pull_palm_y_offset_closed = -0.08
    pull_palm_z_offset = 0.08

    pull_rot_roll_base = math.pi
    pull_rot_roll_per_theta = -1.0
    pull_rot_pitch = math.pi
    pull_rot_yaw = math.pi

    theta_values = torch.arange(
        pull_theta_start,
        pull_theta_stop + 1e-6,
        pull_theta_step,
        device=device,
    )

    for pull_step, theta in enumerate(theta_values):
        q_door = torch.tensor(
            [
                theta.item(),
                _pull_hinge_angle(
                    theta.item(),
                    unlatch_hinge_angle,
                    pull_hinge_hold_until_theta,
                    pull_hinge_release_by_theta,
                ),
            ],
            device=device,
        )

        handle_pos = get_hinge_pos(
            door_urdf_path,
            door_initial_pose,
            q_door.unsqueeze(0),
        ).to(device)

        base_target_pos = handle_pos.clone()
        base_target_pos[:, 0] += pull_base_x_offset
        base_target_pos[:, 1] = theta.item() * pull_base_y_gain
        base_target_pose = _make_pose(base_target_pos, base_target_rot)

        palm_dx, palm_dy = _rotate_xy_clockwise(
            pull_palm_x_offset_closed,
            pull_palm_y_offset_closed,
            theta,
        )

        palm_target_pos = handle_pos.clone()
        palm_target_pos[:, 0] += palm_dx
        palm_target_pos[:, 1] += palm_dy
        palm_target_pos[:, 2] += pull_palm_z_offset

        palm_target_rot = get_rotation_quat(
            pull_rot_roll_base + pull_rot_roll_per_theta * theta.item(),
            pull_rot_pitch,
            pull_rot_yaw,
            device,
        )
        palm_target_pose = _make_pose(palm_target_pos, palm_target_rot)

        ik_seed = q_robot[:10]
        ik_kwargs = {}
        if pull_step == 0:
            # Start the pull from a known null-space posture instead of the unlatch solution.
            # The following waypoints use this solved pose as their continuity seed.
            ik_seed = _seed_ik_from_anchor(q_robot, FRANKA_DEFAULT_JOINT_POS)[:10]
            ik_kwargs = {
                "reference_joint_pos": FRANKA_DEFAULT_JOINT_POS,
                "num_attempts": 8,
            }
        else:
            ik_kwargs = {"num_attempts": 1}

        q_robot[:10] = solve_ik(
            robot_urdf_path,
            ik_seed,
            palm_pose=palm_target_pose,
            base_pose=base_target_pose,
            robot_initial_pose=robot_initial_pose,
            **ik_kwargs,
        )[0]

        _append_state(
            robot_traj,
            door_traj,
            key_idx_in_key_indices,
            q_robot,
            q_door,
            mark_keyframe=False,
        )

    key_idx_in_key_indices.append(len(robot_traj) - 1)

    # -------------------------
    # Step 5: Move to the blocking base pose while releasing the hinge
    # -------------------------
    _, _, robot_initial_yaw = euler_xyz_from_quat(base_target_rot)

    # Absorbs the 10 cm the pull sweep just backed off (this delta is measured from the LAST pull
    # base pose), so the blocking pose below lands exactly where it did before.
    release_base_x_delta_1 = -0.26  # 4 cm farther forward at the blocking pose
    # Blocking pose Y: -y approaches the open leaf (left), +y backs away (right). Moved a bit LEFT
    # (0.20 -> 0.10), toward the leaf, for better blocking -- the arm now retracts to the right, so
    # the base no longer needs to stay clear of it on that side.
    release_base_y = 0.10
    release_palm_x_delta = 0.25
    release_palm_y_delta = -0.1
    # Backed the blocking base off the door (-0.18 -> -0.10, i.e. +0.08 behind in x) so the arm has
    # reach headroom to retract further. This is the door-blocking pose held through the push, so
    # keep the back-off small to preserve blocking margin. (+x back is fine; +y right was not.)
    release_base_x_delta_2 = -0.10
    release_door_open_angle = 1.35

    # Turn the base toward the opened panel on +y before the push phase.
    tilt_base_yaw = 1.0
    tilted_base_rot = get_rotation_quat(
        0.0,
        0.0,
        robot_initial_yaw.item() + tilt_base_yaw,
        device,
    )
    push_palm_rot = get_rotation_quat(0.0, 0.0, -math.pi / 2, device)
    contact_virtual_door_angle = 1.1
    push_door_open_angle = 1.5

    base_target_pos[:, 0] += release_base_x_delta_1
    base_target_pos[:, 1] = release_base_y
    base_target_pose = _make_pose(base_target_pos, tilted_base_rot)

    q_robot[:10] = solve_ik(
        robot_urdf_path,
        q_robot[:10],
        palm_pose=palm_target_pose,
        base_pose=base_target_pose,
        robot_initial_pose=robot_initial_pose,
    )[0]

    _append_state(
        robot_traj,
        door_traj,
        key_idx_in_key_indices,
        q_robot,
        q_door,
        mark_keyframe=False,
    )

    palm_target_pose = palm_target_pose.clone()
    palm_target_pose[:, 0] += release_palm_x_delta
    palm_target_pose[:, 1] += release_palm_y_delta
    palm_target_pose[:, 3:] = default_palm_rot

    base_target_pos[:, 0] += release_base_x_delta_2
    base_target_pos[:, 1] = release_base_y
    base_target_pose = _make_pose(base_target_pos, tilted_base_rot)

    q_robot[:10] = solve_ik(
        robot_urdf_path,
        q_robot[:10],
        palm_pose=palm_target_pose,
        base_pose=base_target_pose,
        robot_initial_pose=robot_initial_pose,
    )[0]

    _set_gripper(q_robot, GRIPPER_OPEN_WIDTH)
    q_door = torch.tensor([release_door_open_angle, 0.0], device=device)

    _append_state(
        robot_traj,
        door_traj,
        key_idx_in_key_indices,
        q_robot,
        q_door,
        mark_keyframe=True,
    )

    # -------------------------
    # Step 6: Retract the arm to the left side of the tilted base
    # -------------------------
    # First move the open hand backward (+world x), right (+world y), and up
    # before sweeping farther around the panel's free edge at the elevated pose.
    # Tunable retreat offsets (metres, world axes from the released palm pose).
    back_clearance_world_x_offset_m = 0.10
    back_clearance_world_y_offset_m = 0.08
    back_clearance_world_z_m = 1.20
    back_clearance_pos = palm_target_pose[:, :3].clone()
    back_clearance_pos[:, 0] += back_clearance_world_x_offset_m
    back_clearance_pos[:, 1] += back_clearance_world_y_offset_m
    back_clearance_pos[:, 2] = back_clearance_world_z_m
    back_clearance_pose = _make_pose(back_clearance_pos, default_palm_rot)
    q_robot[:10] = solve_ik(
        robot_urdf_path,
        q_robot[:10],
        palm_pose=back_clearance_pose,
        base_pose=None,
        robot_initial_pose=robot_initial_pose,
        num_attempts=1,
    )[0]
    _set_gripper(q_robot, GRIPPER_OPEN_WIDTH)
    _append_state(
        robot_traj, door_traj, key_idx_in_key_indices, q_robot, q_door,
        mark_keyframe=False,
    )

    # No base move at retract: it stays at the door-blocking pose. This wider
    # backward/right/up sweep clears the panel before the arm approaches it to push.
    retreat_world_x_offset_m = 0.14
    retreat_world_y_offset_m = 0.10
    retreat_world_z_m = 1.20
    retreat_palm_pos = palm_target_pose[:, :3].clone()
    retreat_palm_pos[:, 0] += retreat_world_x_offset_m
    retreat_palm_pos[:, 1] += retreat_world_y_offset_m
    retreat_palm_pos[:, 2] = retreat_world_z_m
    retreat_palm_pose = _make_pose(retreat_palm_pos, default_palm_rot)

    q_robot[:10] = solve_ik(
        robot_urdf_path,
        q_robot[:10],
        palm_pose=retreat_palm_pose,
        base_pose=None,
        robot_initial_pose=robot_initial_pose,
        num_attempts=1,  # retract must continue smoothly from the blocking pose; the random-
        # restart fallback would otherwise flip the arm ~180 deg to a different IK branch.
    )[0]
    _set_gripper(q_robot, GRIPPER_OPEN_WIDTH)

    _append_state(
        robot_traj,
        door_traj,
        key_idx_in_key_indices,
        q_robot,
        q_door,
        mark_keyframe=True,
    )

    # -------------------------
    # Step 7: Push the panel open with the arm while keeping the base still
    # -------------------------
    # Push contact anchored at the panel CENTER (get_board_pos) then shifted toward the FREE/OUTER
    # edge for a longer lever arm (lighter push force). At the contact door angle the panel has
    # swung toward the robot, so its outer edge is at +x from the center -- a POSITIVE x offset
    # moves ALONG the panel toward that edge. (The old -0.1 pushed toward the hinge/inner edge.)
    push_contact_x_offset = 0.33
    push_contact_y_offset = 0.25
    # Contact height on the panel: raised back up so the hand holds/pushes the panel HIGHER (the
    # low contact made the arm swing down toward the arx on the way in).
    push_contact_z_offset = 0.22
    contact_board_pos = get_board_pos(
        door_urdf_path,
        door_initial_pose,
        torch.tensor([contact_virtual_door_angle, 0.0], device=device).unsqueeze(0),
    ).to(device)

    # Base stays at the (shifted) door-blocking pose from step 6 -- base_pose=None keeps it put.
    # --- Non-key approach: move outward (extra +y) before pushing in ---
    palm_target_pos = contact_board_pos.clone()
    palm_target_pos[:, 0] += push_contact_x_offset
    palm_target_pos[:, 1] += push_contact_y_offset
    palm_target_pos[:, 2] += push_contact_z_offset
    palm_target_pose = _make_pose(palm_target_pos, push_palm_rot)

    q_robot[:10] = solve_ik(
        robot_urdf_path,
        q_robot[:10],
        palm_pose=palm_target_pose,
        base_pose=None,
        robot_initial_pose=robot_initial_pose,
    )[0]
    _set_gripper(q_robot, GRIPPER_OPEN_WIDTH)

    _append_state(
        robot_traj,
        door_traj,
        key_idx_in_key_indices,
        q_robot,
        q_door,
        mark_keyframe=False,
    )

    # --- Push contact (keyframe) ---
    palm_target_pos = contact_board_pos.clone()
    palm_target_pos[:, 0] += push_contact_x_offset
    palm_target_pos[:, 1] += push_contact_y_offset
    palm_target_pos[:, 2] += push_contact_z_offset
    palm_target_pose = _make_pose(palm_target_pos, push_palm_rot)

    q_robot[:10] = solve_ik(
        robot_urdf_path,
        q_robot[:10],
        palm_pose=palm_target_pose,
        base_pose=None,
        robot_initial_pose=robot_initial_pose,
    )[0]
    _set_gripper(q_robot, GRIPPER_OPEN_WIDTH)

    _append_state(
        robot_traj,
        door_traj,
        key_idx_in_key_indices,
        q_robot,
        q_door,
        mark_keyframe=True,
    )

    q_door = torch.tensor([push_door_open_angle, 0.0], device=device)
    board_pos = get_board_pos(
        door_urdf_path,
        door_initial_pose,
        q_door.unsqueeze(0),
    ).to(device)

    palm_target_pos = board_pos.clone()
    # Apply the forward (x) offset plus a SMALL lateral (y) offset so the palm stays just off
    # the panel face at full-open instead of penetrating it (a large y would float it off).
    push_open_y_offset = 0.1
    palm_target_pos[:, 0] += push_contact_x_offset
    palm_target_pos[:, 1] += push_open_y_offset
    palm_target_pos[:, 2] += push_contact_z_offset
    palm_target_pose = _make_pose(palm_target_pos, push_palm_rot)

    q_robot[:10] = solve_ik(
        robot_urdf_path,
        q_robot[:10],
        palm_pose=palm_target_pose,
        base_pose=None,
        robot_initial_pose=robot_initial_pose,
    )[0]
    _set_gripper(q_robot, GRIPPER_OPEN_WIDTH)

    _append_state(
        robot_traj,
        door_traj,
        key_idx_in_key_indices,
        q_robot,
        q_door,
        mark_keyframe=True,
    )

    # -------------------------
    # Step 8: Back up, turn, cross, and release the panel
    # -------------------------
    _traverse_after_panel_push(
        robot_urdf_path, robot_initial_pose, robot_traj, door_traj,
        key_idx_in_key_indices, q_robot, q_door, base_target_pos,
        palm_target_pose, robot_initial_yaw.item() + tilt_base_yaw,
        robot_initial_yaw.item(), 0.10, franka_default_q, device,
    )

    return robot_traj, door_traj, key_idx_in_key_indices


def _grasp_orientation_from_baseline(door_initial_pose, robot_initial_pose, sample_wxyz, device, extra_left_tilt_deg=0.0):
    # Measured panda_hand orientation in the door frame, successful baseline env 7.
    relative = torch.tensor([sample_wxyz], dtype=door_initial_pose.dtype, device=device)
    relative = relative / torch.linalg.vector_norm(relative, dim=-1, keepdim=True)
    world = quat_mul(door_initial_pose[:, 3:].to(device), relative)
    # Tilt downward fingertips toward world -y (robot left); the unlatch target
    # adds a small extra tilt that is interpolated progressively during pressing.
    world = quat_mul(get_rotation_quat(-math.radians(7.0 + extra_left_tilt_deg), 0.0, math.radians(-10.0), device), world)
    root = robot_initial_pose[:, 3:].to(device)
    desired_base = quat_mul(quat_inv(root), world)
    # solve_ik passes its wxyz base-frame tensor directly to scipy, which reads xyzw.
    # Encode the physical target accordingly without changing other planner stages.
    encoded_base = desired_base[:, [1, 2, 3, 0]]
    return quat_mul(root, encoded_base)


def _door_joint_axis_world(door_urdf_path, door_initial_pose, device, joint_name):
    # Transform the URDF joint axis at the closed pose into world coordinates.
    from yourdfpy import URDF
    door = URDF.load(door_urdf_path, load_meshes=False)
    joint = door.joint_map[joint_name]
    link_transform = door.get_transform(joint.child)
    axis_door = link_transform[:3, :3] @ joint.axis
    axis_door = torch.as_tensor(axis_door, dtype=door_initial_pose.dtype, device=device).reshape(1, 3)
    axis_world = quat_apply(door_initial_pose[:, 3:].to(device), axis_door)
    return axis_world / torch.linalg.vector_norm(axis_world, dim=-1, keepdim=True)


def _handle_axis_world(door_urdf_path, door_initial_pose, device):
    return _door_joint_axis_world(door_urdf_path, door_initial_pose, device, "joint_2")


def _rotate_encoded_hand_about_world_axis(encoded_hand, robot_initial_pose, axis_world, angle):
    # Decode the solver convention, rotate in world, then encode again.
    root = robot_initial_pose[:, 3:].to(encoded_hand.device)
    encoded_base = quat_mul(quat_inv(root), encoded_hand)
    physical_base = encoded_base[:, [3, 0, 1, 2]]
    physical_world = quat_mul(root, physical_base)
    half = 0.5 * angle
    axis_quat = torch.cat((torch.full_like(axis_world[:, :1], math.cos(half)), axis_world * math.sin(half)), dim=-1)
    rotated_world = quat_mul(axis_quat, physical_world)
    rotated_base = quat_mul(quat_inv(root), rotated_world)
    return quat_mul(root, rotated_base[:, [1, 2, 3, 0]])


def _grasp_slerp(a, b, fraction):
    a = a / torch.linalg.vector_norm(a, dim=-1, keepdim=True)
    b = b / torch.linalg.vector_norm(b, dim=-1, keepdim=True)
    dot = (a * b).sum(dim=-1, keepdim=True)
    b = torch.where(dot < 0, -b, b)
    dot = dot.abs().clamp(max=1.0)
    angle = torch.acos(dot)
    denom = torch.sin(angle)
    linear = (1.0 - fraction) * a + fraction * b
    spherical = (torch.sin((1.0 - fraction) * angle) * a + torch.sin(fraction * angle) * b) / denom.clamp(min=1e-7)
    result = torch.where(denom < 1e-6, linear, spherical)
    return result / torch.linalg.vector_norm(result, dim=-1, keepdim=True)


def state_machine_offline_left_pull_door(
    robot_urdf_path,
    door_urdf_path,
    robot_initial_pose,   # (1, 7) world
    door_initial_pose,    # (1, 7) world
    robot_initial_q,      # (ndof,)
    door_initial_q,       # (2,) [board, hinge]
    device="cpu",
    moving_yaw_reset=True,
):
    """
    Offline planner for a left-side handle, pull-type door.

    This is intentionally separate from the right-door function so all left-door
    tuning stays local and obvious.
    """
    q_robot, q_door, robot_traj, door_traj, key_idx_in_key_indices = _init_planner_state(
        robot_initial_q, door_initial_q
    )

    franka_default_q = torch.tensor(
        [FRANKA_DEFAULT_JOINT_POS[name] for name in FRANKA_JOINT_NAMES],
        device=device,
    )

    base_target_rot = robot_initial_pose[:, 3:].to(device).clone()
    # Keep the top-down palm yaw unchanged from approach through unlatching and pulling.
    pull_palm_yaw = -0.8 * math.pi
    pregrasp_palm_rot = _grasp_orientation_from_baseline(door_initial_pose, robot_initial_pose, [-0.01728306, 0.58168034, 0.80792346, 0.09278449], device)
    grasp_palm_rot = _grasp_orientation_from_baseline(door_initial_pose, robot_initial_pose, [0.00362654, 0.38897116, 0.91640263, 0.09431073], device)
    default_palm_rot = pregrasp_palm_rot

    # Guarantee the very first keyframe starts from a fully open gripper, regardless of whatever
    # gripper value the caller's robot_initial_q happened to carry -- staged closing below should
    # never put the reference into an already-grasping start state.
    _set_gripper(q_robot, GRIPPER_OPEN_WIDTH)
    robot_traj[0] = q_robot.clone()
    key_idx_in_key_indices.append(0)

    # -------------------------
    # Step 1: Pregrasp
    # -------------------------
    handle_pos = get_hinge_pos(
        door_urdf_path,
        door_initial_pose,
        q_door.unsqueeze(0),
    ).to(device)

    # Unified with the push-left planner so pregrasp/grasp base + palm offsets match
    # (keeps the base off the side wall, like the push planner).
    # Base standoff kept at the same distance as the right-door planner.
    # Base stands 5 cm further BACK from the door (0.67 -> 0.72; +x is away from the panel, the
    # robot faces -x). Shared by pregrasp, grasp AND unlatch -- Steps 2 and 3 reuse this same
    # base_target_pose -- so this one value backs the whole approach off. Palm offsets below
    # are measured from the handle.
    pregrasp_base_x_offset = 0.72
    # Pulled 5cm back off the +y side so the left door pregrasp doesn't reach so far right.
    pregrasp_base_y_offset = 0.25
    # With the top-down yaw, approach closer to the panel and above the handle.
    pregrasp_palm_x_offset = 0.145
    pregrasp_palm_y_offset = 0.175
    pregrasp_palm_z_offset = 0.21

    base_target_pos = handle_pos.clone()
    base_target_pos[:, 0] += pregrasp_base_x_offset
    base_target_pos[:, 1] += pregrasp_base_y_offset
    # Tilt the base toward the handle during pregrasp so the arx/x5 camera keeps it in view.
    pregrasp_base_tilt_yaw = 0.3
    _, _, _base_yaw = euler_xyz_from_quat(base_target_rot)
    pregrasp_tilt_base_rot = get_rotation_quat(0.0, 0.0, _base_yaw.item() + pregrasp_base_tilt_yaw, device)
    base_target_pose = _make_pose(base_target_pos, pregrasp_tilt_base_rot)

    palm_target_pos = handle_pos.clone()
    palm_target_pos[:, 0] += pregrasp_palm_x_offset
    palm_target_pos[:, 1] += pregrasp_palm_y_offset
    palm_target_pos[:, 2] += pregrasp_palm_z_offset
    palm_target_pose = _make_pose(palm_target_pos, default_palm_rot)

    q_robot[:10] = solve_ik(
        robot_urdf_path,
        q_robot[:10],
        palm_pose=palm_target_pose,
        base_pose=base_target_pose,
        robot_initial_pose=robot_initial_pose,
        reference_joint_pos=LEFT_PULL_IK_ANCHOR_JOINT_POS,
    )[0]
    

    _append_state(
        robot_traj,
        door_traj,
        key_idx_in_key_indices,
        q_robot,
        q_door,
        mark_keyframe=True,
    )

    # -------------------------
    # Step 2: Move to grasp
    # -------------------------
    # Left-handle door: nudge grasp EE ~2.5 cm RIGHT (+y, toward door center) and ~1.5 cm FORWARD
    # (-x, toward the handle/door). Robot faces -x, so right=+y / left=-y / forward=-x.
    # Palm<->door x gap kept at 0.035, matching the right-door planner so left/right grasp the
    # same distance out from the panel.
    # Move the grasp palm 1 cm farther forward toward the handle.
    grasp_palm_x_offset = 0.010
    # World -y is the robot's left. Keep this shift through unlatching and
    # the pull sweep so the fingers stay farther inside the handle.
    handle_grasp_left_shift = 0.019
    grasp_palm_y_offset = 0.040 - handle_grasp_left_shift
    grasp_palm_z_offset = 0.03

    palm_target_pos = handle_pos.clone()
    palm_target_pos[:, 0] += grasp_palm_x_offset
    palm_target_pos[:, 1] += grasp_palm_y_offset
    palm_target_pos[:, 2] += grasp_palm_z_offset
    palm_target_pose = _make_pose(palm_target_pos, grasp_palm_rot)

    q_robot[:10] = solve_ik(
        robot_urdf_path,
        q_robot[:10],
        palm_pose=palm_target_pose,
        base_pose=base_target_pose,
        robot_initial_pose=robot_initial_pose,
        reference_joint_pos=LEFT_PULL_IK_ANCHOR_JOINT_POS,
    )[0]
    # Keep the fingers fully open throughout this pull reference.
    _set_gripper(q_robot, GRIPPER_OPEN_WIDTH)

    _append_state(
        robot_traj,
        door_traj,
        key_idx_in_key_indices,
        q_robot,
        q_door,
        mark_keyframe=True,
    )

    # -------------------------
    # Step 3: Rotate hinge (unlatch)
    # -------------------------
    # Start returning toward the initial heading while rotating the handle.
    # Complete half the yaw reset here and the remainder during the pull.
    base_target_pose = _make_pose(base_target_pos, pregrasp_tilt_base_rot)
    # Press this asset's own mechanical stop, not a shared angle: the unlatch threshold in sim is
    # sampled below this URDF limit by the configured stop-to-threshold gap.
    unlatch_hinge_angle = _read_handle_hard_stop_rad(door_urdf_path)
    handle_axis_world = _handle_axis_world(door_urdf_path, door_initial_pose, device)
    gripper_press_rotation = math.radians(20.0)
    unlatch_palm_rot = _rotate_encoded_hand_about_world_axis(grasp_palm_rot, robot_initial_pose, handle_axis_world, gripper_press_rotation)
    # The base straightens during unlatching, which otherwise makes the solved
    # hand drift about 5 mm left. Offset the target right to hold the actual
    # lateral hand position from grasp through the handle press.
    unlatch_palm_y_delta = 0.005
    unlatch_palm_z_delta = -0.03  # reduce downward translation while rotating the handle

    # Orientation shared with the pull sweep below: yaw fixed, roll held at the pull sweep's own
    # starting value (so this step ends exactly where Step 4 begins), and pitch tracks the HANDLE
    # joint angle itself (0 at neutral -> 0.85 rad at the press hard-stop) instead of jumping
    # straight to one fixed final orientation. The pull loop reuses this same
    # handle_pitch_gain * handle_angle formula during its hinge-release stage, so the press and
    # the release are two continuous halves of the same motion instead of independently-tuned
    # endpoints with a pop between them.
    pull_rot_roll_base = math.pi / 2
    pull_rot_roll_per_theta = 0.9
    pull_theta_start = 0.30
    handle_pitch_gain = 0.85 / unlatch_hinge_angle
    unlatch_roll = pull_rot_roll_base + pull_rot_roll_per_theta * pull_theta_start

    unlatch_base_pose = palm_target_pose.clone()
    unlatch_steps = 6
    for unlatch_step in range(1, unlatch_steps + 1):
        frac = unlatch_step / unlatch_steps
        handle_angle = frac * unlatch_hinge_angle
        q_door = torch.tensor([0.0, handle_angle], device=device)
        unlatch_base_yaw = _base_yaw.item() + pregrasp_base_tilt_yaw * (1.0 - 0.5 * frac)
        base_target_pose = _make_pose(base_target_pos, get_rotation_quat(0.0, 0.0, unlatch_base_yaw, device))

        palm_target_pose = unlatch_base_pose.clone()
        palm_target_pose[:, 1] += frac * unlatch_palm_y_delta
        palm_target_pose[:, 2] += frac * unlatch_palm_z_delta
        palm_target_pose[:, 3:] = _rotate_encoded_hand_about_world_axis(grasp_palm_rot, robot_initial_pose, handle_axis_world, gripper_press_rotation * frac)

        q_robot[:10] = solve_ik(
            robot_urdf_path,
            q_robot[:10],
            palm_pose=palm_target_pose,
            base_pose=base_target_pose,
            robot_initial_pose=robot_initial_pose,
            reference_joint_pos=LEFT_PULL_IK_ANCHOR_JOINT_POS,
            num_attempts=1,  # loop body: continuity, no random-restart branch jumps
        )[0]

        _append_state(
            robot_traj,
            door_traj,
            key_idx_in_key_indices,
            q_robot,
            q_door,
            mark_keyframe=(unlatch_step == unlatch_steps),
        )

    # -------------------------
    # Step 4: Pull door open
    # -------------------------
    pull_theta_stop = 1.20
    pull_theta_step = 0.08

    # Handle-relative base standoff during the pull sweep; reduced by 5 cm
    # so the base retreats less as the panel opens toward the robot.
    pull_base_x_offset = 0.70
    # Move the base 5 cm left across the pull so the door edge stays visible.
    # World -y is left for the robot's nominal -x-facing heading.
    pull_base_y_offset = base_target_pos[:, 1].clone()
    pull_base_left_shift_m = 0.10

    # Held flat while the panel is not yet confidently open (0.3 rad -- matches pull_theta_start, well
    # past the door_closed_range=0.05 rad relock boundary), then released QUICKLY rather than dragged
    # out across the rest of the sweep. Same values as the right-door planner: the never-closing
    # gripper has no reason to keep pressing once the panel is swinging on its own, and doing so was
    # the main slip-risk driver.
    pull_hinge_hold_until_theta = 0.3  # was 0.15, temp update
    pull_hinge_release_by_theta = 0.5  # was pull_theta_stop (1.25), temp update

    pull_palm_x_offset_closed = 0.055
    pull_palm_y_offset_closed = 0.03
    pull_palm_z_offset = 0.05
    # The rotated handle-relative offset otherwise puts the first pull target
    # about 2.5 cm right of the unlatch target. Carry the hand farther left
    # through the sweep without changing its position at grasp.
    pull_palm_world_left_shift = handle_grasp_left_shift + 0.025

    # Roll tracks theta (restored from pre-session baseline, pull_rot_roll_base/per_theta defined
    # above near Step 3) so the wrist keeps rotating WITH the handle/panel as the sweep progresses.
    # Pitch tracks the handle joint angle via the same handle_pitch_gain used in Step 3 -- held at
    # 0.85 while the hinge hold keeps the handle pressed, then ramping back to 0 exactly as the
    # handle springs back (pull_hinge_hold_until_theta -> pull_hinge_release_by_theta below),
    # continuous with Step 3's ramp-up instead of holding pitch=0 through the whole sweep. Yaw
    # fixed at pull_palm_yaw, shared with approach and Step 3.

    # Include the exact final angle even when the span is not a multiple of
    # the nominal angular increment.
    pull_theta_steps = round((pull_theta_stop - pull_theta_start) / pull_theta_step) + 1
    theta_values = torch.linspace(
        pull_theta_start, pull_theta_stop, pull_theta_steps, device=device,
    )

    # Retract active perception arms to safe range

    for pull_step, theta in enumerate(theta_values):
        handle_angle = _pull_hinge_angle(
            theta.item(),
            unlatch_hinge_angle,
            pull_hinge_hold_until_theta,
            pull_hinge_release_by_theta,
        )
        q_door = torch.tensor([theta.item(), handle_angle], device=device)

        handle_pos = get_hinge_pos(
            door_urdf_path,
            door_initial_pose,
            q_door.unsqueeze(0),
        ).to(device)

        base_target_pos = handle_pos.clone()
        base_target_pos[:, 0] += pull_base_x_offset
        pull_progress = (theta.item() - pull_theta_start) / (pull_theta_stop - pull_theta_start)
        base_target_pos[:, 1] = pull_base_y_offset - pull_base_left_shift_m * pull_progress
        # Continue the half-completed reset smoothly as the panel opens.
        yaw_restore = max(0.0, min(1.0, (theta.item() - pull_theta_start) / 0.30))
        pull_base_yaw = _base_yaw.item() + 0.5 * pregrasp_base_tilt_yaw * (1.0 - yaw_restore)
        base_target_pose = _make_pose(
            base_target_pos,
            get_rotation_quat(0.0, 0.0, pull_base_yaw, device),
        )

        palm_dx, palm_dy = _rotate_xy_counterclockwise(
            pull_palm_x_offset_closed,
            pull_palm_y_offset_closed,
            theta,
        )

        palm_target_pos = handle_pos.clone()
        palm_target_pos[:, 0] += palm_dx
        palm_target_pos[:, 1] += palm_dy - pull_palm_world_left_shift
        palm_target_pos[:, 2] += pull_palm_z_offset

        palm_target_rot = get_rotation_quat(
            pull_rot_roll_base + pull_rot_roll_per_theta * theta.item(),
            handle_pitch_gain * handle_angle,
            pull_palm_yaw,
            device,
        )
        # Blend from the measured unlatch pose into the existing pull orientation.
        palm_target_rot = _grasp_slerp(unlatch_palm_rot, palm_target_rot, max(0.0, min(1.0, (theta.item() - pull_theta_start) / 0.20)))
        palm_target_pose = _make_pose(palm_target_pos, palm_target_rot)

        ik_seed = q_robot[:10]
        ik_kwargs = {
            "reference_joint_pos": LEFT_PULL_IK_ANCHOR_JOINT_POS,
            "num_attempts": 1,
        }
        if pull_step == 0:
            # Deliberately re-anchor the first pull solve. Continuity starts after this waypoint,
            # so the arm is not forced to drag the unlatch joint posture into the pull branch.
            ik_seed = _seed_ik_from_anchor(q_robot, LEFT_PULL_IK_ANCHOR_JOINT_POS)[:10]
            ik_kwargs["num_attempts"] = 8

        q_robot[:10] = solve_ik(
            robot_urdf_path,
            ik_seed,
            palm_pose=palm_target_pose,
            base_pose=base_target_pose,
            robot_initial_pose=robot_initial_pose,
            **ik_kwargs,
        )[0]

        _append_state(
            robot_traj,
            door_traj,
            key_idx_in_key_indices,
            q_robot,
            q_door,
            mark_keyframe=False,
        )

    key_idx_in_key_indices.append(len(robot_traj) - 1)

    # -------------------------
    # Step 5: Move to the blocking base pose while releasing the hinge
    # -------------------------
    _, _, robot_initial_yaw = euler_xyz_from_quat(base_target_rot)

    # Move the blocking waypoint 7 cm farther forward; IK may leave a small
    # residual difference in the achieved pose.
    release_base_x_delta_1 = -0.471  # near the 1.20-rad panel without crossing its collision box
    release_base_y = -0.15
    release_palm_clearance_x_offset_m = 0.12
    release_palm_clearance_y_offset_m = 0.04
    release_palm_clearance_z_m = 1.10
    release_palm_y_delta_during_turn_m = 0.05
    release_palm_x_delta_after_turn_m = 0.13
    release_palm_y_delta_after_turn_m = 0.0
    release_base_x_delta_2 = 0.0
    release_door_open_angle = 1.20

    # Once the panel is open, turn right to block it while the base advances.
    tilt_base_yaw = -math.radians(60.0)  # pull-door blocking yaw
    tilted_base_rot = get_rotation_quat(
        0.0,
        0.0,
        robot_initial_yaw.item() + tilt_base_yaw,
        device,
    )
    push_palm_rot = get_rotation_quat(0, 0, math.pi, device)
    # Tunable retreat offsets (metres, world axes from the released palm pose).
    # After the base blocks the door, arc behind and to the right of the panel,
    # then recover some forward reach while sweeping left.
    release_to_clearance_x_offset_m = 0.06
    release_to_clearance_y_offset_m = 0.04
    clearance_world_z_m = 1.20
    release_to_retreat_x_offset_m = 0.25
    # Keep the same world lateral position as the preceding clearance waypoint.
    release_to_retreat_y_offset_m = release_to_clearance_y_offset_m
    retreat_world_z_m = 1.20
    retreat_to_forward_left_x_offset_m = -0.05
    retreat_to_forward_left_y_offset_m = -0.524
    contact_virtual_door_angle = release_door_open_angle
    push_door_open_angle = 1.5

    # Keep holding the handle as the base moves into the blocking pose.
    base_target_pos[:, 0] += release_base_x_delta_1
    base_target_pos[:, 1] = release_base_y
    base_target_pose = _make_pose(base_target_pos, tilted_base_rot)

    q_robot[:10] = solve_ik(
        robot_urdf_path,
        q_robot[:10],
        palm_pose=palm_target_pose,
        base_pose=base_target_pose,
        robot_initial_pose=robot_initial_pose,
        reference_joint_pos=LEFT_PULL_IK_ANCHOR_JOINT_POS,
    )[0]

    _append_state(
        robot_traj,
        door_traj,
        key_idx_in_key_indices,
        q_robot,
        q_door,
        mark_keyframe=True,
    )

    # The base now supports the open panel; release and clear the hand.
    _set_gripper(q_robot, GRIPPER_OPEN_WIDTH)
    _append_state(robot_traj, door_traj, key_idx_in_key_indices, q_robot, q_door,
                  mark_keyframe=True)
    palm_target_pose = palm_target_pose.clone()
    palm_target_pose[:, 0] += release_palm_clearance_x_offset_m
    palm_target_pose[:, 1] += release_palm_clearance_y_offset_m + release_palm_y_delta_during_turn_m
    palm_target_pose[:, 2] = release_palm_clearance_z_m
    q_robot[:10] = solve_ik(
        robot_urdf_path, q_robot[:10], palm_pose=palm_target_pose,
        base_pose=None, robot_initial_pose=robot_initial_pose,
        reference_joint_pos=LEFT_PULL_IK_ANCHOR_JOINT_POS, num_attempts=1,
    )[0]
    _append_state(robot_traj, door_traj, key_idx_in_key_indices, q_robot, q_door,
                  mark_keyframe=True)

    palm_target_pose[:, 0] += release_palm_x_delta_after_turn_m
    palm_target_pose[:, 1] += release_palm_y_delta_after_turn_m
    palm_target_pose[:, 3:] = default_palm_rot

    base_target_pos[:, 0] += release_base_x_delta_2
    base_target_pos[:, 1] = release_base_y
    base_target_pose = _make_pose(base_target_pos, tilted_base_rot)

    q_robot[:10] = solve_ik(
        robot_urdf_path,
        q_robot[:10],
        palm_pose=palm_target_pose,
        base_pose=base_target_pose,
        robot_initial_pose=robot_initial_pose,
        reference_joint_pos=LEFT_PULL_IK_ANCHOR_JOINT_POS,
    )[0]

    _set_gripper(q_robot, GRIPPER_OPEN_WIDTH)
    q_door = torch.tensor([release_door_open_angle, 0.0], device=device)

    _append_state(
        robot_traj,
        door_traj,
        key_idx_in_key_indices,
        q_robot,
        q_door,
        mark_keyframe=True,
    )

    # -------------------------
    # Step 6: Clear the free edge, move to the panel's front side, then advance
    # -------------------------
    back_clearance_pos = palm_target_pose[:, :3].clone()
    back_clearance_pos[:, 0] += release_to_clearance_x_offset_m
    back_clearance_pos[:, 1] += release_to_clearance_y_offset_m
    back_clearance_pos[:, 2] = clearance_world_z_m
    back_clearance_pose = _make_pose(back_clearance_pos, default_palm_rot)
    q_robot[:10] = solve_ik(
        robot_urdf_path,
        q_robot[:10],
        palm_pose=back_clearance_pose,
        base_pose=None,
        robot_initial_pose=robot_initial_pose,
        reference_joint_pos=LEFT_PULL_IK_ANCHOR_JOINT_POS,
        num_attempts=1,
    )[0]
    _set_gripper(q_robot, GRIPPER_OPEN_WIDTH)
    _append_state(
        robot_traj, door_traj, key_idx_in_key_indices, q_robot, q_door,
        mark_keyframe=False,
    )

    # Cross laterally only after the hand has cleared the panel's free edge.
    retreat_palm_pos = palm_target_pose[:, :3].clone()
    retreat_palm_pos[:, 0] += release_to_retreat_x_offset_m
    retreat_palm_pos[:, 1] += release_to_retreat_y_offset_m
    retreat_palm_pos[:, 2] = retreat_world_z_m
    retreat_palm_pose = _make_pose(retreat_palm_pos, default_palm_rot)

    q_robot[:10] = solve_ik(
        robot_urdf_path,
        q_robot[:10],
        palm_pose=retreat_palm_pose,
        base_pose=None,
        robot_initial_pose=robot_initial_pose,
        reference_joint_pos=LEFT_PULL_IK_ANCHOR_JOINT_POS,
        num_attempts=1,  # retract must continue smoothly from the blocking pose; the random-
        # restart fallback would otherwise flip the arm ~180 deg to a different IK branch.
    )[0]
    _set_gripper(q_robot, GRIPPER_OPEN_WIDTH)
    # retreat_arm_q = q_robot[3:10].clone()

    _append_state(
        robot_traj,
        door_traj,
        key_idx_in_key_indices,
        q_robot,
        q_door,
        mark_keyframe=True,
    )

    # Continue from the retreat with the base fixed and the same wrist orientation.
    forward_left_palm_pos = retreat_palm_pos.clone()
    forward_left_palm_pos[:, 0] += retreat_to_forward_left_x_offset_m
    forward_left_palm_pos[:, 1] += retreat_to_forward_left_y_offset_m
    forward_left_palm_pose = _make_pose(forward_left_palm_pos, default_palm_rot)
    q_robot[:10] = solve_ik(
        robot_urdf_path,
        q_robot[:10],
        palm_pose=forward_left_palm_pose,
        base_pose=None,
        robot_initial_pose=robot_initial_pose,
        reference_joint_pos=LEFT_PULL_IK_ANCHOR_JOINT_POS,
        num_attempts=1,
    )[0]
    _set_gripper(q_robot, GRIPPER_OPEN_WIDTH)
    _append_state(
        robot_traj,
        door_traj,
        key_idx_in_key_indices,
        q_robot,
        q_door,
        # Finish the lateral sweep before the separate panel approach.
        mark_keyframe=True,
    )

    # -------------------------
    # Step 7: Push the panel open with the arm while keeping the base still
    # -------------------------
    # Target the point directly above the handle, without using the panel center.
    contact_board_pos = get_hinge_pos(
        door_urdf_path,
        door_initial_pose,
        torch.tensor([contact_virtual_door_angle, 0.0], device=device).unsqueeze(0),
    ).to(device)
    contact_board_pos[:, 2] += 0.18
    # The palm must sit outside the panel while the fingers reach its face.
    # Keep the handle-anchored height and lateral location, but move the palm
    # outward along the near-face normal if it is less than 12 cm off the panel.
    panel_points = sample_pointcloud_from_link_name(
        door_urdf_path,
        torch.tensor([contact_virtual_door_angle, 0.0], device=device).unsqueeze(0),
        "link_1",
        device="cpu",
    )
    panel_points = (
        quat_apply(door_initial_pose[:, 3:].cpu(), panel_points)
        + door_initial_pose[:, :3].cpu()
    ).squeeze(0).to(device)
    panel_center = panel_points.mean(dim=0)
    centered_panel = panel_points - panel_center
    _, panel_axes = torch.linalg.eigh(centered_panel.T @ centered_panel / len(panel_points))
    panel_normal_xy = panel_axes[:2, 0]
    panel_normal_xy = panel_normal_xy / panel_normal_xy.norm().clamp_min(1e-6)
    # The handle origin does not identify the face reached by the arm. Use the
    # preceding approach waypoint to keep the palm on that same side.
    approach_distance = torch.dot(
        forward_left_palm_pos[0, :2] - panel_center[:2], panel_normal_xy
    )
    face_side = torch.where(approach_distance >= 0, 1.0, -1.0)
    contact_distance = torch.dot(contact_board_pos[0, :2] - panel_center[:2], panel_normal_xy)
    contact_board_pos[:, :2] += (
        face_side * 0.12 - contact_distance
    ) * panel_normal_xy

    palm_target_pos = contact_board_pos.clone()
    palm_target_pose = _make_pose(palm_target_pos, push_palm_rot)

    q_robot[:10] = solve_ik(
        robot_urdf_path,
        q_robot[:10],
        palm_pose=palm_target_pose,
        base_pose=None,
        robot_initial_pose=robot_initial_pose,
        reference_joint_pos=LEFT_PULL_IK_ANCHOR_JOINT_POS,
    )[0]
    _set_gripper(q_robot, GRIPPER_OPEN_WIDTH)

    _append_state(
        robot_traj,
        door_traj,
        key_idx_in_key_indices,
        q_robot,
        q_door,
        mark_keyframe=True,
    )

    q_door = torch.tensor([push_door_open_angle, 0.0], device=device)
    board_pos = get_board_pos(
        door_urdf_path,
        door_initial_pose,
        q_door.unsqueeze(0),
    ).to(device)
    contact_board_center = get_board_pos(
        door_urdf_path,
        door_initial_pose,
        torch.tensor([contact_virtual_door_angle, 0.0], device=device).unsqueeze(0),
    ).to(device)
    # Carry the same point on the rigid panel through its remaining rotation.
    # Reapplying a world-frame offset at the new angle walks the palm to the edge.
    contact_relative = contact_board_pos - contact_board_center
    door_delta = push_door_open_angle - contact_virtual_door_angle
    palm_target_pos = board_pos + contact_relative
    palm_target_pos[:, 0] = board_pos[:, 0] + (
        math.cos(door_delta) * contact_relative[:, 0]
        - math.sin(door_delta) * contact_relative[:, 1]
    )
    palm_target_pos[:, 1] = board_pos[:, 1] + (
        math.sin(door_delta) * contact_relative[:, 0]
        + math.cos(door_delta) * contact_relative[:, 1]
    )
    palm_target_pose = _make_pose(palm_target_pos, push_palm_rot)

    q_robot[:10] = solve_ik(
        robot_urdf_path,
        q_robot[:10],
        palm_pose=palm_target_pose,
        base_pose=None,
        robot_initial_pose=robot_initial_pose,
        reference_joint_pos=LEFT_PULL_IK_ANCHOR_JOINT_POS,
    )[0]
    _set_gripper(q_robot, GRIPPER_OPEN_WIDTH)

    _append_state(
        robot_traj,
        door_traj,
        key_idx_in_key_indices,
        q_robot,
        q_door,
        mark_keyframe=True,
    )

    # -------------------------
    # Step 8: Back up, turn, cross, and release the panel
    # -------------------------
    _traverse_after_panel_push(
        robot_urdf_path, robot_initial_pose, robot_traj, door_traj,
        key_idx_in_key_indices, q_robot, q_door, base_target_pos,
        palm_target_pose, robot_initial_yaw.item() + tilt_base_yaw,
        robot_initial_yaw.item(), -0.05, franka_default_q, device,
        reference_joint_pos=LEFT_PULL_IK_ANCHOR_JOINT_POS,
        palm_slide_distance=0.25,
        moving_yaw_reset=moving_yaw_reset,
        crossing_distance=0.50,
        door_angle_at_yaw_reset=0.75,
        backup_distance=0.320,
        backup_left_distance=0.04,
        arm_reset_during_crossing=True,
    )

    return robot_traj, door_traj, key_idx_in_key_indices


def state_machine_offline_pull_door(
    robot_urdf_path,
    door_urdf_path,
    robot_initial_pose,   # (1, 7) world
    door_initial_pose,    # (1, 7) world
    robot_initial_q,      # (ndof,)
    door_initial_q,       # (2,) [board, hinge]
    *,
    handle_side: HandleSide = "right",
    device="cpu",
    moving_yaw_reset=True,
):
    if handle_side == "right":
        return state_machine_offline_right_pull_door(
            robot_urdf_path,
            door_urdf_path,
            robot_initial_pose,
            door_initial_pose,
            robot_initial_q,
            door_initial_q,
            device=device,
        )
    if handle_side == "left":
        return state_machine_offline_left_pull_door(
            robot_urdf_path,
            door_urdf_path,
            robot_initial_pose,
            door_initial_pose,
            robot_initial_q,
            door_initial_q,
            device=device,
            moving_yaw_reset=moving_yaw_reset,
        )
    raise ValueError(f"Unsupported handle_side '{handle_side}'. Expected 'right' or 'left'.")
