import json
import os
import pickle
from pathlib import Path
import torch

torch.set_num_threads(1)
root = Path("source/DoorOpening/assets/door")
source = root / "PartNetv5_sweep_left3_1440_native_audit"
target = root / "PartNetv5_sweep_left3_1440_cross20"
refs = sorted(source.glob("*/traj.pkl"))
assert len(refs) == 1024

for path in refs:
    door = path.parent.name
    dest = target / door
    meta = json.loads((dest / "variant_meta.json").read_text())
    rotation = torch.tensor(meta["initial_state"]["robot_world_pose"]["rot"])
    assert torch.allclose(rotation.abs(), torch.tensor([0., 0., 0., 1.]), atol=1e-6), door
    with path.open("rb") as f:
        ref = pickle.load(f)
    q, bodies = ref["robot_joint_pos_traj"], ref["robot_body_pos_traj"]
    twist = ref["robot_body_pos_twist"]
    assert len(q) == len(bodies) == len(twist) == len(ref["door_traj"]) == 1440, door
    start = int(ref["key_indices"][-2])
    assert 0 < start < 1438 and q[-1, 0] > q[start, 0], door
    assert torch.allclose((q[:, 0] + bodies[:, 0, 0]), (q[0, 0] + bodies[0, 0, 0]).expand(1440), atol=2e-5), door
    final_x = bodies[-1, 0, 0].item()
    progress = torch.linspace(0, 1, len(q)-start, dtype=q.dtype)
    shift = .20 * progress.square() * (3 - 2 * progress)
    q[start:, 0] += shift
    bodies[start:, :, 0] -= shift[:, None]
    twist[start:-1, :, 0] = bodies[start+1:, :, 0] - bodies[start:-1, :, 0]
    twist[-1, :, 0] = twist[-2, :, 0]
    assert abs(bodies[-1, 0, 0].item() - final_x + .20) < 1e-5, door
    assert all(torch.isfinite(t).all() for t in (q, bodies, twist)), door
    tmp = dest / "traj.pkl.next"
    with tmp.open("wb") as f:
        pickle.dump(ref, f)
    os.replace(tmp, dest / "traj.pkl")

print("Verified 1,024 finite 1,440-frame references: 20 cm extra base travel in the final segment only.", flush=True)
