#!/usr/bin/env bash
set -euo pipefail
repo=/home/peiqi/peiqi/DoorOpening
cd "$repo"
asset=PartNetv5_shortsweep30_tilted
run=teacher_shortsweep30_tilted_tracking_vision5_4096
out=analysis/new_setup/shortsweep_tracking_vision5
py=/home/peiqi/miniconda3/envs/dooropening/bin/python
export PYTHONPATH="$repo:$repo/source:$repo/../IsaacLab/source/isaaclab${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1 DOOROPENING_WANDB_SAVE_CODE=0 DOOROPENING_DISTRIBUTED_RUN_TAG="$run" SIM_INIT_DIR="/tmp/DoorOpening/.sim_init/$run"
test "$(find "source/DoorOpening/assets/door/$asset" -name traj.pkl | wc -l)" -eq 1024
mkdir -p "$SIM_INIT_DIR"
exec "$py" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=2 scripts/rl_games/train_vision5_shortsweep_tracking.py --distributed --headless --video --video_length 900 --video_interval 10000 --task DooropeningMulti --num_envs 2048 --door-families "$asset" --track --wandb-project-name dooropeningv22 --wandb-entity peiqiliu --wandb-no-config-upload --wandb-name "$run" --exp-name "$run" --seed 42 env.robot_key_body_pos_w=4.0 env.robot_key_body_pos_scale=12.0 --max_iterations 30000 > "$out/train.log" 2>&1
