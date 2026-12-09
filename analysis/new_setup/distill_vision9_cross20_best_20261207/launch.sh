#!/usr/bin/env bash
set -euo pipefail
cd ~/DoorOpening
p="$PWD/analysis/new_setup/distill_vision9_cross20_best_20261207"
tag=distill_vision9_cross20_best_640_20261207
export PYTHONPATH="$PWD/source:$PWD/../IsaacLab/source/isaaclab:${PYTHONPATH:-}" PYTHONUNBUFFERED=1 DOOROPENING_WANDB_SAVE_CODE=0
export DOOROPENING_DISTRIBUTED_RUN_TAG="$tag" SIM_INIT_DIR="/tmp/DoorOpening/.sim_init/$tag" CUDA_VISIBLE_DEVICES=0,1
date -Is | tee "$p/started_at"
exec /usr/bin/time -o "$p/elapsed.txt" -f 'elapsed=%E exit=%x' "$HOME/miniforge3/envs/DoorOpening/bin/python" -m torch.distributed.run --standalone --nproc-per-node=2   scripts/distillation/run_multi_distillation_cross20_audit_20261207.py   --distributed --headless --task DooropeningMulti --num_envs 320   --door-families PartNetv5_sweep_left3_1440_cross20   --teacher "$p/teacher_best.pth" --teacher_cfg "$p/teacher_agent.yaml"   --max_iterations 235000 --seed 42 --triton-depth --video --video_ranks rank0 --video_length 900 --video_interval 10000   --no-viser-raw --track --wandb-project-name dooropeningv22-distill --wandb-entity peiqiliu --wandb-name "$tag"   env.robot_key_body_pos_w=4.0 env.robot_key_body_pos_scale=12.0 env.robot_body_quat_w=2.0 env.robot_body_quat_scale=6.0 env.alive_bonus=20.0
