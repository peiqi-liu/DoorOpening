#!/usr/bin/env bash
set -euo pipefail
total=${TEACHER_TOTAL_ENVS:-4096}
q=$((total/WORLD_SIZE))
r=$((total%WORLD_SIZE))
envs=$((q+(RANK<r)))
export DOOROPENING_ASSET_START_INDEX=$(((RANK*q+(RANK<r?RANK:r))%1024))
echo "Rank $RANK/$WORLD_SIZE: $envs environments, asset offset $DOOROPENING_ASSET_START_INDEX"
exec "$TEACHER_PY" analysis/new_setup/teacher_sweep_left3_1440_simple107_alive20_cross20/train.py --distributed --headless --video --video_length 900 --video_interval 10000 --task DooropeningMulti --num_envs "$envs" --minibatch-size "$((envs*12))" --door-families PartNetv5_sweep_left3_1440_cross20 --track --wandb-project-name dooropeningv22 --wandb-entity peiqiliu --wandb-no-config-upload --wandb-name "$DOOROPENING_DISTRIBUTED_RUN_TAG" --exp-name "$DOOROPENING_DISTRIBUTED_RUN_TAG" --seed 42 --max_iterations 3500 env.robot_key_body_pos_w=4.0 env.robot_key_body_pos_scale=12.0 env.robot_body_quat_w=2.0 env.robot_body_quat_scale=6.0 env.alive_bonus=20.0
