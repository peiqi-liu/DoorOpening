set -e
cd "$1"
session=$2
weight=$3
gpus=$4
py=$5
out=analysis/new_setup/analysis/new_setup/vision5_orientation3_armangle1_trial
mkdir -p "$out"
if tmux has-session -t "=$session" 2>/dev/null; then tmux kill-session -t "=$session"; fi
run=teacher_shortsweep30_vision5_orientation3_armangle1_pos${weight}_$(hostname)_4096
export PYTHONPATH="$PWD:$PWD/source:${PYTHONPATH:-}" PYTHONUNBUFFERED=1 DOOROPENING_WANDB_SAVE_CODE=0 DOOROPENING_DISTRIBUTED_RUN_TAG="$run" SIM_INIT_DIR="/tmp/DoorOpening/.sim_init/$run"
mkdir -p "$SIM_INIT_DIR"
if [[ $gpus == 2 ]]; then
  launcher=("$py" -m torch.distributed.run --standalone --nproc_per_node=2)
  distributed=(--distributed)
else
  launcher=("$py")
  distributed=()
fi
test "$(find source/DoorOpening/assets/door/PartNetv5_shortsweep30_tilted -name traj.pkl | wc -l)" -eq 1024
exec "${launcher[@]}" scripts/rl_games/train_orientation_trial.py "${distributed[@]}" --headless --video --video_length 900 --video_interval 10000 --task DooropeningMulti --num_envs "$((4096/gpus))" --door-families PartNetv5_shortsweep30_tilted --track --wandb-project-name dooropeningv22 --wandb-entity peiqiliu --wandb-no-config-upload --wandb-name "$run" --exp-name "$run" --seed 42 env.robot_key_body_pos_w="${weight}.0" env.robot_key_body_pos_scale=12.0 env.robot_body_quat_w=2.0 env.robot_body_quat_scale=3.0 env.robot_arm_joint_pos_scale=1.0 --max_iterations 30000 > "$out/train.log" 2>&1
