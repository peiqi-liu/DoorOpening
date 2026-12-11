#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."

run="${1:?Usage: train_eureka_update18.sh RUN_NAME ENDPOINT_WEIGHT}"
endpoint_weight="${2:?Set the endpoint weight to 1 or 2}"
python_bin="${EUREKA_PYTHON:-python}"
nproc="${EUREKA_GPUS:-2}"
envs_per_gpu="${EUREKA_ENVS_PER_GPU:-8192}"

export PYTHONPATH="$PWD/source${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1
export ACCEPT_EULA=Y OMNI_KIT_ACCEPT_EULA=YES
export DOOROPENING_PULL_TASK_REWARD=1 DOOROPENING_WANDB_SAVE_CODE=0 WANDB_MODE=online
export DOOROPENING_PULL_PREGRASP_TARGETS="$PWD/analysis/new_setup/eureka_update18/wrist_targets.json"
export DOOROPENING_DISTRIBUTED_RUN_TAG="$run"
export SIM_INIT_DIR="${SIM_INIT_DIR:-/tmp/DoorOpening/$run}" SIM_INIT_WAIT_TIMEOUT="${SIM_INIT_WAIT_TIMEOUT:-3600}"
mkdir -p logs

exec "$python_bin" -m torch.distributed.run --standalone --nproc_per_node="$nproc" scripts/rl_games/train.py \
    --headless --distributed --task DooropeningMulti --num_envs "$envs_per_gpu" \
    --door-families PartNetv5_plus_hardstop_recess_tipoffset_back_base_teleop_ref_20261107_updated \
    --minibatch-size 16384 --max_iterations 30000 --seed 42 --track --wandb-no-config-upload \
    --wandb-project-name dooropening_ereka --wandb-entity peiqiliu --exp-name "$run" --wandb-name "$run" \
    'env.viewer.resolution=[640,360]' env.pull_grasp_patch_weight=4.0 \
    "env.pull_unlatch_endpoint_weight=$endpoint_weight" agent.params.config.save_frequency=100 \
    >"logs/$run.log" 2>&1
