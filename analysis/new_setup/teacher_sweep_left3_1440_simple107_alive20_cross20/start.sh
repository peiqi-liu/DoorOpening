#!/usr/bin/env bash
set -euo pipefail
cd ~/DoorOpening
export TEACHER_PY=~/miniforge3/envs/DoorOpening/bin/python
export SIM_INIT_WAIT_TIMEOUT=7200
export DOOROPENING_DISTRIBUTED_RUN_TAG=teacher_sweep_left3_1440_simple107_alive20_cross20_vision9_4096
export SIM_INIT_DIR="/tmp/DoorOpening/.sim_init/$DOOROPENING_DISTRIBUTED_RUN_TAG"
export PYTHONPATH="$PWD:$PWD/source:${PYTHONPATH:-}" PYTHONUNBUFFERED=1 DOOROPENING_WANDB_SAVE_CODE=0 CUDA_VISIBLE_DEVICES=0,1
exec "$TEACHER_PY" -m torch.distributed.run --standalone --nproc-per-node=2 --no-python bash analysis/new_setup/teacher_sweep_left3_1440_simple107_alive20_cross20/worker.sh
