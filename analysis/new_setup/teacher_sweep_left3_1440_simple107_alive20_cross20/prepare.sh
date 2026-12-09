#!/usr/bin/env bash
set -euo pipefail
cd ~/DoorOpening
door_root=source/DoorOpening/assets/door
target="$door_root/PartNetv5_sweep_left3_1440_cross20"
if [[ ! -d "$target" ]]; then
    cp -al "$door_root/PartNetv5_sweep_left3_1440_native_audit" "$target"
fi
new=analysis/new_setup/teacher_sweep_left3_1440_simple107_alive20_cross20
~/miniforge3/envs/DoorOpening/bin/python "$new/extend_refs.py"
exec bash "$new/start.sh"
