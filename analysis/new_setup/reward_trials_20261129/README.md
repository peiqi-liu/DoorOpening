# Short-sweep teacher reward trials

These are the saved launch commands and rank-zero parameter snapshots from Vision5, Vision9, and glorbot2-laptop. The table uses the values in the saved environment configuration.

| Trial | Position weight | Position scale | Orientation scale | Franka joint angle scale |
|---|---:|---:|---:|---:|
| Vision5 baseline | 4 | 12 | 1 | 0.2 |
| Vision9 | 4 | 12 | 6 | 0.2 |
| Laptop position weight 2 | 2 | 12 | 6 | 0.2 |
| Laptop joint angle trial | 2 | 12 | 6 | 0.6 |
| Laptop epoch-3100 run | 4 | 12 | 3 | 1.0 |

The launchers reflect the original host setup. The Vision5 launcher uses a fixed checkout and interpreter path. The others take a checkout path, tmux session name, position weight, GPU count, and Python executable in that order. They terminate an existing tmux session with the supplied name. Use a unique session name.

The saved environment configurations also capture the actuator gains and asset paths. Some gains were set in the host checkout before launch, so the shell commands alone capture only the launch overrides. Vision5's checkout was at `91b59327` when collected. Vision9 and the laptop were at `857f86f9`. The launchers require the generated `PartNetv5_shortsweep30_tilted` reference family in the checkout.
