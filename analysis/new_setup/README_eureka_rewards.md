# Eureka left-handle pull reward log

One DoorMan-style reward edition, with numbered updates below. For each update,
record the behavior it targets, the exact change, the run and evidence, and
what remains unresolved. Rewards use live geometry and contact. Later stages can reset from policy-reached snapshots.

## Baseline: DoorMan-style pipeline

- **Intent:** Establish a trainable staged task with validated transitions,
  per-stage timeouts, and policy-reached resets.
- **Evidence:** The 16,384-environment contact-only run reached epoch 800.
  The rollout reached the lever, but the chassis was poorly positioned for
  pulling and did not open the door in that clip.
  [Epoch 800 rollout](../../analysis/contact_only_videos/16384/last_door_opening_ep_800_rew_85.78956/videos/play/rl-video-step-0.mp4)
- **Missing:** The baseline rewards lever proximity and any-finger contact
  during unlatch and swing. It neither rewards strong alignment throughout
  that handoff nor requires the pregrasp chassis position to remain useful.

### Baseline reward formula

The baseline is the contact-only nine-stage reward used by the epoch-800
vision5 run above. The variables below are defined in the mathematical
appendix. In this table, the baseline stance error `e_b0` is measured from
the live lever target `(lever_x - 0.70, 0.55 * lever_y)` in door coordinates.
It differs from the stance target introduced in Update 2.

| Active stage | Baseline potential `Phi_s^0` |
|---|---|
| Approach | `1/(1+2*e_b0) + 0.5/(1+4*j) + 0.75*h` |
| Pregrasp | `1/(1+6*e_pre) + 0.3*a + 0.5*h` |
| Grasp | `2*r + 2*u + 0.25*n + 0.75*b + 0.5*h` |
| Unlatch | `r + 1.5*p + 0.35*c` |
| Swing | `2*q + r + 0.35*c` |
| Block | `H + q + 0.5*B` |
| Release | `clip(d/0.22) + 0.5*q` |
| Enter | `clip(x+1) + 0.5/(1+4*abs(y)) + 0.35*q` |
| Traverse | `2*X + 0.5/(1+4*abs(y))` |

For each environment and policy step, the baseline reward is

```text
r_t = 20 * (Phi_s(current) - Phi_s(previous))
    + I(grasp stage and not failure) * (0.12*u + 0.05*n + 0.25*b)
    + 12*I(stage advance) + 80*I(success) - 12*I(failure)
    - 0.05*P
```

The potential difference uses the stage active at the start of the step.
At a transition, the next stage's current potential becomes the next
baseline. `P` is the weighted sum of the seven penalties listed in the
appendix. Stage timeouts end episodes, while the explicit failure term
applies to bypass, premature crossing, and leaving the task area.

### DoorMan-style reset schedule

A successful transition saves the robot and door root and joint states, the
controller and latch buffers, and elapsed task time. Each simulator
environment keeps its own ring of eight snapshots per destination stage.
The default reset weights are 0.50 for a normal start and 0.0625 for each
of the eight later stages. Empty stages receive zero weight. Sampling
renormalizes over available stages and draws uniformly from the selected
buffer. Setting `DOOROPENING_PULL_SNAPSHOT_RESET_PROB=0` forces normal starts.

Unused stage steps carry forward on a transition. A replay restores the
remaining stage budget and elapsed task time. The logged episode length
still counts steps since that reset. The stage index only advances.

### Full stage settings

| Stage | Resulting potential | Direct reward | Reward change | Completion gate | Gate change |
|---|---|---:|---|---|---|
| Approach | `1/(1+2*e_b0)+0.5/(1+4*j)+0.75*h` | `0` | — | e_b0<0.30; x<−0.25; j<0.25; facing | — |
| Pregrasp | `1/(1+6*e_pre)+0.3*a+0.5*h` | `0` | — | e_pre<0.10; pad >0.05 m above lever; a>0.35; settled; facing | — |
| Grasp | `2*r+2*u+0.25*n+0.75*b+0.5*h` | `A` | — | G; settled; facing | — |
| Unlatch | `r+1.5*p+0.35*c` | `0` | — | G; latch unlocked; p>0.92 | — |
| Swing | `2*q+r+0.35*c` | `0` | — | c; panel angle ≥1.05 | — |
| Block | `H+q+0.5*B` | `0` | — | B; panel angle >0.85; −0.75<x<0.05 | — |
| Release | `clip(d/0.22)+0.5*q` | `0` | — | no lever contact; d>0.14; panel angle >0.72 | — |
| Enter | `clip(x+1)+0.5/(1+4*abs(y))+0.35*q` | `0` | — | x≥0; inside jambs; panel angle >0.62 | — |
| Traverse | `2*X+0.5/(1+4*abs(y))` | `0` | — | x≥0.40; inside jambs (episode success) | — |

The first three gates require three consecutive passing steps. Other gates require one step. See the appendix for the common step reward, timeouts, and symbol definitions.

## Update 1: Maintain handle engagement through unlatch and early pull

- **Intent:** Keep the lever engaged while rotating it and starting the pull.
  This follows DoorMan's overlap of grasp and opening rewards.
- **Change:** Add aligned engagement at weight 0.75 during unlatch and early
  swing. Engagement is close-range aligned reach times
  `0.35 + 0.65 * bilateral_contact`. During swing, taper this and the lever
  reach term from full weight at 0.30 rad of panel opening to zero at 0.50 rad.
  The shared per-step hand reward is `0.12*u + 0.05*n + 0.25*b`. It also
  applies at full weight in unlatch and at weight `T` in swing. This extends
  the grasp shaping across the handoff while the fixed stage index gives
  the policy time to regain contact.
- **Evidence:** Enabled in the laptop trial together with Update 2. There is
  no standalone result for Update 1.
- **Missing:** Measure how often engagement persists from grasp through
  unlatch and whether the panel then opens beyond 0.30 and 0.50 rad. A
  matched run with Update 1 alone would isolate its effect.

### Full stage settings

| Stage | Resulting potential | Direct reward | Reward change | Completion gate | Gate change |
|---|---|---:|---|---|---|
| Approach | `1/(1+2*e_b0)+0.5/(1+4*j)+0.75*h` | `0` | — | e_b0<0.30; x<−0.25; j<0.25; facing | — |
| Pregrasp | `1/(1+6*e_pre)+0.3*a+0.5*h` | `0` | — | e_pre<0.10; pad >0.05 m above lever; a>0.35; settled; facing | — |
| Grasp | `2*r+2*u+0.25*n+0.75*b+0.5*h` | `A` | — | G; settled; facing | — |
| Unlatch | `r+1.5*p+0.75*E` | `0` | Replace any-contact term with engagement | G; latch unlocked; p>0.92 | — |
| Swing | `2*q+T*(r+0.75*E)` | `0` | Taper reach and engagement | c; panel angle ≥1.05 | — |
| Block | `H+q+0.5*B` | `0` | — | B; panel angle >0.85; −0.75<x<0.05 | — |
| Release | `clip(d/0.22)+0.5*q` | `0` | — | no lever contact; d>0.14; panel angle >0.72 | — |
| Enter | `clip(x+1)+0.5/(1+4*abs(y))+0.35*q` | `0` | — | x≥0; inside jambs; panel angle >0.62 | — |
| Traverse | `2*X+0.5/(1+4*abs(y))` | `0` | — | x≥0.40; inside jambs (episode success) | — |

## Update 2: Put the chassis in position to pull

- **Intent:** Prevent a wrist-only reach from advancing when the chassis is
  too close, too far, or laterally misplaced to pull the panel.
- **Change:** Use the left-pull planner's 0.72 m normal standoff and 0.25 m
  lateral offset from the lever, transformed into door axes. Require each
  stance error component to be below 0.13 m on transitions through unlatch.
  Score stance proximity in pregrasp, grasp, and unlatch. In swing, score
  normal standoff as the lever moves.
- **Evidence:** Fresh 2,048-environment trial on glorbot2-laptop using its
  pull105/contact180 family. The trainer reached PPO initialization. No
  effect on stance or door opening has been established yet.
- **Missing:** Compare stance error at stage entry, unlatch-to-swing
  completion, and normal-start success. Inspect a checkpoint rollout. The
  laptop asset family differs from the baseline, so this trial cannot isolate
  the reward effect by itself.

Laptop run log:
`/home/laptop/peiqi/DoorOpening_Eureka_stance_20261126/logs/eureka_stance_20261126.log`

References: [DoorMan Appendix A](https://arxiv.org/html/2512.01061#A1)
and [DoorMan task implementation](https://github.com/NVlabs/GR00T-VisualSim2Real/blob/doorman/gr00t/rl/envs/door/door_open_homie.py).

### Full stage settings

| Stage | Resulting potential | Direct reward | Reward change | Completion gate | Gate change |
|---|---|---:|---|---|---|
| Approach | `1/(1+2*e_b)+0.5/(1+4*j)+0.75*h` | `0` | Live stance target | stance ready; x<−0.25; j<0.25; facing | Per-axis stance gate replaces radial gate |
| Pregrasp | `1/(1+6*e_pre)+0.3*a+0.5*h+S` | `0` | Add stance potential at weight 1 | e_pre<0.10; pad >0.05 m above lever; a>0.35; settled; facing; stance ready | Add stance gate |
| Grasp | `2*r+2*u+0.25*n+0.75*b+0.5*h+S` | `A` | Add stance potential at weight 1 | G; settled; facing; stance ready | Add stance gate |
| Unlatch | `r+1.5*p+0.75*E+S` | `0` | Add stance potential at weight 1 | G; latch unlocked; p>0.92; stance ready | Add stance gate |
| Swing | `2*q+T*(r+0.75*E)+Sx` | `0` | Add stance potential at weight 1 | c; panel angle ≥1.05 | — |
| Block | `H+q+0.5*B` | `0` | — | B; panel angle >0.85; −0.75<x<0.05 | — |
| Release | `clip(d/0.22)+0.5*q` | `0` | — | no lever contact; d>0.14; panel angle >0.72 | — |
| Enter | `clip(x+1)+0.5/(1+4*abs(y))+0.35*q` | `0` | — | x≥0; inside jambs; panel angle >0.62 | — |
| Traverse | `2*X+0.5/(1+4*abs(y))` | `0` | — | x≥0.40; inside jambs (episode success) | — |

## Update 3: Anchor approach geometry and separate engagement from stance

- **Evidence motivating the change:** The vision5 stance run was stopped after
  epoch 923. At that epoch, grasp occupancy was 86.1%, unlatch occupancy 0.3%,
  and normal-start success 0%. The sampled grasp gate rate was zero. The
  epoch-900 normal-start video shows repeated reaches around the handle with
  no visible opening. This does not identify which individual gate failed.
- **Intent:** Teach a usable chassis placement without making the grasp
  transition depend on an arbitrary intersection of stance and contact checks.
- **Approach and pregrasp:** Anchor the stance target to the closed-door lever
  geometry in the door frame. Keep the planner offsets of 0.72 m normal and
  0.25 m lateral. Gate entry into pregrasp on the 0.13 m per-axis stance
  tolerance and current heading/rest conditions. Keep the same anchored target
  during pregrasp, grasp, and unlatch. Use soft stance shaping after approach:
  `S = exp(-||base_xy - stance_xy|| / 0.18)`, weight 1 in each stage score.
- **Grasp:** Require the existing close and aligned two-finger lever contact
  for three consecutive steps. Keep stance and heading as soft scores in
  grasp. Log each predicate independently and log the first stable contact
  event.
- **Unlatch and early pull:** Keep Update 1's engagement term. Give the latch
  transition credit for an unlocked latch with valid engagement irrespective
  of small stance drift. During swing retain the moving normal-standoff score
  and taper engagement between 0.30 and 0.50 rad as before. Keep later-stage
  rewards and budgets for the first comparison.
- **Success criteria:** Compare at equal PPO epochs with the same doors and
  seed. Check approach-to-pregrasp, three-step engagement, unlatch-to-swing,
  and panel crossing 0.30 and 0.50 rad from normal starts. Review chassis
  placement in playback, and report snapshot starts separately.

### Full stage settings

| Stage | Resulting potential | Direct reward | Reward change | Completion gate | Gate change |
|---|---|---:|---|---|---|
| Approach | `1/(1+2*e_b)+0.5/(1+4*j)+0.75*h` | `0` | Use closed-handle anchor for stance error | stance ready; x<−0.25; j<0.25; facing | — |
| Pregrasp | `1/(1+6*e_pre)+0.3*a+0.5*h+S` | `0` | Use closed-handle anchor for stance error | e_pre<0.10; pad >0.05 m above lever; a>0.35; settled; facing | Remove hard stance gate |
| Grasp | `2*r+2*u+0.25*n+0.75*b+0.5*h+S` | `A` | Use closed-handle anchor for stance error | G | Remove stance, settled and facing checks |
| Unlatch | `r+1.5*p+0.75*E+S` | `0` | Use closed-handle anchor for stance error | G; latch unlocked; p>0.92 | Remove hard stance gate |
| Swing | `2*q+T*(r+0.75*E)+Sx` | `0` | — | c; panel angle ≥1.05 | — |
| Block | `H+q+0.5*B` | `0` | — | B; panel angle >0.85; −0.75<x<0.05 | — |
| Release | `clip(d/0.22)+0.5*q` | `0` | — | no lever contact; d>0.14; panel angle >0.72 | — |
| Enter | `clip(x+1)+0.5/(1+4*abs(y))+0.35*q` | `0` | — | x≥0; inside jambs; panel angle >0.62 | — |
| Traverse | `2*X+0.5/(1+4*abs(y))` | `0` | — | x≥0.40; inside jambs (episode success) | — |

The tested Update 3 process predated the overlapping direct hand reward and time carryover. The next launch (Update 4) includes those shared pipeline changes.

## Update 4: Approach from above and press the lever

- **Evidence:** In the first 10 seconds of epoch-300 playback, the hand
  sweeps inward near lever height, changes wrist pitch, and withdraws.
  No sustained lever depression or panel travel is visible. The camera
  does not establish contact forces.
- **Change:** In door axes use the pregrasp pad-error target
  `(0.045, 0, -0.08)` instead of `(0.09, 0, -0.07)`. Pregrasp completion
  requires total target error below 0.07 m and horizontal error below
  0.045 m, with the pad at least 0.05 m above and more than 0.015 m
  outward of the lever. Retain alignment and settled-base checks.
- **Grasp score:** Add `+1 * exp(-abs(pad_error_y)/0.04)` to guide the
  pad into the lever's lateral press column. Through the existing
  potential multiplier this pays 20 times the change in the score.
- **Direct grasp reward:** Pay `30 * max(p - press_peak, 0)` while
  at least one finger contacts the lever, pad distance is below 0.08 m,
  and the step is valid and nonfailure. Here `p` is the normalized
  positive handle angle used by the latch. Advance the peak by the
  amount paid. Reset the peak on normal starts and restore it on
  snapshot replay. The unlatch stage retains its existing press term.
- **Measure:** Track top-approach completion, verified grasp press
  progress, unlatch occupancy, and panel angle. Confirm the approach
  direction and visible lever depression in checkpoint playback.

### Full stage settings

| Stage | Resulting potential | Direct reward | Reward change | Completion gate | Gate change |
|---|---|---:|---|---|---|
| Approach | `1/(1+2*e_b)+0.5/(1+4*j)+0.75*h` | `0` | — | stance ready; x<−0.25; j<0.25; facing | — |
| Pregrasp | `1/(1+6*e_top)+0.3*a+0.5*h+S` | `0` | Replace pregrasp target | e_top<0.07; horizontal target error <0.045; pad >0.015 m outward and >0.05 m above lever; a>0.35; settled; facing | Tighten total distance and add horizontal and outward bounds |
| Grasp | `2*r+2*u+0.25*n+0.75*b+0.5*h+S+exp(-abs(pad_error_y)/0.04)` | `A + 30*press_gain` | Add lateral potential and contact-qualified press reward | G | — |
| Unlatch | `r+1.5*p+0.75*E+S` | `A` | Extend direct hand shaping from grasp | G; latch unlocked; p>0.92 | — |
| Swing | `2*q+T*(r+0.75*E)+Sx` | `T*A` | Extend direct hand shaping with taper | c; panel angle ≥1.05 | — |
| Block | `H+q+0.5*B` | `0` | — | B; panel angle >0.85; −0.75<x<0.05 | — |
| Release | `clip(d/0.22)+0.5*q` | `0` | — | no lever contact; d>0.14; panel angle >0.72 | — |
| Enter | `clip(x+1)+0.5/(1+4*abs(y))+0.35*q` | `0` | — | x≥0; inside jambs; panel angle >0.62 | — |
| Traverse | `2*X+0.5/(1+4*abs(y))` | `0` | — | x≥0.40; inside jambs (episode success) | — |

## Update 5: Downward pad orientation and less panel loading

The Update 4 epoch-200 clip shows repeated reaches toward the panel with a
twisted wrist, without visible sustained lever depression or panel opening.
The camera angle cannot confirm contact forces. Measure finger-to-panel
loads separately from lever contact in this test.

Let `D = clamp(-pad_axis_door_z,-1,1)`, where the axis points from the wrist
toward the pads, and `L = exp(-d/0.075)`. Let `F` be the larger of the two
finger-to-panel force magnitudes in newtons and `C = clip((F-2)/18)`.
The revised press column is `K = exp(-abs(pad_error_y)/0.04-abs(pad_error_x)/0.08)`.

| Stage | Resulting potential | Direct reward | Reward change | Completion gate | Gate change |
|---|---|---|---|---|---|
| Approach | `1/(1+2*e_b)+0.5/(1+4*j)+0.75*h` | 0 | — | stance ready, x < −0.25, j < 0.25, facing | — |
| Pregrasp | `1/(1+6*e_top)+0.3*a+0.5*h+S+0.5*D` | `-0.35*C` | Add downward orientation and panel load cost | Update 4 top target, alignment, facing and settled checks plus F ≤ 2 N | Add panel-load check |
| Grasp | `2*r+2*u+0.25*n+0.75*b+0.5*h+S+K+0.5*L*D` | `A+30*press_gain-0.35*C` | Narrow press column in depth, shape downward orientation near lever, penalize panel load | G for three steps | — |
| Unlatch | `r+1.5*p+0.75*E+S` | `A-0.35*C` | Add panel load cost | G, latch unlocked, p > 0.92 | — |
| Swing | `2*q+Sx+T*(r+0.75*E)` | `T*A` | — | c, panel angle ≥ 1.05 | — |
| Block | `H+q+0.5*B` | 0 | — | B, panel angle > 0.85, −0.75 < x < 0.05 | — |
| Release | `clip(d/0.22)+0.5*q` | 0 | — | no lever contact, d > 0.14, panel angle > 0.72 | — |
| Enter | `clip(x+1)+0.5/(1+4*abs(y))+0.35*q` | 0 | — | x ≥ 0, inside jambs, panel angle > 0.62 | — |
| Traverse | `2*X+0.5/(1+4*abs(y))` | 0 | — | x ≥ 0.40, inside jambs | — |

Compare pregrasp completion, lever contact, the measured panel force,
and new press peaks before assessing traversal. The 2 N threshold and
0.35 maximum per-step cost are initial trial settings.

## Update 6: Signed wrist pose and stable unlatch

**Evidence.** Update 5 rewards the pad axis pointing down, but that leaves
rotation about the pad axis free. Its jaw alignment uses an absolute dot
product, so reversing the jaw axis gives the same score. After pregrasp,
facing and settling no longer gate progression. Press progress can earn
reward even while the base turns or moves. The reported tilted unlock is
a candidate example of this loophole. The rollout alone cannot distinguish
chassis yaw from physical roll/pitch or camera perspective.

**Signals.** Let `theta_R` be the shortest angle from the actual
palm orientation to the left-pull planner's target in the door frame.
Use the pregrasp target through grasp and the planner's lever-angle-dependent
pitch during unlatch. Use the simulator's panda_hand body, which is the planner IK wrist frame. Define `W = exp(-(theta_R/0.52)^2)`. Let `psi` be signed yaw error
from the planner's stage-specific chassis heading, and let
`Y = exp(-(psi/0.35)^2)`. Measure actual chassis roll/pitch separately as
the angle between the chassis up vector and world up, `alpha`.
Define `stable = abs(psi)<0.35 and alpha<0.14 and settled`. These initial
thresholds are about 20 degrees of yaw error and 8 degrees of tilt.

| Stage | Reward change from Update 5 | Completion change |
|---|---|---|
| Approach | Keep Update 5. | Keep Update 5. |
| Pregrasp | Replace `0.5*D` with `1.0*W`. Replace `0.5*h` with `0.5*Y`. | Add `theta_R<0.52` and stable. |
| Grasp | Replace `0.5*L*D` with `1.0*L*W` and `0.5*h` with `0.5*Y`. Pay the contact-qualified press peak only while stable and `theta_R<0.52`. | Require G, stable, and `theta_R<0.52` for three steps. |
| Unlatch | Add `0.75*L*W+0.5*Y`. Move the existing `1.5*p` out of the potential and use the same contact-qualified peak tracker as grasp at direct weight 30, with the stability and orientation checks. | Require the existing unlock predicate plus stable and `theta_R<0.52` for three steps. |
| Swing | Keep Update 5. | Keep Update 5. |
| Block | Keep Update 5. | Keep Update 5. |
| Release | Keep Update 5. | Keep Update 5. |
| Enter | Keep Update 5. | Keep Update 5. |
| Traverse | Keep Update 5. | Keep Update 5. |

Keep the shared peak across grasp and unlatch so the same lever excursion
cannot earn press credit twice. Keep rewards and transitions recoverable
after contact slips. Report signed stance yaw, chassis tilt, wrist angle
error, unlock counts with and without the stability predicate, and
subsequent panel angle separately. Verify the wrist target and stable press behavior in checkpoint playback.

### Full stage settings

Here `L=exp(-d/0.075)`, `K` and `C` are from Update 5, and `W,Y`
use the reference for the row's stage. The nominal door-relative wrist
Euler target is `(pi/2, 0, 0.2*pi)` for pregrasp and grasp. Unlatch uses
`(pi/2+0.27, 0.85*clip(handle_angle/hard_stop), 0.2*pi)`.
Chassis yaw targets relative to spawn are +0.30 rad for pregrasp and grasp
and zero for unlatch. `P6` is the direct `30*press_gain` reward, with a
shared peak across grasp and unlatch and a valid press pose as defined above.

| Stage | Resulting potential | Direct reward | Resulting completion gate |
|---|---|---|---|
| Approach | `1/(1+2*e_b)+0.5/(1+4*j)+0.75*h` | 0 | Stance ready, x < −0.25, j < 0.25, facing, three steps |
| Pregrasp | `1/(1+6*e_top)+0.3*a+0.5*Y+S+W` | `-0.35*C` | Update 5 top target, alignment and facing, F ≤ 2 N, stable and wrist error < 0.52 rad, three steps |
| Grasp | `2*r+2*u+0.25*n+0.75*b+0.5*Y+S+K+L*W` | `A+P6-0.35*C` | G, stable and wrist error < 0.52 rad, three steps |
| Unlatch | `r+0.75*E+S+0.75*L*W+0.5*Y` | `A+P6-0.35*C` | G, latch unlocked, p > 0.92, stable and wrist error < 0.52 rad, three steps |
| Swing | `2*q+Sx+T*(r+0.75*E)` | `T*A` | c, panel angle ≥ 1.05 |
| Block | `H+q+0.5*B` | 0 | B, panel angle > 0.85, −0.75 < x < 0.05 |
| Release | `clip(d/0.22)+0.5*q` | 0 | no lever contact, d > 0.14, panel angle > 0.72 |
| Enter | `clip(x+1)+0.5/(1+4*abs(y))+0.35*q` | 0 | x ≥ 0, inside jambs, panel angle > 0.62 |
| Traverse | `2*X+0.5/(1+4*abs(y))` | 0 | x ≥ 0.40, inside jambs |

## Update 7: Track the wrist position and orientation during the press

The Update 6 epoch-800 clip shows the wrist reaching the panel in a turned
pose and stalling. This update tests explicit coupled wrist pose shaping
during the three hand stages. Chassis targets and stability checks remain
at their Update 6 settings for comparison.

In door axes, measured from the closed handle anchor, the pregrasp wrist
target is `(-0.20,-0.15,+0.20)` m and the grasp target is
`(-0.065,+0.004,+0.02)` m. For unlatch, add
`press_fraction*(0,-0.005,-0.06)` m to the grasp target, where
`press_fraction = clip(handle_angle/hard_stop)`. These offsets come from
the left-pull planner transformed from nominal world axes. The simulator
uses the static handle center as its anchor, so the target may differ
from the planner's sampled lever point on some assets.

Let `J_s = 1/(1 + wrist_distance/sigma_s + wrist_angle_error/0.52)`
with `sigma_s=0.10` m for pregrasp and `0.08` m for grasp and unlatch.
Evaluate it on the `panda_hand` frame with the corresponding Update 6
wrist orientation. The lever angle still drives pitch in unlatch.

| Stage | Resulting potential | Direct reward | Change and completion gate |
|---|---|---|---|
| Approach | `1/(1+2*e_b)+0.5/(1+4*j)+0.75*h` | 0 | Stance ready, x < −0.25, j < 0.25, facing, three steps |
| Pregrasp | `3*J_pregrasp+0.5*Y+S` | `-0.35*C` | Replace pad position and separate axis scores with wrist pose. Wrist position error < 0.08 m, wrist angle error < 0.52 rad, stable, facing, F ≤ 2 N, three steps. |
| Grasp | `2*r+2*u+0.25*n+0.75*b+0.5*Y+S+3*J_grasp` | `A+P6-0.35*C` | Replace press-column and separate wrist-orientation scores with wrist pose. G, stable and wrist error < 0.52 rad, three steps. |
| Unlatch | `r+0.75*E+S+3*J_unlatch+0.5*Y` | `A+P6-0.35*C` | Replace orientation-only wrist term with lever-driven wrist pose. G, latch unlocked, p > 0.92, stable and wrist error < 0.52 rad, three steps. |
| Swing | `2*q+Sx+T*(r+0.75*E)` | `T*A` | c, panel angle ≥ 1.05 |
| Block | `H+q+0.5*B` | 0 | B, panel angle > 0.85, −0.75 < x < 0.05 |
| Release | `clip(d/0.22)+0.5*q` | 0 | No lever contact, d > 0.14, panel angle > 0.72 |
| Enter | `clip(x+1)+0.5/(1+4*abs(y))+0.35*q` | 0 | x ≥ 0, inside jambs, panel angle > 0.62 |
| Traverse | `2*X+0.5/(1+4*abs(y))` | 0 | x ≥ 0.40, inside jambs |

Compare wrist position error, wrist angle error, confirmed lever
depression, and stable unlatch in checkpoint playback. The 3.0 pose
weight and 0.08 m pregrasp gate are initial trial values.

## Update 8: Align the wrist before pressing the lever

Update 7 playback showed the wrist rising past the handle and changing
orientation during approach. Update 8 gives wrist orientation a separate
score and makes nearby lever contact the criterion for starting the press.

Let `A(e) = 1/(1+e/0.35)` for wrist angle error in radians and
`P(d,s) = 1/(1+d/s)` for wrist position error in meters. Replace Update 7's
weighted wrist term with the following terms in the stage potentials.

| Stage | Wrist potential | Requirements to advance |
|---|---|---|
| Pregrasp | `P(d,0.10) + 2*A(e_neutral)` | Wrist within 0.08 m, neutral wrist error below 0.35 rad, stable chassis, facing gate, panel force at most 2 N |
| Grasp | `A(e_neutral)*(2+P(d,0.08))` | At least one finger reports lever contact, pad within 0.06 m, panel force at most 2 N, neutral wrist error below 0.35 rad, stable chassis |
| Unlatch | `A(e_press)*(2+P(d,0.08))` | Same contact, distance and panel criteria with press wrist error below 0.35 rad, stable chassis, latch unlocked and normalized press above 0.92 |

These gates must hold for three consecutive policy steps. A single finger
can press the lever from above with the fixed-open gripper. Bilateral
contact still contributes to the existing contact shaping. In grasp and
unlatch, the existing direct engagement reward
`0.12*u + 0.05*n + 0.25*b` now requires wrist error below 0.35 rad.
The existing `30*press_gain` pays for a new normalized press peak only
on valid nonfailure steps that meet the listed contact, distance, panel,
wrist and stability criteria in grasp or unlatch. The shared potential
difference, event rewards, penalties and timeout schedule carry over.
The `task/aligned_lever_contact_fraction` metric reports the fraction
of grasp and unlatch environments eligible for the press gain.

### Reward review after Updates 7 and 8

Playback from both updates was judged unsatisfactory. Update 7 showed the
wrist rising past the lever and reorienting on approach. Update 8 added
stronger pose requirements, and its playback did not establish reliable
unlatching and opening. Use stage completion from normal starts to
evaluate progress. The clips alone cannot identify the failing predicate.

[DoorMan Appendix A, Table 2](https://arxiv.org/html/2512.01061#A1) provides
examples of staged hand-to-target position and orientation rewards,
directional contact shaping, signed handle and hinge motion, and base and
hand velocity targets. Its humanoid locomotion and actuated finger terms
are specific to that platform. The Eureka gripper is fixed open. The
following are candidates for the mobile manipulator.

| Signal | Already in Eureka | Candidate to test |
|---|---|---|
| Door joint angles and velocities | Normalized lever press, press peak, latch state and panel opening progress. | Keep press depth and opening angle as the primary progress signals. Log signed lever and panel angular velocities. If needed, test a bounded rate term qualified by contact and the active stage. Reward lever return only after the release handoff. |
| Door keypoints | One live lever target and a closed-handle anchor. | Add per-asset lever tip, lever axis or pivot, a reachable point along the lever, panel free edge, and jamb clearance points. Attach points to the correct articulated link. Use the tip and contact point for approach and press, then free-edge and jamb geometry for release and traversal. |
| Robot key poses | Wrist pose, pad-to-lever distance and alignment, and chassis stance and yaw. | Use individual fingertip or pad positions relative to the live lever contact point. Score wrist orientation in the handle frame as soft shaping and test relaxing the shared 0.35 rad orientation gate independently from contact requirements. |
| Robot joint angles | Arm posture relative to rest. | Keep light rest or joint-limit shaping. Consider soft, stage-specific arm posture preferences for joints that consistently block reach. A valid press can be reached by multiple arm configurations. |
| Robot velocities | Base settling is checked during the hand stages. | Test low wrist speed relative to the lever during contact acquisition, slow base translation and yaw during press, and directed base velocity through the doorway during traversal. Log arm joint speed and acceleration before adding smoothness costs. |
| Contact forces by robot link and contact partner | Separate finger-to-lever hits, early finger-to-panel loading, and panel contact checks. | Log fingertip, other gripper surfaces, wrist, forearm and chassis contacts separately where sensors support them. Separate lever, panel, frame or wall, and robot self-contact. Test a capped force component along the lever's local press direction, qualified by contact with the lever and actual press progress. Penalize accidental contact and allow intended panel support during block. |

For a first matched comparison, use the same assets, seed and timeout caps
for both runs. Compare Update 8 with a variant using live lever and pad
keypoints and softer wrist shaping. Track pregrasp completion, lever
contact, stable unlock, and panel angles above 0.30 and 0.50 rad from
normal starts. Log wrist angle, panel force and chassis stability
predicates separately. Test directional force shaping in a separate
comparison after checking sensor coverage and force sign in playback.

## Update 9: Target the live lever with either fingertip

Grasp and unlatch now score the nearer fingertip's distance to a moving
point on the main lever bar. The point is one quarter of the bar length
from its center toward the free tip. The target rotates with the handle
link. The robot tip offsets come from its URDF. The pose score is
`2/(1 + tip_distance/0.06) + 1/(1 + wrist_error/0.35)` in both stages,
with the existing neutral wrist target in grasp and press target in unlatch.

Wrist orientation provides soft shaping in pregrasp, grasp and unlatch.
Advancing from grasp and earning a new press peak require actual lever
contact, fingertip distance below 0.06 m, panel force at most 2 N, and
chassis stability. The unlatch transition also requires unlock and
normalized press above 0.92. Pregrasp keeps the wrist position and chassis
gates. The three-step transition hold and later-stage rewards carry over.
Log fingertip distance and press eligibility separately from wrist error.
The run uses the DoorMimic-aligned 610-step cap and the Update 8 asset
family. Compare normal-start stage completion and panel opening before
drawing conclusions about the revised reward.

Vision9 ran 16,384 simulation environments across two GPUs, 8,192 per
GPU, with 1,024 door assets and no reference trajectory tracking. The
video-enabled launch aborted in Isaac Sim startup. The headless retry
reached PPO epoch 1 with the same reward and environment count.
[Vision9 Update 9 W&B run](https://wandb.ai/peiqiliu/dooropening_ereka/runs/zijepzvk)

## Update 10: Hold the lever down with steady fingertip contact

The Update 9 epoch-105 rollout showed an unstable-looking palm near the
lever. The clip alone cannot establish contact duration or wrist speed.
Update 9 pays for a new press peak, so briefly reaching the same depth
can earn the full peak reward. Update 10 tests whether a continuous
hold improves the unlatch-to-swing handoff.

Require the same finger to register lever contact and be within 0.06 m
of the live press point. Either finger can qualify with the fixed-open
gripper. Keep the 2 N panel-load check and chassis-stability check.
In unlatch, require the latch to stay unlocked and normalized press to
remain above 0.92 for eight consecutive policy steps (about 0.53 s)
before advancing to swing. A slip resets the streak. The existing
new-depth reward stays in place.

Pay for each new best streak length up to eight steps, with a total
bonus capped at 4 per attempt. Scale each increment by
`1 / (1 + (relative_wrist_angular_speed / 1 rad/s)^2)`, using the
wrist and handle's angular velocities in the same world frame. This
lets the wrist follow a moving lever while favoring a steady palm
relative to it. The wrist orientation target remains soft. The
episode cap stays at 610 steps.

Compare normal-start sustained press duration, wrist angular speed,
unlatch completion, and subsequent swing. A one-finger hold can satisfy
the gate, and bilateral contact continues to earn the existing shaping.

The first Vision5 trial started from scratch with 4,096 simulation
environments on GPU 1, 1,024 door assets, zero rendered environments,
and zero reference trajectories. PPO reached epoch 1.
[Vision5 Update 10 W&B run](https://wandb.ai/peiqiliu/dooropening_ereka/runs/sapt5zgv)

The replacement Vision5 trial started from scratch with 8,192 simulation
environments on GPU 1 and reached PPO epoch 1. It uses the same 1,024
door assets, zero rendered environments, and zero reference trajectories.
[Vision5 Update 10 8,192-env W&B run](https://wandb.ai/peiqiliu/dooropening_ereka/runs/nxuujyog)

## Update 11: Center the lever between both fingertips

The Update 10 epoch-182 videos did not show an effective grasp. Its nearest
fingertip score let pressing from outside the jaws satisfy the contact gate.
Update 11 scores the distance between the live lever point and the midpoint
of the two fingertips. The score is `4 / (1 + midpoint_error / 0.04 m)`
during grasp and unlatch. The live point is on the main lever bar at the
same tip-side location used in Updates 9 and 10.

Use the projection onto the line between the fingertip centers to check
that the lever sits inside the gap. The projection must fall within the
middle 60% of the segment, and the lever point must be within 2 cm of the
line. These are first-trial tolerances. Grasp progression, press credit,
and the eight-step unlatch hold require this geometry and the existing
contact, panel-load and chassis checks. Either finger can provide a
contact reading, and bilateral contact still earns extra credit once the
lever is between the tips. Early swing retains a tapered engagement
reward. Wrist orientation stays soft and the gripper stays fixed open.

Log the between-tips fraction and midpoint error during grasp and
unlatch. Compare normal-start grasp completion, sustained unlock and
subsequent panel opening against Update 10.

The Vision9 pilot used 2,048 environments on one GPU and entered PPO
training alongside Update 9. The 16,384-environment launcher is prepared
for both GPUs.
[Vision9 Update 11 pilot](https://wandb.ai/peiqiliu/dooropening_ereka/runs/2b01ht6x)

## Update 12: Back up and hold heading while pulling the panel

Start from Update 11's between-fingertips grasp and sustained unlatch.
During swing, track the following potential at each policy step.

| Swing signal | Potential contribution |
|---|---|
| Panel hinge opening | `4 * clip(panel_angle / 1.20, 0, 1)` |
| Chassis backing away | `1.5 / (1 + abs(retreat - target) / 0.12 m)`. Retreat is the drop in door-normal base X from swing entry, with target `0.10 + 0.20 * panel_progress` meters. |
| Chassis yaw | `0.75 / (1 + abs(wrapped_yaw_error) / 0.35 rad)`, relative to the neutral spawn heading. |
| Early hand engagement | Carry over Update 11's grip score, tapering it as the panel moves from 0.30 to 0.50 rad. |

Rewards use the change in potential, so waiting in place earns no
additional progress credit. Backing too far reduces the translation
score. The panel must reach 1.20 rad with lever contact to enter block.
Later-stage thresholds and potential scaling keep the earlier settings.
The saved swing-entry X is restored with stage snapshots. Log swing-only
retreat, yaw error, panel angle and stage completion to see which terms
change behavior.

The Vision5 test uses 8,192 simulation environments on GPU 0, 1,024
door assets, zero rendered environments, and zero reference trajectories.
It reached PPO epoch 1. All 1,024 panel URDF limits allow 1.20 rad.
[Vision5 Update 12 W&B run](https://wandb.ai/peiqiliu/dooropening_ereka/runs/5l5f03h9)

## Update 13: Match pregrasp to the physical DeepMimic wrist pose

**Status.** Isolated Vision9 implementation. Training benefit is untested.

**Bottleneck.** At matched PPO epochs 225–229, Update 10 on Vision5
advanced 63,557 of 63,557 pregrasp entrants to grasp. Only 198 of those
entered unlatch. Update 11 on Vision9 advanced 2 of 104,946 pregrasp
entrants and recorded no unlatch or traversal. These are finished
normal-start episodes pooled across both ranks. The different hosts
and downstream grasp rewards make this a diagnostic comparison.
[Update 10 training](https://wandb.ai/peiqiliu/dooropening_ereka/runs/sf124caj) and
[Update 11 training](https://wandb.ai/peiqiliu/dooropening_ereka/runs/ic9nffti).

**Rollout review.** On the first training door at epoch 200 and seed
42, Update 10 lowers the wrist toward the lever around 1.5–2.5 s and
repeats the reach around 5–8 s. Update 11 lifts its wrist well above the
lever around 1–1.5 s and 3.5–4 s, then resets. Neither clip shows
substantial panel swing. The exterior view cannot establish contact,
latch state, or which pregrasp predicate failed.
[Update 10 video](../../../DoorOpening/analysis/eureka_u13_reward_review_20261210/update10-epoch200-door0.mp4)
and [Update 11 video](../../../DoorOpening/analysis/eureka_u13_reward_review_20261210/update11-epoch200-door0.mp4).

**Matched gate probe.** Replay each full-size run's epoch-200 checkpoint
on the same first 64 training doors at seed 42 with normal resets only.

| Diagnostic | Update 10 | Update 11 |
|---|---:|---:|
| Entered pregrasp | 58/64 | 58/64 |
| Reached the existing 8 cm wrist ball at least once | 58/58 | 7/58 |
| Median minimum wrist distance during pregrasp | 2.66 cm | 13.09 cm |
| Entered grasp | 57/58 | 0/58 |

For Update 11, replaying the same per-step predicates without the wrist
distance check would allow a three-step hold in 39/58 entrants. Omitting
only translation speed would allow 1 and omitting only yaw speed would
allow 3. This is a gate diagnosis on fixed rollouts.

**Reference correction.** Use the physical `panda_hand` FK position
and WXYZ quaternion at the first pregrasp endpoint, `key_indices[1]`,
from each matching 1,440-frame DeepMimic cross20 reference. The two
families match by all 1,024 door URDFs and all 3,072 referenced mesh
files, and the robot URDF matches as well. Convert with the inverse
reference door root transform. Subtract Eureka's exact closed-handle
center `link_2_center_base` from the translated position before saving
the offset. Re-anchor it to that same keypoint in the new episode.
Compare the normalized quaternion in the current door frame using
the sign-invariant shortest angle. The saved FK quaternion is already
physical and needs no IK-specific coordinate encoding.

Across the first 64 references, the new median offset is
`(-0.14348, -0.15849, +0.21100)` m from the closed-handle center.
It differs from the old Eureka target by a median of 5.86 cm.
The mean reference orientation is approximately
`(0.216272, 0.675219, 0.671323, 0.215942)` in WXYZ order. The old
pregrasp orientation differs by about 75 degrees. These aggregates
are checks on the table. Each door uses its own saved target.

**Terms and gate.** Keep the Update 11 weights and replace only the
pregrasp pose target. Its stage potential is
`1/(1+d_ref/0.10) + 2/(1+angle_ref/0.35) + 0.5*yaw_score + stance`.
The 8 cm wrist distance criterion now uses `d_ref`. Keep three
consecutive passing steps, all chassis conditions, the 2 N panel-load
limit, and the 610-step episode cap. Orientation remains soft.
Keep the existing grasp, unlatch, and downstream behavior so the first
trial isolates the pregrasp target correction.

**Trial and review.** Use 16,384 simulation environments on two Vision9
GPUs, 1,024 static per-asset pose targets, zero rendered training
environments, and zero streamed reference trajectories. Compare
normal-start pregrasp→grasp and grasp→unlatch at matched PPO epochs.
Use three hours as a review point. If the funnel is improving or the
two adjacent windows still disagree, continue toward four hours or
longer as the evidence warrants. A replacement decision needs a
documented plateau across comparable windows, including reward,
episode length, and the furthest reliably reached stage.

**Replacement decision.** At about 2 h 37 min of PPO, the Update 11
pregrasp gate remained a practical bottleneck. Across epochs 153–212
and 213–272, pregrasp advanced 10/1,259,297 and 43/1,259,394 episodes,
respectively. Normal-start mean episode length was 34.00 steps in both
windows, rolling reward averaged 59.82 and 60.82, and neither window
produced an unlatch entrant or traversal success. The matched gate
probe and reference mismatch supported an earlier replacement with
authorization. Vision9's latest complete Update 11 checkpoint was
verified at saved epoch 241 before shutdown and archived in
`~/DoorOpening-Eureka-update11-20261210/analysis/retired_16384_checkpoint`.
Vision5 Update 10 stayed running during this replacement. It was
later stopped with authorization after epoch 372. Across epochs
333–352 and 353–372, normal-start mean length stayed at 48.08 steps,
grasp advanced at 0.21% and 0.23%, and there were no block entrants
or traversal successes. The newest complete saved checkpoint was
verified at epoch 300 and archived in
`analysis/update10_full_20261210/analysis/retired_16384_checkpoint`.

**Startup validation.** Update 13 completed eight normal-start smoke
episodes using an existing policy to exercise the new pose target and
gates. This verifies the runtime path. It does not establish learning
benefit. Full-size Update 13 launched on Vision9 at 7:46 p.m. ET on
December 10, 2026 with the same seeds, assets and stage-funnel logging.
Both 8,192-environment ranks finished simulator initialization, and
PPO epoch 1 finished at approximately 8:08 p.m. ET.
[Update 13 training](https://wandb.ai/peiqiliu/dooropening_ereka/runs/1s9vpl34).

**Early review.** After about 41 minutes of PPO, normal-start
pregrasp completion increased from 5,017/420,332 (1.19%) in epochs
32–51 to 73,192/379,654 (19.28%) in epochs 52–71. Unlatch entrants
increased from 4 to 112. Neither window reached swing. Continue the
run while this trend develops.

## Update 14: Keep the DeepMimic wrist orientation through grasp

**Status.** Isolated Vision5 implementation. The learning effect is untested.

**Bottleneck.** Update 13 pregrasp completion rose from 19.28% to
64.92% between epochs 52–71 and 72–91, while grasp completion in the
later window was 938/205,084 (0.46%) and no rollout entered swing.
In the saved epoch-89 video, the wrist turns flatter and approaches
around 0.5–2.5 s and 3.5–6 s, stays above the thin visible lever, then
resets. The exterior view cannot establish contact.
[Update 13 video](../../../DoorOpening/analysis/eureka_u13_reward_review_20261210/update13-epoch89-door0.mp4).

**Gate evidence.** In an eval of 64 normal-start training doors at
seed 42, the epoch-89 policy advanced 35 episodes to grasp. Of those,
29 met the between-tips geometry at least once, 10 met qualified
finger contact at least once, and none advanced to unlatch. On the
same fixed trajectories, omitting finger contact from the recorded
grasp predicates would have admitted 20/35 with a three-step hold.
Omitting only between-tips geometry would have admitted 1/35.
Keep contact as a hard gate. Try to improve acquisition of contact.

**Single experimental change.** Use the physical `panda_hand` WXYZ
quaternion from each door's saved DeepMimic grasp keyframe
`key_indices[2]`. Express it in the reference door root frame.
Compare with the actual wrist expressed in the current door frame as
`theta_g = 2 * acos(clamp(abs(dot(q_wrist_door, q_grasp_ref_door)), 0, 1))`.
Replace the old grasp orientation component with
`1/(1+theta_g/0.35)`, keeping its weight at 1, the centered-reach
weight at 4, and the remaining grasp terms at their Update 13 values.
No new wrist-lock gate. The saved pregrasp-to-grasp rotation is a
median 0.51 degrees across 1,024 references, whereas the old grasp
target was about 75 degrees from the physical reference. This change
removes that target jump when grasp starts.

**Matched comparison.** The isolated Vision5 source and task config
reproduced the Vision9 Update 13 SHA-256 hashes before this change.
All 1,024 door URDFs, 3,072 referenced meshes, and the robot URDF
match the target table. Only static calibration data and hashes
were copied to Vision5. Keep Update 13 running on Vision9 to compare
at matched PPO epochs and environment frames. Keep seed 42, assets,
pregrasp target, grasp gates, unlatch and swing rewards,
PPO settings, and timeouts. Compare normal-start grasp→unlatch,
qualified finger contact, and pregrasp→grasp together. Account for
host differences when interpreting rollouts. Vision5 launched at
9:03 p.m. ET with 16,384 simulated environments across two GPUs,
zero rendered training environments, and zero streamed reference
trajectories. Both ranks finished initialization at 8,192 environments
each, and PPO epoch 1 finished at approximately 9:24 p.m. ET.
[Update 14 training](https://wandb.ai/peiqiliu/dooropening_ereka/runs/2e3yx8z4).

## Update 15: Shape contact with the main lever during grasp

**Status.** Isolated Vision5 implementation. The learning effect is untested.

**Evidence.** Matched epoch-300 policies were evaluated at seed 42
on the same 64 normal-start doors. Update 14 reduced median wrist
orientation error at closest lever-box approach, but lost contact.

| Diagnostic | Update 13 | Update 14 |
|---|---:|---:|
| Entered grasp | 52/64 | 50/64 |
| Finger contact at least once in grasp | 34/52 | 9/50 |
| Finger contact while bracketed at least once | 16/52 | 3/50 |
| Entered unlatch | 3/52 | 0/50 |
| Median per-episode closest tip to lever box while bracketed | 1.28 cm | 1.82 cm |
| Median wrist error at closest lever-box approach | 88 degrees | 10 degrees |

In Update 14, omitting only qualified finger contact from the fixed
recorded predicates would admit 26/50 grasps with a three-step hold.
Omitting only between-tips geometry admits none. The two epoch-300
clips show repeated approaches near the lever around 1–2.5 s and
4–6 s, followed by resets without visible panel swing. Use the
instrumented contact trace to interpret the visible approach.
[Update 13 clip](../../../DoorOpening/analysis/eureka_u13_reward_review_20261210/update13-epoch300-door0.mp4)
and [Update 14 clip](../../../DoorOpening/analysis/eureka_u13_reward_review_20261210/update14-epoch300-door0.mp4).

**Single reward change.** Add `2 * B / (1 + d_box / 0.02 m)`
to the existing Update 14 grasp potential. Transform each fingertip
center into the moving handle-link frame. For the main lever box
with center `c` and half-size `h`, compute
`d_box = min_i norm(max(abs(tip_i - c) - h, 0))`, with
componentwise max. The comparison is against the collidable main
lever bar, so the stem, panel and escutcheon offer no extra credit.
Every training asset's axis-aligned main box matches its URDF.

Use a soft bracket factor
`B = exp(-(s/0.02 m)^2 - (r/0.02 m)^2)`, where
`s = tip_gap * max(abs(gap_fraction - 0.5) - 0.30, 0)` and
`r = max(gap_offset - 0.02 m, 0)`. Thus the term encourages
approaching the physical lever while remaining inside the same
geometry used by the hard gate. Keep orientation weight 1, midpoint
weight 4, the qualified contact gate, and the three-step hold.
The term contributes through the existing potential difference.
Emit grasp-only box distance and contact proximity diagnostics.
Unlatch, swing, safety and timeout logic stay fixed.

**Comparison.** Compare against Update 14 at matched PPO epochs and
environment frames on Vision5. Watch especially normal-start
grasp→unlatch, actual contact, and pregrasp completion. Check that
lower proxy distance corresponds to more qualified contact. Retain
Vision9 Update 13 while it improves. At its four-hour review,
grasp completion rose from 5.53% to 7.84% across epochs 300–359
and 360–419, with 73 to 266 swing entrants and no block entrants.

**Replacement.** On December 11 at 7:30 a.m. ET, Update 14 still
produced zero swing entrants in each of the latest 60-epoch windows
(924–983 and 984–1043). Grasp completion decreased from 828/812,824
to 676/812,886; normal-start mean length stayed at 46.32–46.33 steps.
Its newest complete checkpoint was verified at saved epoch 1000
and archived in `analysis/update14_full_20261210/analysis/retired_16384_checkpoint`.
Both ranks were stopped, and Update 15 launched on Vision5 at 7:30 a.m.
ET with 16,384 environments, 8,192 on each GPU. PPO epoch 1
finished at 7:51:46 a.m. ET. Vision9 Update 13 continued and
recorded one block entrant in epochs 1118–1177.
[Update 15 training](https://wandb.ai/peiqiliu/dooropening_ereka/runs/rsg9cfxl).

## Update 16: Reward lever depth while maintaining a settled base

**Diagnostic.** Vision9 Update 13's latest saved epoch-1100 policy
ran on 256 normal-start doors at seed 42 in isolated playback.
It entered grasp on 209 doors and unlatch on 23. Of those 23,
19 crossed the actual positive latch threshold during unlatch and
20 physically unlocked. The median maximum positive handle angle
was 58.2 degrees against a median sampled threshold of 49.9 degrees.
18 held unlocked plus normalized press depth above 0.92 for eight
steps when considering just those two predicates. Seven ever met the
complete contact, geometry, force and stability gate at full depth,
and none held the complete gate for eight steps. Median longest
complete streak was zero. Omitting all chassis stability predicates
from the same fixed trace would allow 7/23 holds. Omitting contact
and bracketing would allow 1/23. Omitting angle and unlock would
allow zero. These counterfactuals describe the recorded states.

The existing positive press reward is `30 * qualified_new_peak`.
The median accumulated qualified peak was 0.897 of threshold,
although the median physical maximum was 1.117. Some of the actual
deep press therefore occurred without reward qualification. Base
translation passed the 0.10 m/s threshold on 199/946 unlatch
steps, and yaw speed passed its 0.20 rad/s threshold on 448/946.
Yaw heading and panel load each passed on 940/946. A higher
angle weight alone lacks support. The test couples depth with
contact geometry and a settled base.

**Single-weight comparison.** Use an exact replica of Vision5
Update 15's environment source, configuration and static wrist
targets before changing the new weight. The SHA-256 hashes matched.
Set weight 0 for the Update 15 control and 1.0 for Update 16
on Vision9. Add to the unlatch potential
`w * press^2 * contact_proximity * settled_base`, where
`contact_proximity` is the existing soft bracket divided by
`1 + d_box/0.02 m`, and
`settled_base = exp(-(max(v_xy-0.10,0)/0.10)^2 -
(max(abs(omega_yaw)-0.20,0)/0.20)^2)`.
This term contributes through the potential difference.
It can increase when the base settles while the lever stays
depressed and falls when the wrist drifts, the lever rebounds,
or the base moves out of its speed bands. Preserve the existing
30 peak gain, 4 hold bonus, eight-step gate, force and pose limits,
observations, seed, assets, and PPO settings.

**Review.** Compare at matched PPO epochs and frames. Use
normal-start unlatch→swing and the actual combined hold duration
to judge improvement. Check that grasp entry and qualified
contact remain comparable, and distinguish physical unlock from
reward qualification. Each full job uses 16,384 simulated
environments, 8,192 per GPU, zero rendered training environments,
1,024 static per-asset calibration targets, and zero streamed
reference trajectories.

**Replacement and launch.** Update 13's adjacent 60-epoch windows
1064–1123 and 1124–1183 yielded 615 and 592 swing entrants, zero
and one block entrants, and no traversal successes. Update 13 was
retired at live epoch 1193 after confirming and archiving saved
epoch 1100 in `analysis/retired_16384_checkpoint` on Vision9.
Update 16's smoke test finished 32 normal-start episodes and
exercised the new potential in one unlatch episode. The full
Vision9 run launched from scratch at 7:40 a.m. ET on December 11,
2026. PPO epoch 1 finished at 8:02:04 a.m. ET. Update 15 on
Vision5 continued as the zero-weight control.
[Update 16 training](https://wandb.ai/peiqiliu/dooropening_ereka/runs/xhfmv5t5).

## Update 17: Qualify contact on the usable main lever patch

**Why test this.** In 256 matched DeepMimic references, the fixed
75%-lever-point bracket was never satisfied at the grasp keyframe.
Only 4/256 passed it at any time from pregrasp through unlatch.
An adaptive point along the lever still passed only 9/256. With the
correct mirrored finger convention, 194/256 references brought a
fingertip within 2 cm of the central 20–90% of the main lever box
over that span. This is a geometric offline check and offers no
claim about measured contact force.

Both full-size runs' epoch-200 policies were evaluated on the same
256 normal-start doors at seed 42. Update 15 advanced 1/178 grasp
entrants, and Update 16 advanced 0/183. On those recorded states,
requiring the same sensing finger to be within 2 cm of the usable
patch, with the existing base stability, panel limit and three-step
hold, would allow 4/178 and 1/183. Both matched clips show repeated
reaches close to the handle around 2–3 s and 5–6 s, with no visible
panel swing. Use the measurements for contact claims.
[Update 15 clip](../../../DoorOpening/analysis/eureka_u13_reward_review_20261210/update15-epoch200-door0.mp4)
and [Update 16 clip](../../../DoorOpening/analysis/eureka_u13_reward_review_20261210/update16-epoch200-door0.mp4).

**Contact and shaping.** In grasp and unlatch, qualify a finger
only when its measured contact clears the existing force threshold
and that same fingertip is within 2 cm of the trimmed main lever
box in the moving handle frame. Keep the hard chassis stability and
2 N panel-load checks. Keep the 3-step grasp and 8-step unlatch holds,
positive lever-depth and unlocked-latch criteria, and stage timeouts.
The legacy between-tips metric stays available for diagnosis.

Trim the first 20% of the main bar on the stem side and final 10%
on the tip side. With minimal finger-to-patch-box distance
`d_patch`, set `P=1/(1+d_patch/0.02 m)`. The grasp pose term is
`w_grasp * P + grasp_alignment`; the unlatch pose term is
`4 * P + press_alignment`. Replace fixed-point engagement and
contact counts with patch-localized proximity and confirmed sensing
fingers. Keep their existing coefficients. The early swing engagement
taper remains and uses the same proximity. This candidate uses
Update 15's zero settled-press weight to isolate the contact redesign.

**Matched weights.** Vision5 uses `w_grasp=4`; Vision9 uses
`w_grasp=6`. Both snapshots share the exact SHA-256 of environment
source, configuration and wrist calibration. Use 16,384 training
environments per host with two 8,192-env GPUs, seed 42, 1,024
static calibration targets, no rendered training environments, and
no streamed reference trajectories. Compare grasp entry,
normal-start grasp→unlatch, qualified contact, and later stages at
matched epochs. Watch for contact at the correct part of the lever
and check effect on press depth and panel loading. Training benefit
is untested.

**Replacement.** At about three hours of PPO, Update 15's windows
204–263 and 264–323 produced 26 and 18 unlatch entrants from
roughly 842,000 grasp entrants each. Update 16's windows 200–259
and 260–319 produced 32 and 24 from roughly 844,000 each.
All four windows had zero swing entrants and 48.00-step
normal-start mean length. Raw returns rose modestly without
stage progress. The stage rarely activated, so this does not
establish whether the settled-press term helps after grasp.
Both latest complete checkpoints were verified and archived at
saved epochs 308 and 311, respectively, on their original hosts.
Both ranks of each old run stopped. Each Update 17 launcher
passed a 32-episode smoke test before starting at 11:02:42 a.m. ET
on December 11, 2026. Both completed the first PPO epoch after
scene initialization, and both logged a live W&B run. Vision5 uses
[grasp patch weight 4](https://wandb.ai/peiqiliu/dooropening_ereka/runs/6nl7cwf0).
Vision9 uses
[grasp patch weight 6](https://wandb.ai/peiqiliu/dooropening_ereka/runs/imht7jxy).

### Update 17 follow-up on the unlatch end pose

Vision9 weight 6 epoch 100 reached pregrasp on 200/256 normal
starts, grasp on 186, and unlatch on 40, with no swing. During
unlatch, 39/40 had one qualified fingertip contact at least once.
Only 3 cleared the actual positive latch threshold. The median peak
angle was 6.2 degrees against a median 49.0-degree threshold. Four
unlocked at least once, and two met the full transition gate for at
least one frame. None held unlock plus press depth for eight steps
even with chassis and contact requirements removed. The wrist pose
experiment therefore targets press depth as well as contact retention.

On 256 geometry-identical 1,440-frame DeepMimic references, the saved
unlatch endpoint has a median positive lever angle of 0.905 rad and
zero panel angle. The analysis used the recorded `panda_hand` pose,
mirrored Panda finger travel, and URDF forward kinematics through door
and handle joints. At the endpoint, no fingertip was within 2 cm of
the full main lever. The median gap to the usable lever patch was
7.30 cm (P10–P90 5.26–9.20 cm). Of 194 references approaching within
2 cm between pregrasp and unlatch completion, none did so while their
recorded lever angle was positive. The legacy full-press wrist
orientation was 117.9 degrees from the saved reference orientation.

For a candidate end-pose term, preserve the calibrated endpoint
orientation and translate the wrist so its nearest fingertip meets the
closest point of the usable lever box. Measure this offset in the
moving lever frame. The projected translation was about 7.3 cm
(median); the median components in door-root axes were −0.8 cm,
−5.6 cm, and +4.2 cm. With the saved robot base pose and Panda joint
limits, position and orientation IK reached the corrected target to
within 1 cm and 10 degrees on all 256 doors. The median largest change
in any arm joint was 0.144 rad. This is a geometric feasibility
check. Coupled contact and collision clearance require simulation
validation before this term enters full training.

The tentative test replaces the legacy press-orientation term in
unlatch with a soft calibrated end-pose term. For wrist position error
`d` (m) and quaternion geodesic error `theta` (rad), use
`0.5 / (1 + d / 0.05) + 0.5 / (1 + theta / 0.35)`.
Multiply by `0.25 + 0.75 * P`, with existing fingertip patch
proximity `P`, and test weights 1 and 2 once capacity is available
and the physical press diagnosis supports the change. The contact
test allows either single sensing fingertip on the usable main
lever. The measured contact, panel force, base stability, mechanical
unlock, press depth, and hold checks remain distinct from soft pose
scoring. Compare press depth, mechanical unlock, full hold and
swing entry in normal starts before promoting the variant.

Vision5 weight 4 continued to improve on unlatch entry, reaching
60.88% of normal starts in epochs 249–278. That window had zero
swing transitions. The preceding window had one. A normal-start
rollout of saved epoch 263 on the first fixed door
(`scratch_door__rnd_00`) shows repeated lever approaches and
intermittent handle movement with no visible panel swing.
[Vision5 epoch 263 rollout](/home/peiqi/peiqi/DoorOpening/analysis/eureka_u13_reward_review_20261210/update17-w4-epoch263-vision5.mp4).

## Update 18: Soft unlatch wrist endpoint

Vision5 Update 17, contact weight 4, improved from 33.59% to
47.08% unlatch entry across the windows ending at epochs 157 and 187.
Vision9 weight 6 fell from 1.34% to 1.16% across the windows ending
at epochs 166 and 196 (5,158/386,074 and 4,444/384,658). Normal-start
length fell from 48.47 to 48.41 policy steps and swing entry remained
zero. The higher weight was retired at epoch 197 after 112 minutes
of PPO. Its saved checkpoint was loaded on CPU and archived on
Vision9 before both ranks stopped. Vision5 continues at weight 4.

Vision9 Update 18 uses the weight-4 grasp baseline, endpoint-pose
coefficient 1, the 1,024 matching calibrated door targets, and the
same start distribution and gates. The endpoint's pose is expressed
in the moving handle frame. It replaces the legacy press orientation
score with the contact-weighted position and orientation term above.
The existing positive press peak and continuous hold rewards still
apply. The contact gate accepts either single sensed tip in the patch.
Across all 1,024 archived reference targets before correction, just
one endpoint placed a tip within 2 cm of the patch. Across 32 physical
smoke episodes through the new reward code, 28 reached grasp and 8
entered unlatch using the saved Update 17 policy. This verifies
simulation and gate execution. Learning and contact clearance at the
corrected endpoint still require evidence.

Full training launched at 1:17:22 p.m. ET on December 11, 2026,
with 16,384 simulation environments, 8,192 per GPU. Both ranks
initialized and PPO completed epoch 2. [Vision9 Update 18 on W&B](https://wandb.ai/peiqiliu/dooropening_ereka/runs/bl2u1xdi).

The first Vision9 PPO review found 12 swing entries in epochs
38–77, then 1,052 in epochs 78–117 (0.249% of normal starts and
0.785% of unlatch entrants). Mean normal episode length rose from
38.36 to 58.26 steps. No episode reached block. Vision5 Update 17
weight 4 had one swing in epochs 300–339 despite unlatch entry
rising from 65.09% to 74.54% across the latest two 40-epoch windows.
Both runs continued after this check.

The same 256-door normal-start diagnostic at Update 18 epoch 100
reached unlatch on 118 doors. Of those, 103 cleared the mechanical
threshold, 106 unlocked, and 10 passed the complete hold into swing.
Median peak lever angle was 55.1 degrees against a 50.0-degree
median threshold. Holding unlock and press depth alone for eight
steps passed on 89 doors. Dropping chassis stability alone admitted
65, compared with 21 when dropping fingertip contact alone. The
compared Update 17 epoch 100 diagnostic used weight 6 in grasp,
so this cross-run comparison also includes that grasp-weight change.

Vision9 epochs 134–173 reached swing on 17,025 / 269,313 normal
starts (6.32%) and block on 7. The preceding 40 epochs reached swing
on 2,950 / 358,716 (0.82%) and block on 3. Vision5's grasp-weight-4
control reached unlatch on 85.50% of normal starts in epochs
353–392 but had zero swings. A later checkpoint diagnostic on
the control and an isolated endpoint-weight-2 smoke test were queued.

At 4 hours 10 minutes of PPO, Vision5's Update 17 weight-4
control had zero swings across 542,526 unlatch entrants (epochs
340–419). Its epoch-400 diagnostic had 86 unlatch entrants,
11 actual positive latch-threshold crossings, and zero swings on
the same 256-door suite. Median peak lever angle was 41.4 degrees.
Dropping contact alone or stability alone each still yielded zero
full holds. Dropping press depth and unlock yielded 72 holds.
Vision9 Update 18 weight 1 reached swing on 56,373 / 217,255
normal starts (25.95%) in epochs 164–203, with 21 block and
4 enter transitions and zero traversal.

The Vision5 control stopped at live epoch 420. The CPU-verified
epoch-400 checkpoint was archived before both ranks stopped.
After a 32-door smoke test with 13 unlatch entrants, Vision5
restarted with Update 18 at endpoint weight 2 at 3:35:12 p.m. ET.
The new run uses 16,384 simulation environments, 8,192 per GPU,
and the same weight-4 grasp and calibration as Vision9 Update 18
weight 1. Both launch with fresh training and the same seed.
The sole reward coefficient difference is the endpoint weight.
Vision5 verified both 8,192-environment ranks and completed PPO
epoch 2. [Vision5 Update 18 weight 2 on W&B](https://wandb.ai/peiqiliu/dooropening_ereka/runs/s0py9bjr).

### Update 18 swing diagnosis

Vision9 weight 1 reached swing on 111,418 / 157,980 normal
starts in epochs 197–236. Eight reached block and two reached
enter. In an independent 256-door normal-start rollout of epoch
237, 49 entered swing. None subsequently re-locked. Median peak
panel opening was 0.0047 rad, only one reached 0.15 rad, and the
largest opening was 0.242 rad. The swing gate requires 1.05 rad
and finger contact. This checkpoint's failure is almost entirely
before enough panel rotation to test that gate.

At 0.53 s after transition, 87% of swing entrants still had
finger contact, median retreat was 4.3 cm, and median panel
angle was effectively zero. At 1.0 s, retreat had reached only
6.7 cm while lateral drift had reached 6.4 cm. Median error to
the existing live-lever X stance target was already zero at
that time. At 4 s, median retreat was 10.4 cm, lateral drift
16.3 cm, yaw rotation −0.58 rad, and 59% still touched the lever.
Contact loss compounds the problem, but the panel generally
fails to get moving while the hand is still close and touching.
The simulated latch remains released until reset.

A second pass of the same epoch 237 checkpoint measured the summed
fingertip force on the handle. During 3,437 touching frames the
median net force magnitude was 70.6 N, while its median door-frame
pull-axis component was only −0.05 N. The median approximate signed
opening moment about the hinge was −0.84 Nm. Positive moment over
0.1 Nm occurred in 51.8% of frames with opening velocity at least
0.01 rad/s, versus 21.5% of stalled frames. The torque estimate
uses the hinge-to-handle link origins and therefore omits the
individual force application offsets. The sampled median unlocked
panel gains were 96.5 Nm/rad stiffness, 34.9 Nm·s/rad damping,
and 25.1 Nm effort cap. These are concurrent observations from
one checkpoint. Trialing retreat guidance and positive pull
direction is more directly supported than increasing contact
force magnitude.

In 256 matched DoorMimic references, the chassis retreats a
median 11 cm by 0.15 rad of opening, 18 cm by 0.25 rad, and
64 cm by 1.05 rad. The lever stays pressed to a median 0.90 rad
through early opening. The previous successful position teacher
also retreated 18 cm by 0.29 rad and 64 cm by 1.08 rad, and maxed
out at 1.57 rad. Its initial yaw motion was briefly positive,
then −0.31 rad at 1.08 rad, compared with −0.64 rad in the
references at 1.05 rad. The common behavior is substantial
retreat with retained early purchase, and less lateral motion
in the direction used by the current Update 18 failures.
[Historical successful teacher rollout](/home/peiqi/peiqi/DoorOpening/analysis/base_position_teacher_2048env_per_gpu_recess_20261024/eval16/teacher_effort30_full_rollout.mp4).

A prospective swing-only change is to replace the closed-panel
stalling stance score with a small look-ahead retreat target and
retain the panel-angle reward. At swing entry store the robot's
door-frame base X, and compute retreat `r = x_entry − x`. The
initial target is `r_target = min(0.65, 0.12 + 0.50 * opening)` m.
Candidate soft score `0.75 * exp(-abs(r - r_target) / 0.15)`, with
a penalty only for large premature lateral drift and no fixed yaw
target. Use qualified one-tip proximity as the early pull support.
Only consider rewarding positive hinge force after checking its
sign against actual panel motion and measuring contact direction
on the same checkpoint. The unlatch reward and hard gates can
remain as the matched baseline.

A later Vision9 rollout from the latest complete saved checkpoint
at capture, epoch 386, reproduces swing entry on door 279 with the
camera focused on that scene in the original 256-door batch.
The lever rotates, but the panel stays near closed, and the rollout
ends before block. Training continued during capture.
[Vision9 Update 18 epoch 386 swing example](/home/peiqi/peiqi/DoorOpening/analysis/eureka_u13_reward_review_20261210/update18-w1-epoch386-swing-door279.mp4).

### DoorMimic-aligned timeout tuning

The 1,440-frame Vision9 cross20 reference runs for 36 s at 40 Hz, or
540 policy steps at 15 Hz. The new caps total 610 steps (40.7 s).
The stage boundaries use median keyframes from 32 of the 1,024 saved
references. The opening reference segment covers both approach and
pregrasp, so those share its budget with a few extra steps for approach.
Enter includes the panel maneuver and initial traversal setup.

| Stage | Approach | Pregrasp | Grasp | Unlatch | Swing | Block | Release | Enter | Traverse |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Policy steps | 20 | 14 | 14 | 36 | 82 | 55 | 73 | 237 | 79 |

These caps apply to new launches. Unused steps still carry forward.
The historical Update 8 run used the appendix budgets.

## Appendix: Exact reward specification and changes

The implemented equations below describe the combined Updates 1 and 2
tested on the laptop and on vision5.

### Notation

Updates 1 and 2 use the live lever anchor. From Update 3, early stages use the closed-handle anchor and swing uses the live lever. All positions are in meters and angles in radians. `clip(z)` clips to
[0, 1], and `I(condition)` is a binary indicator.

| Symbol | Definition |
|---|---|
| `d, a` | Pad-to-lever distance and alignment `clip(1 - abs(dot(bar_axis, jaw_axis)))` |
| `r, u` | Lever reach `1/(1+6*d)` and aligned reach `exp(-d/0.075)*(0.5+0.5*a)` |
| `n, c, b` | Number of lever-contacting fingers, `I(n>0)`, and `I(n=2)` |
| `h, j` | Cosine of chassis yaw relative to spawn, and maximum absolute arm joint error from rest |
| `p, q` | Normalized lever press `clip(handle_angle / max(latch_threshold, 0.05))` and panel opening `clip(panel_angle/1.05)` |
| `x, y, B` | Base position in door axes relative to the closed panel center, and binary chassis-panel contact |
| `e_pre` | Norm of pad error (lever minus pad) minus the door-frame offset `(0.09, 0, -0.07)` |
| `v, e_b` | Base minus stance target in door XY, and its norm. The target is lever-anchor XY minus `(0.72, 0.25)` |
| `S, Sx` | Stance scores `exp(-e_b/0.18)` and `exp(-abs(v_x)/0.18)` |
| `E, T` | Handle engagement `u*(0.35+0.65*b)` and early-pull taper `clip((0.50-panel_angle)/0.20)` |
| `H, X` | Handoff proximity `1/(1+3*norm([x+0.35,y]))` and exit progress `clip(1-max(0,0.40-x))` |

### Common reward, gate definitions and timeouts

- `G`: both fingers contact the lever, `a>0.35`, and `d<0.06 m`.
- `A`: `0.12*u+0.05*n+0.25*b`. Direct rewards apply on nonfailure steps.
- `press_gain`: new normalized depression peak in grasp, with lever
  contact, `d<0.08 m`, and no failure.
- `e_top`: norm of pad error minus `(0.045, 0, -0.08)` m in door axes.
- Facing: yaw within 45° of spawn. Settled: base XY speed ≤0.10 m/s and
  yaw speed ≤0.20 rad/s. Stance ready: both XY errors below 0.13 m.
- Inside jambs: `abs(y) < half_panel_width - pull_edge_clearance`.
- Stage budgets in order: 75, 60, 90, 75, 135, 90, 120, 210, 120 policy
  steps. The episode cap is 975 steps. The latest pipeline carries unused
  stage time forward. Explicit failure ends the episode on jamb bypass,
  early crossing, workspace escape, or invalid state. Timeout and success
  also end the episode.

Each step pays `20 * (Phi_s(current) - Phi_s(previous))` using the stage
active at the start of the step. The new stage's score sets the next
baseline at a transition. On nonfailure steps, the direct term
`0.12*u + 0.05*n + 0.25*b` has weight 1 in grasp and unlatch and `T` in swing. Event rewards are +12 per
transition, +80 for traversal success, and −12 for explicit failure.
The action and contact penalties are subtracted at every step. Episode
return is the sum of these step rewards.

| Penalty | Configured multiplier | Effective multiplier after global 0.05 |
|---|---:|---:|
| Arm joint limits | 40 | 2 |
| Self-collision | 10 | 0.5 |
| Chassis-door contact | 40 | 2 |
| X5-door contact | 40 | 2 |
| Franka-box-door contact | 0 | 0 |
| Squared action magnitude | 0.1 | 0.005 |
| Squared action jerk | 0.8 | 0.04 |

From block onward, intentional chassis-panel contact is excluded from
the chassis-door penalty. Invalid rewards fall back to the finite failure
reward. See [reward implementation](../../source/DoorOpening/tasks/dooropening/multi_dooropening_env.py)
and [configuration](../../source/DoorOpening/tasks/dooropening/multi_dooropening_env_cfg.py).
