# RL experiments and engineering notes

## Project objective

Train a continuous-control policy to survey a bounded field while avoiding trees and completing the coverage map. The near-term goal is to finish the simulator and build a reproducible evaluation baseline. The broader goal is to show that a reusable quadrotor simulator and an RL policy can handle a substantial survey task, then connect that system to ROS 2, perception, and the custom aircraft.

The task considers a field complete when every in-boundary grid cell has coverage confidence above 0.95. The stated simulation target is fewer than 10% crashes, with below 1% as an aspirational target. The current results do not meet that target.

The Holybro-style model is the current example. Matching the simulator to the custom aircraft is deferred until its measured specifications are available. Simulation results alone do not establish real-flight reliability.

## Current implementation snapshot

These values describe the source as checked on 2026-12-29; individual checkpoints may have been trained from earlier configurations.

### Environment and observations

- The training field is a single fixed quadrilateral. The policy receives target offsets and state/sensor values, not the field polygon itself.
- The field is represented by a 3 m grid. Batched environments share a rectangular grid shape; cells outside each polygon are masked by `inside_cells`.
- The grid randomizes terrain amplitude from 0 to 5 and spatial frequency from 1/40 to 1/10 on reset.
- Each episode samples between zero and the current obstacle cap. The training script currently starts at 15 and targets a maximum of 120. Recent completion above 50% advances the cap by 15, up to 120.
- Observation size is 71: target offset (2), elevation/ceiling (2), rotation matrix (9), body-frame linear velocity (3), angular velocity (3), previous action (4), and 48 LiDAR proximity sectors.
- LiDAR encodes clear space as 0 and proximity to the crash radius as 1. LiDAR observations are excluded from `VecNormalize` statistics.
- Actions are four continuous values in [-1, 1]: collective thrust and roll, pitch, and yaw body-rate commands. The body-rate commands are scaled by 6 rad/s.
- The simulator runs at 50 Hz. Episodes end on full coverage, collision, leaving the geofence, or the 6,000-step limit.
- The camera model updates coverage confidence. Object detection and area coverage are separate: observing a cell can increase coverage confidence without detecting a tree.

### PPO training configuration

The current training entry point uses Stable-Baselines3 PPO with ReLU activations, 100 environments by default, and CPU inference/training. New survey models use separate 256-by-256 policy and value MLPs with entropy coefficient 0.006 and gamma 0.999. New hover models use separate 64-by-64 MLPs with entropy coefficient 0.003 and gamma 0.99. Both use 2,048 rollout steps per environment, batch size 512, 10 epochs, learning rate 1e-4, clip range 0.2, value coefficient 0.5, and max gradient norm 0.5. `train_drone.py` currently requests 20M timesteps per `learn()` call. When loading a checkpoint, the saved policy architecture and training state are used; the new-model architecture settings do not replace them.

### Dynamics and randomization

Nominal parameters include mass 2.0 kg, body drag coefficients `[0.1, 0.1, 0.2]`, 8.55 N maximum thrust per motor (34.2 N total), 0.25 m arm length, 0.03 s motor time constant, and 6 rad/s rate scale. The model uses a rate PID controller, first-order motor lag, and a desaturating mixer. Hover thrust is reset using the sampled mass.

For survey training, after the obstacle curriculum reaches its maximum cap, the current code enables domain randomization. For hover training, the callback enables it after the rolling episode success rate reaches 70%. At each subsequent randomized environment reset, it samples:

- Mass independently per environment from 1.4 to 2.6 kg (±30% around 2.0 kg).
- Each drag coefficient independently by ±30% around its nominal component: x/y 0.07–0.13 and z 0.14–0.26.
- Initial XY offset and yaw, as part of the existing reset randomization.

The sampled mass and drag are held for that episode. Inertia, motor time constant, mixer coefficient kappa, arm length, and motor maximum are not randomized. Kappa randomization was deferred because it would require changing the shared mixer; yaw behavior looked acceptable in the current simulator. Motor lag and inertia were also left fixed because their effects were uncertain and the priority was to test modest mass/drag variation first.

The reason for starting with mass and drag was to test robustness to plausible model error without randomizing every parameter. The working hypothesis was that a policy trained across slightly different inertial responses might choose more conservative motion, even if it became slower. This is a hypothesis, not a guaranteed effect. Generic observation noise was not added; state estimates are treated as simulator truth for now, with sensor-specific uncertainty left for later work.

The domain-randomization motivation came from the developer's reading on randomized robot dynamics, including reports that robustness may increase while speed or aggressiveness decreases. No exact paper parameter set was copied. The current implementation uses ±30% after curriculum completion; earlier experiments also tested smaller ranges.

## Design decisions and experiments

### LiDAR encoding

The earlier range encoding mapped sectors across approximately -1 to 1. The concern was that distant/clear sectors could still produce nonzero inputs while values near the encoding midpoint produced little direct input signal. The current encoding is obstacle proximity in [0, 1]: 0 means clear, and larger values mean closer obstacles.

The functional-spec notes report a matched evaluation of 256 fixed fields: proximity encoding achieved 71% deterministic completion versus 44.5% for the earlier encoding; reported tree-crash fractions were 27% versus 48%. Gradient observations also showed weaker LiDAR weight growth with the earlier encoding. This is consistent with the intended sparse, obstacle-conditioned signal, but the weight trend alone does not prove causation.

### Observation and coverage design

- A redundant 24-value `CELLS` observation block was tested and removed. The reported value-network diagnostics showed declining `CELLS` weights, weaker XY value weights, and worse value fit when it was present.
- Coverage confidence represents whether an area has been observed. Object detections are not currently given a separate reward. The decision was to avoid encouraging the policy to spend time in object-rich areas at the cost of completing coverage.
- The simulator includes camera occlusion from tree trunks. Occlusion made the task harder and slower, but is retained because it better reflects the survey problem.
- The target is the nearest unfinished cell considered viewable by the camera model. The policy receives the current target offset rather than the full map or polygon.

### Reward and episode outcomes

The reward centers on new coverage and information gain, with target-distance shaping. Smaller penalties discourage linear/angular speed, imminent tree impacts, and excessive action changes. Completion receives a positive terminal reward; collisions and leaving the operating area receive a large negative terminal reward. An incomplete timeout receives zero terminal reward.

The time-to-collision term is intended to warn the policy before impact. The developer's observation is that LiDAR provides the warning; momentum during turns may still contribute to tree crashes because angular velocity is only lightly penalized. Mass and drag variation were chosen partly to test whether learning across different momentum/drag responses changes those failures. This is a hypothesis, not a confirmed explanation.

### Mixer and rate scale

- Per-motor clipping was replaced with a desaturating mixer that prioritizes roll/pitch, shifts collective thrust to fit motor bounds, then uses remaining authority for yaw.
- The PX4-style mixer was retained for the hardware direction, although reported completion was modestly below the old-mixer best.
- A 3.5 rad/s rate scale reduced saturation but reportedly harmed recovery and exploration, with elevated ground crashes. The scale returned to 6 rad/s.
- Entropy coefficient 0.006 was retained for the survey policy. The developer observed more conservative behavior with added policy entropy/noise in prior experiments. That observation motivates monitoring policy std, but std is not itself a safety or success metric.

### Polygon variation and grid batching

Random convex-hull polygons were explored: random points were sampled, and only the outer hull points formed the field boundary. The idea was to vary field geometry while keeping the policy's observation focused on numeric state and target values.

The randomized polygon version did not show an obvious performance benefit and made the environment slower to run. Training returned to a fixed quadrilateral. Polygon variety remains an evaluation question rather than a required training feature; the policy is not directly given polygon vertices.

The grid was changed to support batched per-environment polygons using shared maximum row/column dimensions and an inside-cell mask. Reset and indexing work is intended to operate over selected environment indices. The current training script repeats the same quadrilateral across environments, so this does not currently provide field-shape variety.

## Training history and evidence

### Earlier reported comparisons

The functional specification preserves these older results. Exact checkpoint IDs and complete evaluation metadata were not recovered with the previous notes file, so treat them as historical reports rather than newly verified measurements.

| Experiment | Reported result | Decision / caveat |
|---|---|---|
| Proximity LiDAR vs. earlier -1 to 1 encoding | 71% vs. 44.5% deterministic completion on 256 fixed fields; 27% vs. 48% tree-crash fraction | Keep proximity encoding; the result supports, but does not prove, the sparse-signal explanation. |
| PX4-style desaturation, 6 rad/s, entropy 0.006 | 65% deterministic completion, 53% stochastic completion, 27% tree crashes, 5.5% ground crashes | Retained for the PX4-aligned direction; reported below the old-mixer best. |
| Old mixer with occlusion and entropy 0.006 | 71% deterministic completion, 61% stochastic completion | Earlier best, but not the selected PX4-style mixer. |
| 3.5 rad/s rate scale | Training reportedly stalled at the 60-tree cap and had elevated ground crashes | Reverted to 6 rad/s. |
| Reintroducing `CELLS` observations | `CELLS` value weights declined; XY value weight and value fit reportedly worsened | Removed the extra 24 values. |
| Older best-policy rollout evaluation | 11 tree crashes were noted in a 25-rollout evaluation | Polygon contribution was uncertain; fixed polygon was retained after randomized polygons showed no clear benefit. |

### 10% mass/drag randomized run: 0 to 80.28M steps

The saved training logs show a poor early snapshot followed by substantial recovery. At about 14M steps the curriculum was still at 15 obstacles, completion was around 1%, and ground crashes dominated that short window. Later windows improved, so that early snapshot was not representative of the full run.

The following are averages of logged training rollout windows, not held-out evaluation results:

| Training window | Mean completion fraction | Tree-crash fraction | Ground-crash fraction | Mean policy std | Curriculum cap |
|---|---:|---:|---:|---:|---:|
| 40–50M | 43.1% | 36.6% | 13.2% | 0.956 | about 108 |
| 50–60M | 48.9% | 31.5% | 11.0% | 0.886 | about 123 |
| 60–70M | 48.3% | 38.4% | 7.9% | 0.838 | 125 |
| 70–80M | 49.2% | 37.7% | 7.8% | 0.816 | 125 |

Interpretation: the run reached the maximum obstacle cap, completion improved from the 40–50M window, ground crashes declined, and std fell. Tree crashes did not show a sustained decline after the 50–60M window, and completion was roughly flat around 49% over the final 20M. This supports “some training outcomes improved, while tree avoidance plateaued”; it does not establish that further training cannot help.

### 30% mass/drag run: `older_models/30_domain_rando`

This separate 60M run trained from scratch with 30% mass/drag variation. It only advanced the obstacle curriculum to 60, unlike the longer smaller-randomization run above. In the final 10M window, the logged means were 42.5% completion, 48.5% tree crashes, 6.4% ground crashes, 2.7% timeouts, and policy std 0.659. The run did not reach the 120-object cap. This records the observed result; it does not establish whether randomization magnitude alone caused the cap plateau.

Gradient archives are available only through about 35M steps. Across those snapshots, actor update ratios declined but remained nonzero; the first policy-layer LiDAR weight and gradient magnitudes increased. These diagnostics show ongoing updates through 35M, not whether updates after 35M would improve evaluation performance.

The TensorBoard `train/std` value is a training-policy statistic. `test_drone.py` calls `model.predict(..., deterministic=True)`, so that evaluation uses the policy mean and does not inject sampled action noise. The evaluation rollouts vary because the environment resets with different seeds and obstacle layouts.

### Evaluation records

A historical 25-rollout result was reported as 12 complete, 9 tree crashes, 1 ground crash, and 3 timeouts. Those rollout archives were found under an older checkpoint output folder; they should not be attributed to the newer clearance-threshold run.

The current `test_drone.py` configuration uses a fixed quadrilateral, five environment seeds, and deterministic policy actions. Its default is one rollout per seed (five episodes total); `--rollouts 5` requests 25. It constructs the evaluation environment with `init_objs=45` and `max_objs_target=120`. The rollout script does not call the training curriculum callback, so these evaluations stay at the initial 45-object cap. Each `.npz` stores state trajectories, attitudes, confidence, obstacles, and LiDAR values; termination reasons are printed to the console rather than saved in the archive.

The latest five saved deterministic trajectories are under `saved/modified_ground_wawa/`. Their centroid Z traces rise from the low spawn to roughly 3–6 m above the NED origin and do not show the repeated near-ground flight seen in earlier tests. This visual observation is not a 120-object evaluation and does not by itself measure the clearance of every airframe part.

### Staged ground-clearance threshold run: `modified_ground_wawa`

The newest training change replaces a fixed 0.1 m crash threshold with a takeoff grace period followed by a higher minimum body-clearance threshold. `environment/env.py` uses 0.1 m for the first 100 episode steps, then 0.5 m from step 101 onward. At the simulator's 0.02 s timestep, the grace period is 2 seconds. The compared observation is the calculated lowest clearance after accounting for terrain-relative AGL and the attitude-dependent arm/landing-gear drop; this is a termination boundary, not a commanded constant flight altitude.

The reason for the change was to let the drone lift off from its low spawn without immediately failing, then require more clearance for the rest of an under-canopy survey. The priority here is a safer flight margin over maximum speed. The 0.5 m value is a simulator test constraint, not a claim about a real aircraft's exact safe clearance.

This run was trained from scratch to 60M steps with an obstacle cap of 120. The saved TensorBoard log first records cap 120 at 27.24M steps; domain randomization is enabled at the maximum cap, so the latter part of the run uses the current ±30% mass and drag ranges. These are logged training rollout-window means, not held-out evaluation statistics:

| Training window | Completion | Tree crashes | Ground crashes | Timeouts | Mean policy std | Obstacle cap |
|---|---:|---:|---:|---:|---:|---:|
| 40–50M | 55.8% | 32.5% | 7.9% | 3.8% | 0.688 | 120 |
| 50–60M | 52.8% | 35.1% | 10.6% | 1.4% | 0.656 | 120 |

The final logged point is at 60.0064M steps. Across the latest training window, ground crashes remain much lower than in the early clearance experiments, while tree crashes remain the largest failure category. In the five saved deterministic rollout traces, the drone appears to climb and stay above its earlier near-ground band. The run therefore supports the intended clearance improvement, but does not establish low overall failure rates or solve tree collisions.

### Ground-return LiDAR survey run: `floor_lidar_best_wawa`

The LiDAR measurement was extended to compare obstacle returns with returns from sampled ground points. The nearer return is kept for each sector, allowing the simulated 2D scan to report the ground when the rotated scan plane intersects terrain. This was added because the ROS/Gazebo LiDAR sees the ground during attitude changes, while the earlier survey simulation only measured obstacles.

The run trained to 60M steps and reached the 120-object cap at 17.82M. These are averages of logged training rollout windows:

| Training window | Completion | Tree crashes | Ground crashes | Timeouts | Mean policy std | Obstacle cap |
|---|---:|---:|---:|---:|---:|---:|
| 40–50M | 59.4% | 34.7% | 5.4% | 0.5% | 0.687 | 120 |
| 50–60M | 56.1% | 37.9% | 5.9% | 0.2% | 0.678 | 120 |

The developer reported 22 completions and 3 crashes in a 25-rollout deterministic evaluation; the crashes were 2 tree collisions and 1 ground collision. This was the best reported deterministic survey evaluation at that point. The evaluation used the test script's initial 45-object cap, not the 120-object training cap. The training windows show lower ground-crash fractions than the preceding staged-clearance run, while tree collisions remained substantial. The rollout result and training-window percentages are different measures and should not be compared as if they were the same sample. This run preceded the thrust-matched change and used the earlier 40 N total thrust limit.

### Thrust-matched survey run: `updated_thrust_wawa`

The simulated maximum collective thrust was reduced from 40 N to 34.2 N total (8.55 N per motor) to match the ROS/Gazebo X500 thrust limit. The survey policy was retrained with the updated limit. The run reached the 120-object cap at 21.30M steps and continued to 60M, with mass and drag randomization enabled after the curriculum reached its maximum cap.

The final 10M training window averaged 55.8% completion, 35.2% tree crashes, 9.0% ground crashes, and 0.1% timeouts, with mean policy std 0.690. The developer reported 20 completions out of 25 deterministic evaluation rollouts, slightly below the preceding ground-return LiDAR result of 22/25. This evaluation also used the test script's initial 45-object cap, not the 120-object training cap. This is a useful hardware-thrust-matched result, but the comparison is not a controlled ablation: training and evaluation outcomes vary, and the 25-rollout evaluations are finite samples.

### Hover-control experiments

Hover is tracked separately from surveying. Its environment has no coverage map or obstacle task: it asks the drone to hold a fixed target near `(0, 0, -5)` for up to 2,000 steps. Completion is assigned when the final 3D position error is below 0.5 m and the episode has not crashed. A timeout is not given a crash penalty; it misses the additional completion reward. Thus the timeout fraction describes final target tolerance, not a crash rate.

The earlier `B88` hover model used the survey-sized 256-by-256 policy/value networks and entropy coefficient 0.006, and trained for 20M steps. Its training log ended with mean episode reward about 1,922, mean episode length 2,000, and `train/std` about 1.80. Five saved deterministic trajectories reached the 2,000-step horizon and finished close to the target. The high training std describes the sampled policy distribution; it does not mean the deterministic mean failed to hover.

The later `new_hover_wawa` run used 64-by-64 policy/value networks and entropy coefficient 0.003, also for 20M steps. `ConfLogger` was enabled for hover so its curriculum callback could turn on the existing ±30% mass/drag randomization after the rolling success rate reached 70%. The completion fraction briefly reached 75.2% around 13.3M steps, so the threshold may have been crossed; the run does not log the randomization activation flag directly. At the final logged point, the rollout window was 61.5% complete, 38.5% timed out, and about 1% crashed, with mean policy std about 1.00. The timeouts survived the episode and ended outside the 0.5 m final-position radius. The altered network, entropy coefficient, and possible domain randomization changed together, so their separate effects are not isolated by this run.

### Saved-policy notes

The developer identified `desaturated_wawa` as the prior fixed-polygon best-policy run. Other saved policies, including `best_wawa`, `best_wawa_conserve`, `cells_wawa`, `wawa_lidar_weirdnorm`, and `wawa_hover`, were retained mainly for comparisons, gradient/weight-flow visualizations, or earlier experiments. Do not infer their complete training configurations from their folder names alone.

Two additional archived folders, `saved/desat_DR_newground_wawa/` and `saved/aac78724-21aa-4eb8-9507-b25c5bac0810/`, contain 60M TensorBoard runs. Their exact changed settings are not recoverable from the folder names and logs alone, so they are not presented as controlled experiments or assigned causal conclusions here.

## Current decisions and remaining work

1. Continue integration testing of the trained policy in the ROS 2/Gazebo pipeline and verify observations, commands, and failure behavior there.
2. Keep the staged body-clearance boundary and assess it in the intended setup; the objective for the forest-canopy task is a safe flight margin before optimizing speed.
3. After the integration checks, use crash trajectories to investigate the remaining tree-collision rate, including the developer's momentum/turning hypothesis. Do not infer from aggregate crash counts alone that the LiDAR failed to warn the policy.
4. Add action latency and sensor update timing when the ROS 2 and sensor rates are settled.
5. Increase terrain variation toward moderately hilly ground and consider a Perlin-based canopy map for tree leaves.
6. Test whether field-polygon variety changes evaluation outcomes before adding it back to training.
7. Add and evaluate the vision model, geotag detections, and produce the survey output.
8. Calibrate the dynamics for the custom drone after its hardware specifications are measured.

Normalization cleanup is deferred: LiDAR is currently excluded from `VecNormalize`, while other observation groups use running normalization. The training normalization file must stay paired with its policy checkpoint during evaluation and continuation.

## Source and artifact map

- `drone/drone.py`: dynamics, motor mixing, reset and mass/drag randomization.
- `environment/env.py`: shared vector-environment interface and common drone state.
- `environment/survey_env.py`: survey observations, reward, termination, LiDAR and obstacle curriculum.
- `environment/hover_env.py`: separate fixed-target hover task and reward.
- `environment/grid.py`: polygon grid, terrain, objects and coverage confidence.
- `train_drone.py`: PPO configuration and training entry point.
- `test_drone.py`: deterministic multi-seed evaluation and rollout archives.
- `FUNCTIONAL_SPEC.html`: visual system description and design rationale.
- `saved/`: model archives, normalization statistics, TensorBoard data, gradient snapshots and rollout outputs. Match every reported result to the exact model archive and normalization file.

## Setup notes from earlier runs

- The `cv2` import issue came from invoking a different Python interpreter than the active Conda environment. Using `python -m pip` and `python -m ...` with the intended environment resolved the mismatch.
- PPO was configured to write TensorBoard logs; training raised an import error until TensorBoard was installed in that same environment. `requirements.txt` now lists both OpenCV and TensorBoard.
