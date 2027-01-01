# Motion Workshop

Can a robot arm learn from a miss? Ask it to reach point **A**. If the fingertip ends up at **B**, keep the commands and teach the network how to reach **B**. Next time someone asks for a point near B, the arm already has a useful example.

**[Open the 3D demo](https://dlesserko.github.io/motion-workshop/viewer.html)** · [Try six ways to reach one point](https://dlesserko.github.io/motion-workshop/viewer.html#trajectories) · [Training report](https://dlesserko.github.io/motion-workshop/report.html) · [Download the demo](https://github.com/Dlesserko/motion-workshop/archive/refs/heads/master.zip) · [Arm replay](docs/motion-workshop.gif) · [Character replay](#arm-reaching-on-a-character) · [Read the training code](learning.py)

For offline playback, unzip the project and open **`viewer.html`** in a WebGL browser. Playback needs no Python installation or CUDA. Open **`report.html`** to explore the learning curves.

![Two three-link arms reaching for the same red target through all 23 training stages](docs/motion-workshop.gif)

*Run 1, target 1. The left arm learns from the error relative to the original goal. The right arm learns from the point it actually reached. The replay shows all 23 saved stages from 0 to 268,800 attempts per method.*

## Try the same reach yourself

1. Open **Compare**, choose **Run #1** and **Target #1**, and select **0 attempts**. Both networks make the same first movement because they start with the same weights.
2. Choose **Loop all stages** and press **Play**. The red sphere marks the requested point. The dark ring tracks the index fingertip. Drag with the left mouse button to orbit both views, use the right button to pan, and scroll to zoom.
3. Pause at **12,800 attempts**. The left arm misses by 18.4 cm and the right by 5.5 cm. Both miss the 5 cm tolerance on this target, even though the right arm already hits 59% of the full test set.
4. Jump to **153,600 attempts**. Both hit this target. The left endpoint is 4.5 cm away and the right is 0.4 cm away. Rotate the view to compare the elbow and finger positions. Switch targets to see when the difference holds up.

The six selectable targets are the first six of 256 held-out points. **Distance to target** refers to the current frame and target. **Hit rate** summarizes all 256 endpoints at the selected stage.

## Arm reaching on a character

In this separate experiment, each network controls 37 joint axes from the collarbone to the fingertips. Watch the red target and the cyan fingertip marker as both characters reach for the same six points. Contact can stop the arm before the fingertip reaches its target.

[![Two characters reaching for six targets with their right hands, shown side by side](docs/arm-reaching.gif)](docs/arm-reaching.gif)

The replay shows **run 1 at 115,200 attempts per method**. The hit rates below the characters cover all 256 test targets. At this stage, A hit 48.4% and B hit 85.9%. The **Final A / B** figures in the sidebar summarize all five runs at 268,800 attempts. By then the median hit rates were 85.5% for A and 11.3% for B.

Only the replay of this experiment is included here. The downloadable simulator and the timing results below use the three-link arm.

## How a miss becomes a training example

The network gets the coordinates of a target and issues five commands. Suppose the arm misses to the left. That attempt still tells us exactly which commands took the fingertip to the point on the left. We can use this information in two ways.

**Original goal** estimates how to change the commands to get closer to the requested point. For each target, the trainer tries two opposite random changes to the network's output and measures the squared distance after each reach. The difference between the two errors tells it which direction worked better. Repeating this with different directions estimates the gradient.

**Goal relabeling** keeps both attempts. For each attempt, the trainer feeds the measured endpoint back into the same network as a new target. It asks the network to predict the five commands that produced that endpoint. The difference between those predictions and the saved commands changes the weights.

```python
# Each row represents one attempted reach.
with torch.no_grad():
    commands = (net(features(requested)) + perturbation).tanh()
    reached, _ = arm.reach(commands)

# A second forward pass predicts what to do if asked for that endpoint.
prediction = net(features(reached)).tanh()
loss = (prediction - commands).square().sum(dim=-1).mean()
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

The arm needs no demonstrations or gradients through the simulator. At evaluation time both networks receive the original requested point and use no exploration noise.

### A worked example with one weight

Suppose a network has one weight `w = 0.2` and predicts a command with `u = w × g`, where `g` is the requested distance in centimeters. For this example only, assume that one command unit moves the hand exactly 1 cm.

| Step | What happens | Result |
|---|---|---|
| 1. Ask for 50 cm | The network predicts `0.2 × 50`. | Command **10** moves the hand **10 cm**. The original miss is **40 cm**. |
| 2. Relabel the attempt | Treat the measured 10 cm as the goal. Compare it with the distance just traveled. | `10 − 10 = 0 cm`. This comparison alone gives no signal to change the weight. |
| 3. Ask the network for 10 cm | Keep the weight at 0.2 and run the network again with the new input. | It predicts command **2** because `0.2 × 10 = 2`. |
| 4. Compare commands | The first attempt already showed that command 10 worked. Compare it with the new prediction. | The prediction falls short by **8 command units**. |

**The hand moved once. The network made two predictions.** The first pass and the measured movement gave us the training example `(goal = 10 cm, command = 10)`. The second pass tells us how well the network can reproduce that command. We already measured what happened, so this update needs no second physics simulation.

To see the weight change, hold the recorded goal and command fixed. Use squared error and one step of gradient descent with a learning rate of 0.001.

```text
Loss              L(w) = (10w − 10)²
Gradient       L′(0.2) = 2 × (10 × 0.2 − 10) × 10 = −160
Updated weight   w_new = 0.2 − 0.001 × (−160) = 0.36
```

Ask for 10 cm again and the network now predicts **3.6**. The command error has dropped from **8 to 6.4**. Because this toy model shares one weight across all distances, its prediction for the original 50 cm request also changes from 10 to 18. Those are predictions. We would need another physical attempt to measure the new reach.

The [actual trainer](learning.py) predicts five commands from a 3D position and updates the network with Adam. Here, command values and fingertip coordinates have different units, so keeping the executed commands alongside the measured endpoint matters.

An ordinary miss can supply a precise example for a nearby goal. That helps when similar points can be reached with similar commands. There is a complication. Several different arm poses can reach the same point, and averaging their commands can miss it. The experiment measures how well the networks handle this particular arm and target distribution.

## How much faster did it learn?

In the supplied runs on an NVIDIA GeForce RTX 3090, goal relabeling reached the 80% accuracy threshold **4.10× faster** by median paired time ratio. The corresponding ratio of attempts was **4.25×**. Both ratios use the four pairs in which both networks met the threshold.

| Metric | Original goal | Goal relabeling |
|---|---:|---:|
| Median hit rate after 115,200 attempts | 48.05% | 98.05% |
| Runs meeting the threshold by then | 0 of 5 | 5 of 5 |
| Median hit rate after 268,800 attempts | 90.63% | 98.44% |
| Median of final mean fingertip errors | 2.46 cm | 1.11 cm |
| Runs meeting the threshold by the end | 4 of 5 | 5 of 5 |
| Median training time for the full budget | 11.76 s | 12.26 s |

**The gain was in reaching a useful accuracy earlier.** Running all 268,800 attempts took slightly longer with relabeling. A hit means the index fingertip finished within 5 cm of the requested target. A run meets the threshold at the first of three consecutive evaluations with at least 80% hits. Evaluations are spaced 3,200 attempts apart.

| Run (seed) | Original goal, attempts | Goal relabeling, attempts | Original goal, time | Goal relabeling, time |
|---|---:|---:|---:|---:|
| 1 (11) | Unconfirmed | 41,600 | — | 2.500 s |
| 2 (23) | 262,400 | 32,000 | 11.250 s | 2.028 s |
| 3 (37) | 182,400 | 44,800 | 7.575 s | 1.944 s |
| 4 (47) | 156,800 | 38,400 | 6.605 s | 1.797 s |
| 5 (59) | 169,600 | 38,400 | 7.020 s | 1.633 s |

For each eligible pair, divide the original method's time by the relabeling method's time, then take the median of those ratios. Repeat with attempt counts. The first baseline ended above 80% but ran out of checkpoints to confirm three consecutive evaluations at that level. Timings include simulated training attempts and weight updates with CUDA synchronization. They exclude setup, warm-up, evaluation, rendering and file output.

The two methods use different learning objectives. These results compare the complete training rules on one task. They cannot isolate the effect of replacing the target coordinates alone or predict a speedup for every neural network. See the [interactive chart](https://dlesserko.github.io/motion-workshop/report.html) or the [raw measurements](results/metrics.json).

## Reusing a trajectory for multiple goals

The **Compare** tab uses one command per reach from a fixed starting pose. **Trajectories** adds moving starts, feedback and several ways to reach the same target. Here is how one recording supplies many training examples.

Imagine recording one second of motion at 120 Hz. Keep one state after each physics step, giving **120 recorded states**. Also save the command applied between each pair of consecutive states. A state could include joint angles, velocities and contacts. Any later state in the same attempt can supply a goal for an earlier one.

| Starting state | Goal state | Recorded commands connecting them |
|---:|---:|---|
| 1 | 2 | Command 1 |
| 1 | 3 | Commands 1 and 2 |
| 1 | 120 | Commands 1 through 119 |
| 2 | 120 | Commands 2 through 119 |

State 1 has 119 possible future goals. State 2 has 118. Continue down to state 119, which has one. With `N` recorded states, counting each forward pair once gives

```text
Pairs = (N − 1) + (N − 2) + … + 1 = N × (N − 1) / 2
For 120 states, 120 × 119 / 2 = 7,140
```

| Recording time at 120 Hz | Recorded states | Possible start–goal pairs |
|---:|---:|---:|
| 1 second | 120 | 7,140 |
| 5 seconds | 600 | 179,700 |
| 10 seconds | 1,200 | 719,400 |
| 60 seconds | 7,200 | 25,916,400 |

Each row uses one continuous recording of the stated duration. If we also save the initial state before the first step, one second gives 121 states and 7,260 pairs.

### What happens when the arm can choose?

[Open **Trajectories**](https://dlesserko.github.io/motion-workshop/viewer.html#trajectories) and pause at the end of **Example #1**. Switch the right arm from **#1** to **#5**. The elbow angle changes from −72.8° to −108.1°, and finger curl drops from 61.5% to 33.1%. Both reaches hit the same point from the same start. The left arm shows the single prediction for comparison.

The new [training script](paths.py) collects 8,192 motions from random starting poses. Each lasts up to one second with 120 intervals and the initial pose included. A contact ends the usable part of a recording. The resulting data contain **49,440,452 possible pairs**. Sampling them on demand avoids storing millions of overlapping sequences.

For a pair `i < j`, the network receives five joint controls at `i`, the target at `j`, its offset from the current fingertip in the rotating base frame, and the time remaining. It learns the displacement to the recorded joint configuration at `j`. In this kinematic arm a configuration is a valid servo target. A dynamic robot would also need velocities and the actual intervening controls.

The controller reads the arm every 10 ticks, **12 times per reach**. It predicts a new destination for the joints and follows the next portion of a smooth cubic motion toward it. Contact stops the reach at the last valid pose. The controller gets no reference pose for the answer at test time.

The multiple-choice network groups recorded wrist angles and finger curls into six clusters using k-means. A shared three-layer network with 192 units per layer predicts six displacements and six scores. Training updates the displacement for the matching cluster and uses cross-entropy to learn its probability. The highest-scoring choice at the start stays selected through the reach. The network keeps correcting the joint targets within that choice. The menu lets you inspect the alternatives. Their percentages are model probabilities, separate from measured hit rates.

### Results on 256 held-out start–target pairs

Each of the three networks trained for 3,600 updates of 768 examples per run on the same recordings. The two trajectory methods draw a complete motion 25% of the time and otherwise sample a random pair. The table shows medians across five seeds. Every method gets the same 256 previously unseen pairs with a 5 cm tolerance. Only the first choice counts.

| Training data | Predictions per reach | Hit rate | Mean fingertip error |
|---|---:|---:|---:|
| Endpoints only | 1 | 98.83% | 2.12 cm |
| Same endpoint weights, queried repeatedly | 12 | 34.77% | 6.90 cm |
| Trajectory pairs, single prediction | 12 | 100% | 0.69 cm |
| Trajectory pairs, six choices | 12 | 100% | 0.62 cm |

The second row is a diagnostic. Repeated queries expose the endpoint model to shorter remaining times it rarely saw during training. With trajectory training, both approaches hit every target in all five runs. The clearest benefit of six choices was variety. For a median **255 of 256** cases, the first choice and at least one other successful choice differed by 10° at the elbow or 15 percentage points of finger curl at the same instant.

These test goals come from reachable, contact-free motions of the same arm. The experiment has no external obstacles, changing payloads or human motion labels. It does not measure a speedup to a fixed accuracy. The **4.10×** result above belongs to the original fixed-start comparison. The number of possible pairs alone cannot predict a speedup because the examples overlap and each update takes time.

The viewer shows the first 12 cases of seed 11. [Replay data](results/paths.js) include every run's scores and training times. [Saved weights](results/paths.pt) include all three models from seed 11 and the 256 test starts and targets.

## Do the movements look more natural?

In some of the side-by-side replays I found that the arm trained with goal relabeling bent more naturally at the elbow and held its fingers in a more relaxed pose. Run 1, target 1 at 153,600 attempts is a useful example. Both arms can finish within the target tolerance with very different joint angles.

This is a visual observation. The trainer scores endpoint accuracy and uses the same motion interpolation for both arms. There is no human motion reference, posture score or independent naturalness rating in this experiment.

## Reproduce the experiment

The reference environment was Windows with 64-bit Python 3.11.9, NumPy 1.26.4 and PyTorch 2.5.0 with CUDA 12.4. Training and checkpoint verification require an NVIDIA GPU with a compatible driver. After downloading and extracting the project, run these commands from its directory.

```powershell
py -3.11 -m pip install numpy==1.26.4
py -3.11 -m pip install torch==2.5.0 --index-url https://download.pytorch.org/whl/cu124
```

- **Interactive mode.** Run `Start.cmd` to open the local viewer. Keep the console open. Press **Train on GPU** to repeat the five paired runs. The viewer shows sample reaches from the current networks while the GPU trains in batches. Press Ctrl+C in the console to stop the server.
- **Manual control.** The 11 sliders control the base, three links, wrist rotation, individual fingers and finger adduction. Try moving **Finger adduction** all the way to the right from the starting pose. The fingers stop at the last valid pose before contact. Click **Reset pose** to start over.
- **Headless training.** Run `Train_GPU.cmd` or `py -3.11 -B -X utf8 train.py`. Each original training session replaces `results/recording.js`, `results/weights.pt` and `results/metrics.json` and regenerates `report.html`. Copy the existing results first if you want to keep them. Use one training process per directory.
- **Trajectories.** Run `py -3.11 -B -X utf8 paths.py` to train the three feedback experiment models on CUDA. This replaces `results/paths.pt` and `results/paths.js`. Reload the viewer after training. Run `py -3.11 -B -X utf8 check_paths.py` to replay the first seed, verify the metrics and check all 84 displayed trajectories for contact and joint limits.
- **Original experiment verification.** Run `py -3.11 -B -X utf8 check.py` to evaluate the supplied weights, compare the recorded trajectories, verify manual contact cases and check the geometry of the saved poses.

### Training details

| Component | Configuration |
|---|---|
| Input | Three scaled coordinates of the requested fingertip position |
| Network | 3 → 64 → 64 → 5 with SiLU hidden layers and tanh-bounded commands |
| Output | Base yaw, three link angles and one shared finger curl |
| Targets | 4,096 reachable training points and 256 distinct test points |
| Each update | 32 sampled targets, two opposite Gaussian perturbations per target, 64 simulated attempts |
| First phase | 1,800 Adam updates at a learning rate of 0.004 with noise decreasing from 0.37 toward 0.07 |
| Second phase | 2,400 updates with the learning rate decreasing toward 0.0003 and noise toward 0.018 |
| Pairing | Identical initial weights, target order, exploration noise and optimizer schedule within each pair |

The target sampler runs random commands through the same simulator and keeps reachable points from unobstructed paths inside the sampled workspace. The network never sees the commands used to generate those targets. Both methods start every reach from the same pose and choose one command vector for the entire second.

The simulator models three rigid links of 34, 30 and 21 cm, a palm and five fingers with three segments each. Joint angles follow a smooth cubic interpolation over 36 intervals. At each sampled pose the simulator checks capsule clearance against the floor and other links that do not share a joint. A blocked motion holds its last valid pose. The manual controls subdivide large slider changes. Discrete checks can miss contact between samples. Gravity, inertia, friction and grasping are outside this model.

### Files

| Files | Contents |
|---|---|
| [learning.py](learning.py), [train.py](train.py) | Networks, paired update rules, target sampling, timing and report generation |
| [arm.py](arm.py), [manual.py](manual.py) | Geometry, command limits, contact checks and manual movement |
| [viewer.html](viewer.html), [viewer.js](viewer.js), [viewer.css](viewer.css), [view3d.js](view3d.js), [geometry.js](geometry.js) | Browser controls, WebGL rendering and forward kinematics |
| [workshop.py](workshop.py), [report_template.html](report_template.html) | Local server and interactive report template |
| [metrics.json](results/metrics.json) | Hit rates, mean errors in cm, contact rates and training times at each evaluation |
| [recording.js](results/recording.js) | Five paired runs, six sample targets, 23 stages and 37 poses per reach |
| [weights.pt](results/weights.pt) | PyTorch state dictionaries for both methods and all seeds at 115,200 and 268,800 attempts |
| [check.py](check.py), [verify_geometry.py](verify_geometry.py) | Checkpoint, playback and geometry checks |

## Where the idea came from

I came up with the idea of turning a missed reach into a training example for the point the arm actually reached. I later found a closely related approach called Goal-Conditioned Supervised Learning (GCSL), described in [Learning to Reach Goals via Iterated Supervised Learning](https://arxiv.org/abs/1912.06088). Explore the [original GCSL project](https://github.com/dibyaghosh/gcsl) and its [demo notebook](https://github.com/dibyaghosh/gcsl/blob/cfae5609cee79e5a2228fb7653451023c41a64cb/GCSLDemo.ipynb).

GCSL learns from states and actions along trajectories. The original Compare experiment takes the simpler case of a single reach from a fixed pose, with the achieved fingertip position as the new goal and a five-number command as the label. The links above point to the original research project. Motion Workshop runs independently of GCSL.

For a related way to represent multiple actions, see [Behavior Transformers](https://arxiv.org/abs/2206.11251). The Trajectories model uses a small feedforward network with clustered wrist and finger poses. It runs without a transformer, diffusion sampler or separate planner.

## License

[MIT](LICENSE). Commercial use, modification and redistribution are welcome. Keep the copyright and license notices. The bundled Three.js library has its own [MIT notice](vendor/THREE-LICENSE.txt).
