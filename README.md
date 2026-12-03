# SO-101 Bimanual Language Lab

Two simulated **SO-101** robot arms learn to follow **typed instructions** such as

> *"move the left arm to the red cube and the right arm to the far right corner"*
> *"pick up the red cube and put it in the far left corner"* · *"stack the green cylinder on the blue cube"*
> *"push the yellow block to the left"* · *"hand the orange ball to the right arm"* · *"both arms go home"*
> *"put the banana in the far left corner"* · *"pick up the green apple"* · *"stack the red lego on the blue sponge"*

using **three cameras**: one on each wrist and one global camera that sees both arms.
The objects are simple shapes **and realistic everyday objects** (apple, lemon, banana, marker,
bottle, paper cup, sponge, toy brick) at real-world sizes. The learned policy, **TinyVLA**, has
about 1.7 M parameters (**3.4 MB** as fp16) and runs in real time on a CPU. Everything (data
generation, training, evaluation, export, live progress, simulation view and an interactive test
console) runs locally from one website.

| | |
|---|---|
| ![Pick and place](docs/images/task_place.gif) | ![Hand over](docs/images/task_give.gif) |
| ![Two-arm pick](docs/images/task_dual_pick.gif) | ![Stack](docs/images/task_stack.gif) |

*The deployed TinyVLA model in MuJoCo physics, driving the joints directly from its three camera images
and the typed sentence (more in [Skills in action](#skills-in-action)).*

```
./so101.sh start        # web app on http://127.0.0.1:8101 (inside the resource-limited unit)
./so101.sh open         # open it in the browser, choose a preset, press "Start training"
```

Once started, the pipeline runs on its own until the model is trained, evaluated and
exported (`models/so101_tinyvla.safetensors`). The recommended preset, **`improve`**, keeps
training in rounds until the model reaches a target success rate (§7c). **Save & pause** stores
everything (model, optimiser, training data) and **Continue** resumes from exactly that point. If
the app is restarted mid-run, the run resumes automatically from its last checkpoint.

## Purpose

This project is a self-contained lab for learning how a **vision-language-action (VLA) policy** is
built and trained for the low-cost **SO-101** robot arm, before any hardware is bought:

* understand how the SO-101 simulation model (MuJoCo) behaves: joints, cameras, contacts, grasping;
* train a small robot policy from scratch in simulation that maps **camera images + a typed sentence
  → joint commands**, on an ordinary desktop GPU within a fixed compute budget;
* measure honestly how well it generalises, on sentences, objects and looks it never trained on;
* prepare the path to a **physical SO-101**: the same model, controller and safety layer are meant to
  drive real Feetech servos and USB cameras, and to keep training on the real table by itself.

## Capabilities

| Area | What it does |
|---|---|
| **Simulation** | Two SO-101 arms (5 joints + gripper each) at a table in MuJoCo 3.5. Three policy cameras: one global camera and one on each wrist. 3-6 objects per scene: cubes, balls, cylinders and everyday objects (apple, lemon, banana, marker, bottle, cup, sponge, toy brick) at real sizes and masses |
| **Language** | Its own vocabulary (183 tokens) with synonyms and many sentence templates per instruction type. Typo correction for typed commands (*"rigt"* → *right*). One or both arms per sentence, named arm or "nearest arm" |
| **Skills** | Reach, hover, relative positions (*left of*, *behind*), table spots, go home, **pick up, place, stack, push, hand over** between arms, and two-arm tasks |
| **Model** | **TinyVLA**: 1.68 M parameters, 3.4 MB as fp16. Text transformer, instruction-conditioned CNN over the three cameras, per-arm attention ("where is my target"), action chunks of 10 steps at 10 Hz. Real time on a CPU (~6 ms per step) |
| **Training pipeline** | Fully unattended. Scripted IK teacher → expert demonstrations with recovery noise (DART), behaviour cloning on a GPU-resident replay buffer, **DAgger** self-correction, continuous evaluation, final evaluation and export. Domain randomisation of lighting, colours, cameras and friction |
| **Train until better** | `improve` preset: trains in rounds, keeps the best round and promotes it to `models/` when it beats the deployed model. Stops at a target score or time limit |
| **Pause / resume** | *Save & pause* stores model, optimiser and the whole replay buffer; *Continue* resumes at the same iteration. Restarts and shutdowns resume automatically |
| **Evaluation** | Physics episodes on fixed seeds with 95 % confidence intervals. Suites: seen instructions, **unseen sentence forms**, **unseen colour+object pairs**, **unseen visual looks** |
| **Web UI** (local, no external JS) | Start / pause / finish training, live stage progress, loss and success charts, live simulation view with the three cameras and the model's attention, per-word attention, model card, run history, logs, compute-budget monitor |
| **Test console** | Type any instruction and watch the arms execute it. Choose the model's goal read-out, its end-to-end joints, or the scripted expert; a referee judges success. Optional native MuJoCo 3-D viewer |
| **Compute budget** | Whole app in one systemd unit: 16 GB RAM, 4 CPU cores, 8 GB of GPU memory (enforced and monitored live) |
| **Physical robot (prepared)** | `so101_lab/real/`: Feetech servo bus + USB cameras behind the simulator's interface, safety filter (joint margins, speed limit, table floor, temperature watchdog, STOP), colour-based perception with click-to-calibrate camera, and unattended **real-world self-training**. Runs today against simulated hardware |

**Current deployed model** (`runs/20261202-151456_improve`, 10 rounds = 150K iterations, ~2.9 h of
training, all skills and everyday objects). Final physics evaluation, end-to-end joints read-out:

| Test suite | Episodes | Success | 95 % CI |
|---|---|---|---|
| Seen instruction types, new scenes | 120 | **88.3 %** | 81–93 % |
| Unseen sentence forms | 60 | 75.0 % | 63–84 % |
| Unseen colour+object pairs | 45 | 88.9 % | 77–95 % |
| Unseen visual looks | 45 | 91.1 % | 79–96 % |

Reaching-only tasks are solved at ~98 % (§6). Details by skill are in §6 and at the end of this file.

## Skills in action

Each clip is one episode of the deployed model on a new random scene, using the end-to-end joints
read-out (the network's own joint commands, no hand-written controller). The scene is simulated with
full physics at 10 Hz; the caption shows the typed instruction and the referee's verdict.

| | |
|---|---|
| ![Reach an object](docs/images/task_obj_arm.gif) | ![Two arms, two goals](docs/images/task_dual.gif) |
| ![Pick up](docs/images/task_pick.gif) | ![Push](docs/images/task_push.gif) |
| ![Pick and place](docs/images/task_place.gif) | ![Stack](docs/images/task_stack.gif) |
| ![Hand over](docs/images/task_give.gif) | ![Two-arm pick](docs/images/task_dual_pick.gif) |

These are successful examples, chosen to show what each skill looks like. How often each skill succeeds
is in [Results in graphs](#results-in-graphs). For instance, stacking succeeded only on the 7th scene
tried for this clip. The same eight episodes as still frames, start → end:

![Keyframes of each skill](docs/images/task_gallery.jpg)

## How it works

**1. What the robot sees.** Every 100 ms the policy gets three small camera images and the 12 joint
angles. The overlays show where each arm's attention is (blue = left arm, orange = right arm); this is
how the network finds "its" object in the picture.

![The three policy cameras](docs/images/cameras.png)

**2. The model (TinyVLA, 1.68 M parameters).**

```mermaid
flowchart LR
    S["typed sentence"] --> TE["word embedding +<br/>2-layer transformer"]
    TE --> Q["one query per arm<br/>(what should MY arm do)"]
    G["global camera 128×96"] --> CNN
    L["left wrist camera 64×64"] --> CNN
    R["right wrist camera 64×64"] --> CNN
    Q --> CNN["shared CNN,<br/>modulated by the sentence (FiLM)"]
    CNN --> ATT["per-arm spatial attention<br/>(where is my target)"]
    J["12 joint angles"] --> HEAD
    ATT --> HEAD["per-arm MLP head"]
    HEAD --> O1["10-step chunk of joint targets<br/>= end-to-end read-out"]
    HEAD --> O2["intent + object / destination points<br/>= goal read-out → skill controller"]
```

**3. The training pipeline** (runs unattended from the web UI).

```mermaid
flowchart LR
    A["random scene<br/>3–6 objects, random looks"] --> B["task sampler<br/>sentence + goal per arm"]
    B --> C["scripted IK teacher<br/>expert demonstrations<br/>+ recovery noise (DART)"]
    C --> D[("GPU replay buffer<br/>64K samples, 4 GB")]
    D --> E["behaviour cloning<br/>TinyVLA"]
    E --> F["DAgger: the model drives,<br/>the teacher labels every step"]
    F --> D
    E --> G["physics evaluation<br/>on fixed scenes"]
    G -->|"better than the deployed model"| H["models/so101_tinyvla.safetensors"]
    G -->|"below target"| E
```

## Results in graphs

**Learning to reach (first research run).** The success rate starts at 0 % because the first
checkpoint evaluated is the untrained network; it passes 80 % after ~7K iterations and is at 100 % from
21.5K iterations on.

![Reaching learning curve](docs/images/chart_learning_curve_reach.png)

**Learning to manipulate ("train until better").** With pick, place, stack, push and hand-over added,
the `improve` preset trained in 15K-iteration rounds. Run 1 rose from 30 % to 89 % in 12 hours; run 2
continued from its best model and reached the 90 % target in round 10, which became the deployed model.

![Round scores of both improve runs](docs/images/chart_improve_rounds.png)

**Generalisation of the deployed model.** The final evaluation includes sentence forms, colour+object
pairs and visual looks that were never used for training. Unseen sentence forms are the hardest
(70–75 %).

![Final evaluation by test suite](docs/images/chart_final_suites.png)

**By skill.** A separate evaluation of the deployed model with more episodes per skill (both read-outs on
the same new scenes):

![Success by skill](docs/images/chart_skills.png)

Reaching, going home and two-arm reaching are solved on every scene. Push (21/21), two-arm pick (20/21)
and pick (19/21) are reliable with the end-to-end read-out. Place is at 76 %, hand-over at 67 % and
**stack at 38 %, the weakest skill**: the brick usually ends a few centimetres off the base. The
end-to-end joints read-out beats the goal read-out on every manipulation skill. (12 episodes per
reaching type, 21 per manipulation skill, 186 scenes in total, none of them used for training. Small
samples: 16/21 = 76 % has a 95 % interval of 55–89 %.)

## The web UI

Everything runs from one local page (`./so101.sh open`, http://127.0.0.1:8101).

**Training pipeline.** Choose a preset and start training. The stage stepper, progress bar and tiles
show the current stage, round, quick success check, iteration, speed and training time. For `improve`
runs, the table lists every round's score; the best round is marked ★. *Save & pause*, *Continue* and
*Finish now* control a running job.

![Training pipeline panel](docs/images/ui_training_pipeline.png)

**Live simulation and training progress.** Left: the MuJoCo scene (here executing *"put the yellow
banana in the far left corner"* from the test console), the three policy cameras with each arm's
attention, the attention on each word of the instruction, and each arm's predicted intent (the left
arm is 100 % *place*, the right arm *hold*). Right: success rate, training and validation loss,
next-action error and target-localisation error, updated live.

![Live simulation and training progress](docs/images/ui_simulation_live.png)

**Test console.** Type any instruction (or click a suggestion built from the objects on the table),
choose the read-out or the scripted expert, and press *Run*. A referee reads the sentence independently
and judges the result: here the banana ended 0.5 cm from the far-left corner and the idle right arm did
not move.

![Test console with a judged result](docs/images/ui_test_console.png)

**Compute budget, model card and final evaluation.** Live GPU / RAM / CPU use against the enforced
budget, simulation data statistics, the model card, and the final evaluation of the latest run by test
suite and by instruction type.

![Compute budget, model card and final evaluation](docs/images/ui_model_and_evaluation.png)

## Installation

Tested on Ubuntu 24.04 with Python 3.13, an NVIDIA RTX 4070 (CUDA 12.8) and a 6-core CPU. The
launcher needs systemd user units; rendering is headless through EGL.

```bash
git clone https://github.com/Deniston-Antony/So101_Model_Training.git
cd So101_Model_Training
uv venv --python 3.13 .venv            # or: python3.13 -m venv .venv
uv pip install --python .venv/bin/python -r requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cu128
./so101.sh start && ./so101.sh open
```

`runs/` and `models/` are not in the repository; they are created by the first training run. For the
physical robot also install `feetech-servo-sdk opencv-python-headless` (§7b).

---

## 1. Compute budget (enforced, not just requested)

| Resource | Budget | How it is enforced |
|---|---|---|
| RAM | 16 GB | systemd `MemoryMax=16G`, `MemorySwapMax=0`. The kernel limits the whole app, including every training process |
| CPU | 4 cores | systemd `CPUQuota=400%` + `CPUAffinity=0-3` (physical cores 0–3). Simulation workers run at lower priority, so the trainer keeps its share |
| GPU | 8 GB of the RTX 4070's 12 GB | the PyTorch allocator is capped at 6.4 GB; the rest covers CUDA/EGL contexts. Measured live with NVML for every process of the unit |

`./so101.sh status` prints the limits systemd applies. The *Compute budget* card in the UI
shows live usage against them.

## 2. The robot setup

* **Two copies of the existing SO-101 model** (TheRobotStudio SO-ARM100 MJCF + meshes,
  Apache-2.0, copied from this machine into `so101_lab/assets/so101/`). Each arm has 5
  joints and a gripper. The arms stand side by side, 36 cm apart, at a table with a
  work mat. Their printed parts are graphite so that "yellow" stays an object colour.
* **Servo model:** position actuators with gravity compensation; targets are ramped over
  each 100 ms control step (10 Hz policy).
* **Cameras (policy inputs):** `global` 128×96 RGB, opposite the robots and seeing both
  arms and the whole workspace, plus `left/wrist` and `right/wrist` 64×64 RGB on each
  fixed jaw, looking along the fingers. A fourth `display` camera (640×400) is for the UI only.
* **Objects:** 3–6 per scene from 6 colours × 3 shapes (cube, ball, cylinder), placed at
  random positions.

## 3. The language: this project's own words

`so101_lab/lang/grammar.py` defines the vocabulary and templates. There are 132 words,
including synonyms (block/box/brick, sphere/orb/marble, can/tube/drum/pillar, violet), and
60 sentence templates covering nine instruction types:

| Type | Example |
|---|---|
| Named arm → object | *could you get the left hand over the green cylinder for me* |
| Nearest arm → object | *use the closest arm to reach the green drum please* |
| Named arm → relation | *move the right side arm right of the blue pillar* |
| Nearest arm → relation | *please move just right of the red marble* |
| Named arm → table spot | *right side arm, come to the top right corner* |
| Nearest arm → table spot | *move to the right middle thanks* |
| One arm home | *right, return to the rest position* |
| Both arms home | *both hands, go home* |
| Two arms, two goals | *left gripper: up to the yellow marble, robot on the right: back to the ready pose* |

Spatial words are interpreted from the robots' point of view: *in front of* means the
side nearer the robots, and *behind* or *beyond* means the far side. Arms not mentioned in
an instruction keep still.

**Held out for testing:** 13 templates are never used for training, and two colour+shape
combinations (*purple cylinder*, *orange cube*) are never training targets. They appear
only in the evaluation suites, which measure real generalisation.

People type freely in the test console. Typos are corrected against the vocabulary
(*"rigt"* → *right*), and unknown words are ignored and reported.

## 4. TinyVLA (`so101_lab/model/policy.py`)

```
words ──► embedding + 2-layer transformer ──► 2 "arm queries" (cross-attention)
                                               │  left-arm meaning, right-arm meaning, sentence
3 cameras ──► shared CNN, FiLM-modulated by ◄──┘
              the instruction
          ──► per arm & camera: language-conditioned spatial attention (soft-argmax)
              = "where is MY target in this image"   (shown live in the UI)
          ──► shared MLP head per arm (+ 12 joint positions)
              ├─ 10-step chunk of joint targets (1 s)   ← end-to-end read-out
              ├─ object point, destination point, grasp direction, object size   ← goal read-out
              └─ intent: reach / home / hold / pick / place / push
```

Since the manipulation rework the network is wider (CNN 32-64-128 channels, 768-unit heads): **1.68 M
parameters, 3.4 MB as fp16**, still real-time on a CPU. The goal read-out runs the teacher's own skill
controller on these predictions; it keeps the grasp offset while carrying and keeps a push's
destination from the first steps (the network has no memory, and "8 cm further" refers to where the
object *was*).

The same network is evaluated with two read-outs:
* **End-to-end joints:** execute the predicted joint chunks, using temporal ensembling of
  overlapping chunks.
* **Goal read-out:** use the predicted intent and 3-D target, then inverse kinematics and
  the same smooth controller as the teacher.

## 5. How it is trained (`so101_lab/train/pipeline.py`)

1. **Expert demonstrations.** A privileged scripted teacher solves every sampled task
   with IK. It is a state-feedback law, so its joint path can be computed *without
   physics* and only ~8 states per scene need rendering. About 40 % of the states are
   perturbed and relabelled by the teacher (DART-style noise), which teaches recovery.
   This gives about 7× more distinct scenes per CPU-second than physics rollouts, which
   removed the over-fitting seen in early experiments.
2. **Behaviour cloning** on a **GPU-resident streaming replay buffer**: 64K samples, 4 GB
   of uint8 images on the GPU, so batch sampling costs no CPU. Fresh demos keep arriving
   during training. The setup uses bf16, `torch.compile`, AdamW with a cosine schedule,
   and EMA weights. The loss is L1 on action chunks, plus 0.5× target position, plus
   0.1× intent.
3. **DAgger.** Workers roll out the learner in physics (both read-outs) and the teacher
   labels what it should have done. This takes about 40 % of worker time; fresh
   kinematic demos fill the rest.
4. **Continuous evaluation.** Every published checkpoint is scored on the same 24 fixed
   scenes with both read-outs, streamed live to the UI.
5. **Final evaluation** in physics, on fixed seeds and identical scenes for both read-outs:
   * *seen*: new random scenes, training phrasings;
   * *unseen phrasing*: held-out templates;
   * *unseen colour+shape*: held-out targets.

   Success means every commanded arm ends within **3 cm** of its target and every idle
   arm moves less than 3 cm. Results include 95% Wilson intervals.
6. **Export** as fp16 safetensors with a JSON model card. `models/` always keeps the best
   model so far.

## 6. Results

Every number comes from physics simulation on fixed evaluation seeds that are never used
for training. Each scene is new and random, with 3–6 objects and a random start pose. The
"95% CI" columns are Wilson intervals.

**Research run** `runs/20261201-140833_standard` (60K iterations, ~60 min, held-out sets
truly unseen):

| Test suite | Episodes | Goal read-out | End-to-end joints | 95% CI (end-to-end) |
|---|---|---|---|---|
| Seen instruction types, new scenes | 400 | 98.0% | **98.3%** | 96.4–99.1% |
| Unseen sentence forms (13 held-out templates) | 200 | 95.0% | **95.5%** | 91.7–97.6% |
| Unseen colour+shape targets (purple cylinder, orange cube) | 120 | 84.2% | **86.7%** | 79.4–91.6% |

The median final distance of commanded arms is about 1 mm. Table contacts happen in
0.5% of episodes. Results by instruction type (seen suite, end-to-end):

| Type | Success |
|---|---|
| Named arm → object | 100% |
| Nearest arm → object | 100% |
| Named or nearest arm → table spot | 100% |
| One or both arms home | 100% |
| Nearest arm → relation | 100% |
| Named arm → relation | 97.4% |
| Two arms, two goals | 95.9% |

What fails:
* Remaining two-arm errors are mostly the second-named arm picking the wrong object.
* Unseen-phrasing errors come almost entirely from one held-out form that names the arm
  *last* (*"hover left of the marble **with the right**"*), where "left" and "right" act
  both as relation and as arm.
* Unseen-object errors are mostly colour-only references to an object that was only ever
  a distractor during training (*"the orange object"*).

**Deployment model** `runs/20261201-150943_finetune` → `models/so101_tinyvla.safetensors`.
This is the research model fine-tuned for 12K more iterations (16 min) on *all* phrasings
and objects, so the two extra suites are no longer unseen for it:

| Test suite | Episodes | Goal read-out | End-to-end joints | 95% CI |
|---|---|---|---|---|
| Seen instruction types, new scenes | 400 | **98.3%** | **98.3%** | 96.4–99.1% |
| Extra sentence forms | 200 | 97.5% | 97.5% | 94.3–98.9% |
| Purple cylinder / orange cube targets | 120 | 98.3% | 98.3% | 94.1–99.5% |

The median final error is 0.4–0.9 mm. Every instruction type is at 100% except named arm
→ relation (97.4%) and two arms, two goals (95.9%).

Resources while training, measured live by the UI: GPU at most **6.4 of 8 GB**
(4 GB of it is the replay buffer), RAM at most **6.3 of 16 GB**, CPU at most 4 cores
(enforced). The reach-only model of this section had **668,850 parameters = 1.34 MB** as fp16 (the
current manipulation model: 1.68 M = 3.4 MB, see the end of this file). CPU inference takes
about 6 ms per step, so one CPU thread handles the 10 Hz loop.

**How the method evolved** (same network throughout):

| Experiment | Seen | Unseen phrasing | Unseen objects |
|---|---|---|---|
| `quick` (7K its), physics-only demos + random-shift augmentation | 26% | 22% | 15% |
| `quick` (7K its), kinematic demos + DART noise, no shift augmentation | 81% | 86% | 70% |
| `standard` (60K), DAgger at a high replay ratio (over-fitting) | 94.8% | 95.0% | 91.7% |
| `standard` (60K), replay-ratio cap + best-checkpoint selection | **98.3%** | **95.5%** | 86.7% |

## 7. Using the web UI

* **Training pipeline:** choose a preset (`improve` = train until better, recommended;
  `smoke` ≈ 2 min plumbing test, `quick` ≈ 10 min, `standard` ≈ 1.5 h, `full` ≈ 3 h), then
  **Start training**. While it runs: **Save & pause** (saves everything, frees the computer),
  **Continue** (resumes exactly where it paused), **Finish now** (stops training, final
  evaluation of the best weights, export). It shows the stage stepper, ETA, KPI tiles and, for
  `improve`, the table of round scores.
* **Simulation (MuJoCo, live):** the rendered scene, the three policy cameras with each
  arm's attention (blue = left arm, orange = right arm), the instruction with per-word
  attention bars, each arm's intent probabilities, and the expected (green) and predicted
  target markers.
* **Training progress:** success rate of both read-outs and on-policy success, train and
  validation loss, action error and target-localisation error. A table view is available.
* **Test console:** type any instruction or click a suggestion, then choose the read-out
  or the scripted expert. A referee judges success. You can also make a new random scene
  or send both arms home.
* **Open MuJoCo viewer:** opens MuJoCo's own interactive 3-D window on the desktop. It
  mirrors the test console, so commands run there as well.
* Also on the page: the compute budget, simulation data stats, the model card, the final
  evaluation, generated language examples, runs, and the log.

## 7b. Manipulation, sim-to-real and the physical robot

**What the robot can do** (one model, chosen by the instruction):

| Family | Example | Success rule |
|---|---|---|
| reach / point / hover | *move the left arm to the red cube* | gripper within 3 cm of the target |
| go home / stay still | *both arms go home* | within 3 cm of the rest pose / moved < 3 cm |
| pick up | *grab the blue ball with the right arm* | object held and lifted > 5 cm |
| put / place | *put the red cube to the left of the green ball* | object within 3 cm of the spot, released |
| stack | *stack the green cylinder on the blue cube* | on top (±3 cm), released, base not moved |
| push | *push the yellow block away* | object within 3 cm of 8 cm further along |
| hand over | *hand the orange ball to the right arm* | the other arm ends up holding it, lifted |
| two arms at once | *left arm grab the red cube, right arm grab the blue box* | both lifted |

**How it works.** Objects are real rigid bodies. The SO-101 jaws got thin contact pads, because
MuJoCo collides meshes as convex hulls, which fill the space between curved fingers. Grip force is
capped near the real STS3215's. `sim/skills.py` holds one state-feedback controller for pick,
place, stack, push and hand-over. The scripted teacher runs it on the true physics state. The
network's **goal read-out** runs the very same controller on the network's own predictions: intent,
object point, destination point and cube angle. It detects "holding" from the gripper angle alone,
as a real robot must. A controller that only reads what the network predicts transfers to hardware
unchanged.

**Generalisation work (stage 3).**
* 80% of training episodes randomise lighting, surface colours, object shades, arm colour, the
  overview camera's pose and field of view, and the wrist-camera mounts.
* A 4th test suite, *new looks*, measures performance under unseen random appearance.
* Held-out sentence forms and colour+shape pairs remain for honest tests.
* Retraining the same data only plateaus (see §6), so new skills and visual variety are what
  improve generalisation.

**Physical robot (stage 4).** `so101_lab/real/` and the website's *Real robot* panel:
* `robot.py`:
  * two follower arms on Feetech buses and three USB cameras, behind the simulator's interface;
  * positronic's calibration convention (tick range mapped to the MJCF joint limits);
  * an always-on safety filter: joint margins, ≤ 0.15 rad per joint per step, no targets
    below the table, servo-temperature watchdog, STOP.
* `perception.py`: the real-world teacher's eyes. It finds the coloured objects with the overview
  camera (NumPy only). The camera is calibrated by clicking 6 points of the mat in the panel.
* `self_train.py`: unattended real-world training.
  * Each episode: look, invent an instruction, the model tries, the camera teacher labels every
    step, judge.
  * If the robot is still holding something, it puts it down somewhere new (it resets its own
    table).
  * Episodes are saved to `runs/real_data/`; the `real_finetune` preset mixes them with simulation.
* Everything runs today against *simulated hardware*: choose it in the panel, or run
  `tests/test_real_mock.py` and `tests/test_self_train_mock.py`.

**When the arms arrive:**
1. Install the drivers: `uv pip install feetech-servo-sdk opencv-python-headless`.
2. Calibrate each arm: move every joint to both stops and record the min/max ticks. Positronic's
   `drivers/motors/tools/calibrate_feetech.py` does this.
3. Write `real_robot.json` (template: `RealConfig().save()`): the serial ports, servo IDs,
   min/max ticks, camera device numbers, and which shape each colour is (`"shapes": {"red":
   "cube", ...}`). Use one object per colour.
4. Mount the arms 36 cm apart. Put the overview camera across the table, about 66 cm out and
   60 cm up, aimed back at the arms. Use 4 cm objects in the six colours.
5. In the panel, connect to *Physical robot*, click *Calibrate camera* and click the 6 points.
6. Test with *Run on robot* (tick "I am watching"), then start self-training. Finally, train with
   the `real_finetune` preset.

## 7c. Realistic objects and "train until better" (Save & pause / Continue)

**Everyday objects** (`so101_lab/sim/objects.py`). Next to the 4 cm cube, ball and cylinder, the
table now holds realistic objects at real sizes that fit the SO-101 gripper (it opens ~9 cm):

| Object | Size | Colours | Grasp | Can be pushed / stacked |
|---|---|---|---|---|
| apple | 6.2 × 5.6 cm, 73 g | red, green, yellow | any direction | – |
| lemon | 6.8 × 5.1 cm, lying | yellow, green | across the narrow side | – |
| banana | 18 cm curved, lying | yellow, green | across the middle | – |
| marker | 12 × 1.8 cm, cap in colour | all six | across the shaft | – |
| bottle | 7.6 cm tall, Ø 4.6 cm | all six | any direction | – |
| paper cup | 7 cm tall, Ø 5.8 cm, hollow | all six | any direction | – |
| sponge | 9 × 6 × 3.2 cm | all six | across the 6 cm side | pushed; things stack on it |
| toy brick | 6.4 × 3.2 × 1.9 cm (2×4 studs) | all six | across the 3.2 cm side | pushed; stacks on a cube/sponge |

They are built from MuJoCo primitives. The scene has 6 object *slots* that switch type, colour and
mass per episode, so adding objects costs no simulation speed. The skills read each object's
half width (across the closing direction) and half height, and close across the narrow side of
elongated objects. The network predicts these too: per arm, 12 numbers (object point, destination,
grasp direction for 2-fold and 4-fold symmetric objects, half width, half height). Grasps use
elliptic friction cones, without which a 6 cm apple slips out of the fingers. The scripted teacher
solves **94 %** of manipulation tasks with these objects (pick 95 %, place 90 %, stack 97 %,
push 97 %, hand-over 87 %, two-arm pick 95 %). Held-out colour+object pairs for the
generalisation test: purple cylinder, orange cube, green apple, blue cup.

**Faster data.** Inverse kinematics is now closed-form (24× faster, exact for any wrist roll), the
three cameras render into one framebuffer with a single read-back, and only recorded steps are
rendered. A worker makes ~3× more physics steps per second than before. Reaching and manipulation
are balanced by *samples* (30 % reaching): before, manipulation episodes (~100 samples each)
crowded reaching (8 samples per scene) out of the replay buffer, and reaching success fell from
99 % to ~45 %.

**`improve` preset - train until better.**
1. Collect demonstrations, then train in **rounds** of 15,000 iterations (the first 2 rounds on
   teacher demos, later rounds add DAgger). The learning rate restarts each round with a lower peak.
2. After each round, its weights are scored on fixed scenes with both read-outs
   (96 seen + 48 *new looks* episodes each). Score = 0.7 × seen + 0.3 × new looks.
3. A better round is saved to `runs/<run>/best/` and **promoted to `models/`** when it beats the
   deployed model. A model with more skills replaces one with fewer only once its score is ≥ 50 %.
4. It stops at the **target** score (default 90 %), after 10 rounds without improvement, at the
   **time limit** (default 12 h of training), or when you press **Finish now**. Then the best round
   gets the full final evaluation and export.
5. A new `improve` run continues from the best compatible model trained so far.

**Save & pause / Continue** (every preset). *Save & pause* writes `control.json`; the pipeline
then saves the weights, the optimiser, the round state, **the whole GPU replay buffer**
(`runs/<run>/replay/`, up to 4 GB) and a ready-to-use copy of the current model
(`runs/<run>/paused/`, listed in the test console as "Paused model of run …"). Then it stops and
frees the GPU and CPU. *Continue* reloads all of it and goes on at exactly the same iteration and
round, with no new warm-up. Stopping the app or shutting down the computer saves the same way
(SIGTERM; the unit allows 3 minutes, saving takes ~10-60 s), and such a run **continues by itself**
when the app starts again. A run you paused yourself waits for *Continue*.

## 8. Files

```
so101.sh                      launcher (systemd unit with the resource limits)
so101_lab/assets/so101/       SO-101 MJCF + STL meshes (TheRobotStudio, Apache-2.0)
so101_lab/sim/scene.py        two-arm scene, cameras, object slots, markers (MjSpec)
so101_lab/sim/objects.py      object catalogue: shapes + everyday objects (sizes, grasp symmetry, colours)
so101_lab/sim/kinematics.py   closed-form IK (pan + 2-link planar solve over a 1-degree pitch grid, any roll)
so101_lab/sim/env.py          environment: 10 Hz control, rendering, contacts
so101_lab/sim/expert.py       scripted teacher (state feedback, action chunks; TaskExpert for all tasks)
so101_lab/sim/skills.py       pick / place / stack / push / hand-over controller (teacher + goal read-out)
so101_lab/real/               physical robot: servo bus + cameras + safety, perception, self-training
tests/                        perception, camera calibration, mock robot, mock self-training
so101_lab/lang/grammar.py     vocabulary, phrases, templates, tokenizer (typo correction)
so101_lab/lang/tasks.py       task sampler with IK feasibility checks
so101_lab/lang/parser.py      rule-based referee used by the UI only
so101_lab/rollout.py          physics episodes, kinematic demos, evaluation suites
so101_lab/model/policy.py     TinyVLA            model/runner.py  inference, read-outs, export
so101_lab/train/pipeline.py   autonomous pipeline  train/workers.py  sim workers + evaluator
so101_lab/server/             FastAPI app, test session, static UI (no external JS)
so101_lab/viewer.py           native MuJoCo viewer bridge
runs/<run>/                   status, metrics, evals, rounds, log, checkpoints, live frames, results
runs/<run>/best/  paused/     best round so far ("improve") / the model saved by Save & pause
runs/<run>/replay/            the saved GPU replay buffer while a run is paused (deleted on Continue)
models/                       exported best model (fp16 safetensors + model card, fp32 .pt)
docs/images/                  README figures (task GIFs, charts, UI screenshots); docs/data/ = raw per-skill results
scripts/docs/                 scripts that regenerate the README figures (see scripts/docs/README.md)
```

Command line without the UI:
`MUJOCO_GL=egl .venv/bin/python -m so101_lab.train.pipeline --run-dir runs/my_run --preset improve --set target=0.9 max_hours=12`
(pause: `echo '{"action": "pause"}' > runs/my_run/control.json`; continue: add `--resume`).
Through the running app: `./so101.sh train improve`, `curl -X POST localhost:8101/api/train/pause`,
`curl -X POST localhost:8101/api/train/resume -d '{"run_id": "..."}'`, `.../api/train/finish`.

## 9. Credits

* SO-101 robot model: TheRobotStudio / SO-ARM100 (Apache-2.0), via the positronic repository on this machine.
* MuJoCo 3.5 (Apache-2.0), PyTorch 2.7, FastAPI.
* Chart colours follow a validated colour-blind-safe categorical palette, checked for both light and dark mode.

### Manipulation results

**First attempt** (`runs/20261201-191357_standard`, 4 cm shapes only): goal read-out 16 % seen, chunk read-out
27 %. Reaching fell from 99 % to ~45 % because manipulation samples crowded it out of the replay buffer,
and the trainer waited for data 30 % of the time (physics demos were slow). Not promoted.

**Train until better** (`runs/20261201-224458_improve`, started 2026-12-01 22:45, everyday objects,
faster data, balanced mix). Round scores (0.7 × seen + 0.3 × new looks, both read-outs, best one):

| Round | Iterations | Score | Seen | New looks | Notes |
|---|---|---|---|---|---|
| 1 | 15k | 30.4 % | 29 % | 33 % | teacher demos; pick 50 %, home / table spots 100 % |
| 2 | 30k | 50.0 % | 50 % | 50 % | promoted to `models/` (replaced the reach-only model, archived in `models/archive/`) |
| 3 | 45k | 58.5 % | 60 % | 54 % | first DAgger round; two-arm pick 100 %, push 50 % |
| 4 | 60k | 52.7 % | 52 % | 54 % | within evaluation noise of round 3 (48 + 24 episodes then; now 96 + 48) |
| 5 | 75k | 64.1 % | 66 % | 60 % | destination kept by the read-out: hand-over 50 %, push 71 %, pick 80 %, two-arm 71-75 % |

The run went on for 41 rounds (12 h time limit, 615K iterations) and reached its best score, **89.2 %**, in round 34 (see the round-score chart in [Results in graphs](#results-in-graphs)). It was followed by `runs/20261202-151456_improve`, described below. The weakest family after round 5 was place: objects
end 2-4 cm from the spot, just around the 3 cm success radius. Diagnosis: the network knows *what* to do (intent ~99 % right, object size within 1.5 mm) but
places objects ~2 cm off on fresh scenes (the goal read-out tolerates ~1 cm). Fresh-scene error falls
round by round (validation object error 3.2 cm → 2.0 cm in rounds 2-3 after the approach samples were added).

**Second train-until-better run** (`runs/20261202-151456_improve`, 2026-12-02, started from the best
earlier model). Round scores (0.7 × seen + 0.3 × new looks, best read-out):

| Round | Iterations | Score | Seen | New looks |
|---|---|---|---|---|
| 1 | 15k | 84.3 % | 86 % | 79 % |
| 2 | 30k | 87.0 % | 89 % | 83 % |
| 5 | 75k | 86.9 % | 88 % | 85 % |
| 7 | 105k | 88.4 % | 91 % | 83 % |
| 8 | 120k | 89.8 % | 92 % | 85 % |
| 10 | 150k | **90.2 %** | 90 % | 92 % |

Round 10 reached the 90 % target and became the deployed model (final results in the table at the
top). By skill (final evaluation, best read-out): reaching, table spots, relations, home and
two-arm reaching 100 %, two-arm pick 100 %, pick 94 %, place 91 % (goal read-out), push 89 % (end-to-end).
Hand-over (50 %) and stack had only 1-2 final-evaluation episodes each, so their numbers are not yet reliable.
