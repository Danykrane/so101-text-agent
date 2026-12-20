# so101-text-agent

[Русский, full version](README.md)

Type a command in Russian, such as «положи палетку в миску» (put the palette into the bowl). The SO-101 arm finds the objects with
two cameras, plans a grasp, moves the object and checks the result. If someone moves the object or puts a hand near the gripper, it
stops and replans. **No robot needed: the same window and agent run in a simulator.**

![Simulator: palette into the bowl](docs/img/sim_bowl.gif)

*Simulator, x1 speed.*

### → [Report: what was done and what was measured](docs/PRD.md) (in Russian)

![Real arm, orange into the bowl](docs/img/real_orange.gif)

*Real arm. Still photos by stage, not a video. Second attempt, run by a script without a text command. The first one squeezed the fruit too hard.*

## Run the simulator

Python 3.12.

```bash
git clone https://github.com/Danykrane/so101-text-agent.git
```
```bash
cd so101-text-agent
```
```bash
python3.12 -m venv .venv
```
```bash
.venv/bin/pip install -r requirements.txt
```
```bash
.venv/bin/python run_sim.py
```

Press «Включить момент» (torque on), type «положи палетку в миску» in the top right field and press Enter.
This simulator has no physics, and object positions come with noise instead of camera images.

## Data and models

```bash
.venv/bin/python download.py
```

It lists the sets; pass names to download them with sha256 checks. There are 274 annotated photos from the real arm (pink palette,
two oranges, bowl, lemon, a cat), 900 demonstrations and 1000 labelled episodes from MuJoCo in LeRobot v3 format, and a trained
"picked / placed" verifier. See [data](docs/data.md) and [models](docs/models.md), both in Russian.

## Results

| Where | Result |
|---|---|
| Real arm, previous version, 15 °/s | palette to a board corner 3 of 5; palette into the bowl never succeeded |
| Simulator without physics, this version | 491 of 510 runs; palette into the bowl 50/50, median 12.0 s; tight bowl only 8/20 |
| Verifier, 150 unseen simulated scenes | balanced accuracy 0.847, F1 0.82; not connected to the agent |

The published version has barely moved the real arm. An ACT policy is not trained yet.

**Safety.** Only the gripper camera can stop the arm when a person is near, and it can miss. Keep people and pets away and the power
switch within reach. `config/` was calibrated for one particular arm and will not fit yours.

Code: [AGPL-3.0](LICENSE), because it uses Ultralytics YOLOE. Data and images: [CC BY 4.0](LICENSE-DATA). Third-party parts: [NOTICE](NOTICE).
