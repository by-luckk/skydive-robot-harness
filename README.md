<div align="center">

# Skydive × RoboDojo

**Two simulated arms, three camera views, one command at a time.**

[Watch five replays](https://by-luckk.github.io/skydive-robot-harness/) · [Results](RESULTS.md) · [Reproduce](#reproduce) · [Run Skydive](guides/running.md#live-skydive) · [GPU setup](WORKER.md)

[![Two ARX X5 arms nest three bowls, seen from the head and both wrists. Open the interactive replay.](validation/stack-bowls.webp)](https://by-luckk.github.io/skydive-robot-harness/#stack_bowls)

<sub>Stack bowls · 8× preview · 21 submissions · 63.094 seconds in real time</sub>

</div>

Skydive reads a desktop window and types commands to control two ARX X5 arms in Isaac Sim. The harness turns a command into motion, returns fresh RGB images and robot readings, and saves the interaction for replay. RoboDojo scores the episode independently.

**2 of 10 first attempts passed.** After revisions to the prompts and tools, **7 of 10 fixed-layout retests passed** and earned **735/1,000 points**. These are results on familiar scenes. The [attempt history](reference/history.csv) includes every completed attempt, including failures.

中文速览 · [查看逐指令回放](https://by-luckk.github.io/skydive-robot-harness/) · 运行 `./reproduce` 即可离线复算十项复测。首次通过 2 项，固定布局复测通过 7 项。

## Watch the agent work

[Stack bowls](https://by-luckk.github.io/skydive-robot-harness/#stack_bowls) · [Swap blocks](https://by-luckk.github.io/skydive-robot-harness/#swap_blocks) · [Insert tubes](https://by-luckk.github.io/skydive-robot-harness/#insert_tubes) · [Push the T](https://by-luckk.github.io/skydive-robot-harness/#push_T) · [Hang mugs](https://by-luckk.github.io/skydive-robot-harness/#hang_mugs)

Use the arrows under the player to step between commands. **Desktop** shows the window Skydive saw. The three cameras update when a new observation arrives. Pauses include decision time and simulator round trips.

The mug run shows where the approach struggles. A handle can overlap a peg in the head view while missing it in depth. Only one mug stayed on the rack before the step limit. [Inspect the 50 submissions](reference/hang_mugs/turns.csv).

## Reproduce

Run on macOS or Linux with Bash and Python 3.9+. The default check works offline after cloning.

```bash
git clone https://github.com/by-luckk/skydive-robot-harness.git
cd skydive-robot-harness
./reproduce
```

This checks the input hashes, recomputes [RESULTS.md](RESULTS.md) and writes `results/summary.csv`. Expect **7/10**, **735 points**, **236 submissions** and **991.519 seconds**. A checksum or report mismatch exits nonzero.

| To check | Run | Requirements |
| --- | --- | --- |
| Robot kinematics and step counts | `./reproduce check` | Python 3.12, pip, curl, X5 URDF |
| Recorded motion requests in fresh simulations | `./reproduce replay all` | [Isaac Sim worker](WORKER.md) |
| Recorded commands on new RGB renders | `./reproduce desktop push_T` | Worker and Qt client |
| New agent decisions | `./reproduce live general_pickup` | Worker, Mac and Skydive access |

The two scripted replays reuse saved decisions. See the [run guide](guides/running.md) for setup, expected differences and the live task groups.

## Protocol

- **Inputs.** The window shows the task, head and wrist RGB images, and robot state. Tools use camera calibration and table height. The [observation filter](policy_io.py) excludes object poses, depth maps, segmentation, rewards and success signals.
- **Control.** Each typed command can span multiple 40 ms steps. MuJoCo handles robot kinematics. Isaac Sim handles physics and rendering on a remote GPU. Physics pauses between commands while the wall clock continues.
- **Selection.** We use the latest complete retest per task at seed 0 and layout 0. The [history](reference/history.csv) contains 10 first attempts and 11 completed retests. Interrupted runs are excluded. Some runs shared session context. Earlier attempts informed the prompts and tools. The agent received no task-specific weight updates or demonstration trajectories.
- **Scoring.** A pass requires both `valid` and `success` from the [evaluator](sky_score.py). Partial credit contributes only to points. The three failed retests were hanging mugs, depositing a coin and binning bottles.
- **Timing.** The first task in a group starts at prompt submission and later tasks start at presentation. All end at the task end event. The [timing notes](guides/running.md#timing) explain what the measurements include.

## Repository map

| Path | Contents |
| --- | --- |
| [reference/](reference/) | Initial state, timestamped commands, motion requests and evaluations |
| [profiles/](profiles/) · [prompts/](prompts/) | Five historical controller versions and the original Chinese prompts |
| [suite.json](suite.json) · [assets.lock.json](assets.lock.json) | Task definitions, run IDs and upstream asset hashes |
| [validation/](validation/) | Replay checks, differences on fresh renders and preview media |
| [docs/](docs/) | [Interactive replay site](https://by-luckk.github.io/skydive-robot-harness/) and five recordings · [Local preview](guides/gallery.md) |

The project uses [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo) and Isaac Sim. See [worker setup](WORKER.md) for pinned sources, asset terms and installation. Simulator binaries and scene assets are excluded.
