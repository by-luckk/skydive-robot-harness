<div align="center">

# Skydive × RoboDojo

**Two simulated arms, three camera views, one command at a time.**

[Explore 34 tasks](https://by-luckk.github.io/skydive-robot-harness/) · [Latest runs](latest/) · [MIT](LICENSE) · [Reproduce](#reproduce) · [Run Skydive](guides/running.md#live-skydive) · [GPU setup](WORKER.md)

[![Two ARX X5 arms nest three bowls, seen from the head and both wrists. Open the interactive replay.](validation/stack-bowls.webp)](https://by-luckk.github.io/skydive-robot-harness/#stack_bowls)

<sub>Stack bowls · 8× preview · 44 submissions · 172.480 seconds in real time</sub>

</div>

Skydive reads a desktop window and types commands to control two ARX X5 arms in Isaac Sim. The harness turns a command into motion, returns fresh RGB images and robot readings, and saves the interaction for replay. RoboDojo scores the episode independently.

## One replay per task

The [interactive gallery](https://by-luckk.github.io/skydive-robot-harness/) keeps the **latest completed autonomous run for each task ID**, including failures. The [manifest](latest/episodes.csv) records the operator, version, seed, layout, score, time and video checksum. Use the arrows to step through the commands or switch to **Desktop** to see the full observation.

| Operator | Tasks | Passed | Examples |
| --- | ---: | ---: | --- |
| Skydive · desktop | 24 | 7 | [Stack bowls](https://by-luckk.github.io/skydive-robot-harness/#stack_bowls) · [Bin the bottles](https://by-luckk.github.io/skydive-robot-harness/#put_bottles_into_dustbin) · [Hang mugs](https://by-luckk.github.io/skydive-robot-harness/#hang_mugs) |
| Codex · direct visual client | 10 | 3 | [Arrange digits](https://by-luckk.github.io/skydive-robot-harness/#arrange_largest_number) · [Align blocks](https://by-luckk.github.io/skydive-robot-harness/#align_blocks) · [Fill a pen holder](https://by-luckk.github.io/skydive-robot-harness/#fill_pen_holder) |

These groups used different tasks, layouts and controller versions. The counts cannot establish which operator performs better. [Selection and timing](guides/gallery.md) · [All 34 command traces](latest/commands/)

中文速览 · [查看 34 个任务](https://by-luckk.github.io/skydive-robot-harness/)，每个任务只展示最新一次有正式判分的自主操作。下方复现命令对应原始十题固定布局实验。

## Reproduce

The [original ten-task suite](RESULTS.md) stays fixed at seed 0 and layout 0. Two first attempts and seven retests passed. The gallery includes later runs on other layouts, so individual outcomes may differ.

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

The following protocol describes the fixed-layout suite.

- **Inputs.** The window shows the task, head and wrist RGB images, and robot state. Tools use camera calibration and table height. The [observation filter](policy_io.py) excludes object poses, depth maps, segmentation, rewards and success signals.
- **Control.** Each typed command can span multiple 40 ms steps. MuJoCo handles robot kinematics. Isaac Sim handles physics and rendering on a remote GPU. Physics pauses between commands while the wall clock continues.
- **Selection.** We use the latest complete retest per task at seed 0 and layout 0. The [history](reference/history.csv) contains 10 first attempts and 11 completed retests. Interrupted runs are excluded. Some runs shared session context. Earlier attempts informed the prompts and tools. The agent received no task-specific weight updates or demonstration trajectories.
- **Scoring.** A pass requires both `valid` and `success` from the [evaluator](sky_score.py). Partial credit contributes only to points. The three failed retests were hanging mugs, depositing a coin and binning bottles.
- **Timing.** The first task in a group starts at prompt submission and later tasks start at presentation. All end at the task end event. The [timing notes](guides/running.md#timing) explain what the measurements include.

## Repository map

| Path | Contents |
| --- | --- |
| [latest/](latest/) | One run per task, with scores and time-aligned commands |
| [reference/](reference/) | Initial state, timestamped commands, motion requests and evaluations |
| [profiles/](profiles/) · [prompts/](prompts/) | Five historical controller versions and the original Chinese prompts |
| [suite.json](suite.json) · [assets.lock.json](assets.lock.json) | Task definitions, run IDs and upstream asset hashes |
| [validation/](validation/) | Replay checks, differences on fresh renders and preview media |
| [docs/](docs/) | [Interactive replay site](https://by-luckk.github.io/skydive-robot-harness/) and 34 recordings · [Local preview](guides/gallery.md) |

The project uses [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo) and Isaac Sim. See [worker setup](WORKER.md) for pinned sources, asset terms and installation. Simulator binaries and scene assets are excluded.


## License

The original software and accompanying documentation are available under the [MIT License](LICENSE). Third-party software, robot models, assets and rendered content remain subject to their respective terms.
