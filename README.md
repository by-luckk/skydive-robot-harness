# Skydive Robot Harness · RoboDojo

Skydive controlled two simulated ARX X5 arms by looking at a desktop window and typing one command at a time. **7 of 10 fixed-layout retests passed, scoring 735/1000.** [Results and all ten command traces](RESULTS.md) · [Protocol](#protocol) · [GPU setup](WORKER.md)

中文速览　运行 `./reproduce` 即可离线复算十项复测。要重新跑物理仿真，请先按 [工作站配置](WORKER.md) 准备环境，再运行 `./reproduce replay all`。只有 [Live Skydive](#live-skydive) 会让桌面智能体重新看图决策。

## Start here

```bash
git clone https://github.com/by-luckk/skydive-robot-harness.git
cd skydive-robot-harness
./reproduce
```

Run this first on macOS or Linux with Bash and Python 3.9+. It checks the input hashes, recomputes [RESULTS.md](RESULTS.md) from the recorded evaluations and individual submissions, and writes `results/summary.csv`. It works offline after cloning. Expect **7/10**, **735 points**, **236 submissions**, **991.519 s**. A checksum or report mismatch exits nonzero.

Choose the next command according to the claim you want to test.

| Command | What runs | Needs |
| --- | --- | --- |
| `./reproduce check` | Calibration, observation filtering, IK and controller step traces for all ten tasks | Python 3.12, pip, curl, one small URDF |
| `./reproduce replay all` | Recorded robot requests in fresh Isaac Sim episodes, scored again by RoboDojo | [Prepared GPU worker](WORKER.md) |
| `./reproduce desktop push_T` | Original typed commands through the Qt interface and vision tools on newly rendered RGB | Same worker and a Qt-capable client |
| `./reproduce live general_pickup` | New decisions by a separately launched Skydive session | Same worker, Mac desktop and Skydive access |

For the last four commands use `export PYTHON=python3.12` if `python3` is older. The launcher creates a local `.venv` and installs [pinned client dependencies](requirements.txt) once. Use `SKY_CLIENT_PYTHON` to supply an already configured interpreter. Keep the client and Isaac Sim in separate environments.

### Agent runbook

1. Run `./reproduce` and `./reproduce check`. Report which checks ran. The CPU check replays request acceptance and step counts. For an early success it verifies that the logged terminal step lies inside the final path. Only the simulator determines exactly when the task ends.
2. With [the worker ready](WORKER.md), smoke-test `./reproduce replay general_pickup`. Expect a valid success at step 130. Run `./reproduce replay all` to execute the full suite sequentially. Each run gets a new directory under `results/sky-isaac/`.
3. Read `comparison.json` and the final line of `evaluation.jsonl`. Open `index.html` locally for a three-camera viewer with a command slider. Report mismatches, including failures that now pass. Keep the original `reference/` unchanged.
4. If the question concerns perception, run `./reproduce desktop TASK` or `./reproduce desktop all`. This runs the interface offscreen, feeds the saved text into its input field and compares the newly generated requests, acceptance and cumulative steps per turn. `./reproduce movie RUN_ID` turns a desktop or live UI recording into `replay.mp4`. A scripted desktop run uses its own clock.

The default desktop check fails on a changed submission, acceptance, step trace or final outcome. If only the generated motion request changes, it records the exact difference in `comparison.json`. Use `./reproduce desktop all --strict` to fail on those differences as well.

The [native replay check](replay-validation.csv) matched all ten original pass flags, scores, step counts and termination reasons. The [desktop check](desktop-validation.csv) also matched all ten pass flags and scores. Five tasks produced different [vision-derived requests](desktop-differences.csv) on new renders. For `stack_blocks`, the same turn 3 `SNAP` command gave Y = −222.22 mm on the original image and −221.22 mm on the new image. Turn 4 ended one step earlier and the task passed in 380 steps instead of 381. The step check flagged this difference.

Both scripted modes reuse past decisions. They do not measure new agent performance. Physics, rendering and image-derived coordinates can vary across machines.

## How a command moves the robot

```mermaid
flowchart LR
  A["Skydive on Mac mini"] -->|"one command"| B["RUA desktop<br/>RGB tools and calibration"]
  B -->|"motion request over SSH"| C["X5 inverse kinematics<br/>joint targets"]
  C --> D["Isaac Sim and PhysX<br/>RTX PRO 6000"]
  D -->|"head, wrists, arm state"| B
  B -->|"updated screen"| A
  D --> E["RoboDojo evaluator"]
  E --> F["Post-run score"]
```

On [turn 3 of the pickup](reference/general_pickup/turns.csv), Skydive typed `R AIM 495 224 4`. The last number is an estimated height of 4 mm above the table. [Camera calibration](sky_calibration.py) intersects the pixel ray with that horizontal plane. The result is `R XY 390.53 -57.58` in millimetres. The controller turns this into joint targets. The right arm moves above the scissors and the next image informs the descent.

![The original desktop at turn five of push_T showing the head view, both wrists, gripper state and the input field](station.jpg)

*The original [push_T retest](reference/push_T/turns.csv) after turn 5. The red T must slide onto the grey outline. The status line shows the position and angle estimated from RGB before the first push.*

The client displays three 640 × 480 RGB views, the task and robot readings. The tools have camera calibration and table height. The [observation filter](policy_io.py) excludes object poses, depth maps, segmentation, reward and success. MuJoCo supplies robot kinematics. Isaac Sim advances the scene, including contact and gravity. A command can span many 40 ms control steps. Physics pauses between commands while the wall clock keeps running.

## Live Skydive

Use a Mac with [Skydive access](https://learn.chatgpt.com/docs/features/skydive) and a configured [remote worker](WORKER.md). The repository supplies the station and original Chinese prompts. The desktop agent runs separately.

```bash
export SKY_HOST=isaac-worker   # a working SSH alias for the Linux host
export PYTHON=python3.12
./reproduce live general_pickup
```

1. Copy the prompt printed at startup. Wait for **可输入** in the full-screen station, then send that prompt to a fresh Skydive session. Keep the station visible. Only use the task window. Do not give the agent the repository, evaluation logs, previous commands or simulator internals.
2. The agent enters one command at the bottom and presses Return. Wait for **可输入** and an updated view before the next command. `DONE` declares completion and `STOP` gives up. Each task has at most 50 submissions, including checks, rejected commands and termination. A separate simulator step budget applies.
3. After the group closes, read the printed summary and `turns.csv`. Use `./reproduce movie RUN_ID` for a video of the UI with its real submission and response times. Frames change on submission or return, with no synthesized intermediate motion. Record any human intervention or changed prompt.

The keys of [suite.json](suite.json) are case-sensitive task IDs. The launcher selects the historical controller under [profiles/](profiles/) and the corresponding [prompt](prompts/). It accepts up to four different tasks sharing the same prompt and profile, for example `./reproduce live general_pickup stack_blocks`. Each preloaded task requires its own simulator process. Single-task runs minimize GPU memory and avoid carry-over context.

### Task groups

These invocations cover the selected tasks with their corresponding prompts. Run one line per session. For the button task the archived prompt was `prompt-v3.txt`, included here as [press_by_number.txt](prompts/press_by_number.txt).

```bash
./reproduce live general_pickup stack_blocks
./reproduce live press_by_number
./reproduce live stack_bowls hang_mugs
./reproduce live swap_blocks deposit_coin
./reproduce live push_T insert_tubes
./reproduce live put_bottles_into_dustbin
```

The original swap and coin session followed an earlier T push. The selected T push and tubes preceded an interrupted bottle attempt. The commands above omit those other attempts and cannot recreate the previous conversational context. The final bottle retry ran on its own.

## Protocol

**Selection.** The table takes the latest complete retest of each task at seed 0, layout 0. It includes one `push_T` and the last complete bottle retry. The [history](reference/history.csv) separately lists 10 first attempts and 11 complete retests. Interrupted episodes are excluded. Some tasks ran in groups and could share preceding session context.

**Zero-shot.** The agent received no task-specific weight updates or demonstration trajectories. Humans wrote prompts, calibration and motion tools, refining some after earlier attempts. These are retests on fixed scenes, so the pass fraction does not estimate first-try performance or generalization to unseen layouts.

**Scoring.** [The worker](sky_score.py) records RoboDojo's terminal outcome independently of the UI. A pass requires both `valid` and `success`. Partial points count toward the score only. The mug run left one mug hanging, the coin landed on the box beside the slot, and all four bottles stayed on the table. Submitting `DONE` cannot award a pass.

**Timing.** The Mac mini communicated with a Linux RTX PRO 6000 Blackwell worker over SSH via Tailscale. The median ready-to-submit interval was **1.429 s** across 226 noninitial turns. This includes observing, deciding, scheduling and typing. The median action round trip was **1.520 s** across 192 returned observations, including transport, simulation, rendering and image encoding/decoding. Neither isolates model inference.

The original first task in a group was timed from prompt submission. Later tasks start at presentation. All end at the task's end event and exclude environment preload. The launcher defaults to presentation time unless a `request.json` containing `{"request_ms": ...}` in Unix milliseconds is supplied in the run directory before summarization. Compare timing only with the same clock origin. The offline verifier checks task duration against `timing` in each `result.json` and every wait interval against `ready_ms` and `submit_ms`. The transport measures `rtt_ms` separately using a monotonic clock.

## What's included

- [Reference records](reference/) contain initial arm state, the original desktop timestamps and offsets, commands, post-vision requests and final evaluations. A blank `request` marks a local operation. A sent request with a blank `rtt_ms` was rejected.
- [Controller profiles](profiles/) preserve five versions used by the recorded tasks. The release extracts the relevant RUA code, replaces machine-specific launch paths, and omits unrelated scenes and rendering meshes from the IK model.
- [Asset manifest](assets.lock.json) lists sizes and SHA-256 hashes. [Worker setup](WORKER.md) links upstream source and assets. The repository excludes simulator binaries, USDs, videos, private workspace links and credentials.
