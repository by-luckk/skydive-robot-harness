# Replay site

The [project page](https://by-luckk.github.io/skydive-robot-harness/) is a static site. The root of the `gh-pages` branch mirrors [docs/](../docs/). From the repository root, run

```bash
python3 tools/gallery.py --check
python3 tools/tabletop_gallery.py --check
```

Open [docs/index.html](../docs/index.html) directly in Chrome after cloning. HTTP servers need byte-range support for command seeking. The page uses local assets and native browser video decoding.

## X5 Tabletop

The [second gallery](../docs/tabletop/index.html) shows all 96 scripted trials in a separate player. Use [tabletop/episodes.csv](../tabletop/episodes.csv) as the source of truth and run `python3 tools/tabletop_gallery.py` after updating the evidence. These runs must never be added to the Skydive selection. Each MP4 and its thumbnail are named after the episode ID. Links such as `tabletop/#C07` open an individual replay.

## Selection and timing

For each RoboDojo task ID, consider only completed Skydive runs with a valid simulator verdict. Across seeds, layouts and controller versions, select the latest successful run if any passed, otherwise the latest completed run. The number of attempts varies, so the gallery cannot estimate single-attempt success. Tasks with a distinct `_random` ID remain separate. Exclude interrupted sessions, scripted diagnostics and local MuJoCo trials.

The [manifest](../latest/episodes.csv) lists each run, operator, version, seed, layout, score, termination reason, timing origin and SHA-256 of the published movie. Each [command file](../latest/commands/) gives the submitted text and milliseconds from the same origin. A run starts at prompt submission or task presentation and ends at the task end event. A 100-point outcome and the success flag come from RoboDojo. Only the flag determines the pass count.

- Skydive typed commands into the desktop window. Use the result filter to find successful runs or tasks still without a pass.
- The videos preserve recorded observations, submissions and waits. Intermediate physics states are invisible between observations. The player crops all three views from a single time-aligned H.264 stream. **Desktop** shows the full recorded interface. The README preview samples the bowl replay once a second and shows those samples at 8×.
- The [wait log](../latest/waits.csv) marks intervals that include a desktop lock. Each interval runs from the last ready observation to the next command. The exact lock duration is unknown. The player offers a skip button during these intervals and the raw video keeps the entire wait.
- The [original ten-task benchmark](../RESULTS.md) stays frozen for reproducibility. Later versions and layouts in the gallery can have different outcomes. The archived controllers support the original ten-task suite. The expanded gallery provides recorded evidence and commands.

## G12 sessions

The gallery draws on 100 completed Skydive attempts across 54 task IDs. The earlier 69 attempts covered 24 IDs. The G12 sessions added 30 IDs in 31 attempts, including one follow-up. Seven of those 30 tasks passed. All 31 G12 attempts use seed 0, layout 0 and the [same Chinese instructions](../latest/g12.txt). The station presents the benchmark goal in English. Skydive sees three RGB views, robot readings and calibration overlays. The worker sends no object state, reward or pass signal to the controller.

Each session starts with one prompt and runs up to four tasks in sequence. Skydive can retain context across tasks in that session. Every task has a 50-submission limit and a separate simulator step limit. A submission can be a measurement, a preview, an action sequence or an end command. The evaluator can report success even if Skydive stops without declaring completion.

One follow-up was triggered by a zero-step run. When the previous task reached the 50-submission limit, the station switched to sorting nesting dolls. Skydive submitted only `DONE` on that task. The evaluator recorded a failure with zero simulation steps. We repeated it in a separate session with the same instructions and layout. The selected replay shows 14 submissions and 214 simulator steps. It also ended without a pass.

The [manifest](../latest/episodes.csv) identifies the controller version for each video. The G12 prompt documents what the operator received. The ten-task reproduction commands use the controllers from that earlier experiment.

## Updating the page

Replace a task's MP4, thumbnail, manifest row and command CSV together. Keep one row per task ID. Then run `python3 tools/gallery.py` to rebuild [gallery.js](../docs/gallery.js) and verify hashes and timestamps. Check the homepage counts, preview and documentation before publishing.
