# Replay site

The [project page](https://by-luckk.github.io/skydive-robot-harness/) is a static site. The root of the `gh-pages` branch mirrors [docs/](../docs/). From the repository root, run

```bash
python3 tools/gallery.py --check
```

Open [docs/index.html](../docs/index.html) directly in Chrome after cloning. HTTP servers need byte-range support for command seeking. The page uses local assets and native browser video decoding.

## Selection and timing

For each RoboDojo task ID, consider only completed Skydive runs with a valid simulator verdict. Across seeds, layouts and controller versions, select the latest successful run if any passed, otherwise the latest completed run. The number of attempts varies, so the gallery cannot estimate single-attempt success. Tasks with a distinct `_random` ID remain separate. Exclude interrupted sessions, scripted diagnostics and local MuJoCo trials.

The [manifest](../latest/episodes.csv) lists each run, operator, version, seed, layout, score, termination reason, timing origin and SHA-256 of the published movie. Each [command file](../latest/commands/) gives the submitted text and milliseconds from the same origin. A run starts at prompt submission or task presentation and ends at the task end event. A 100-point outcome and the success flag come from RoboDojo. Only the flag determines the pass count.

- Skydive typed commands into the desktop window. Use the result filter to find successful runs or tasks still without a pass.
- The videos preserve recorded observations, submissions and waits. Intermediate physics states are invisible between observations. The player crops all three views from a single time-aligned H.264 stream. **Desktop** shows the full recorded interface. The README preview samples the bowl replay once a second and shows those samples at 8×.
- The [wait log](../latest/waits.csv) marks intervals that include a desktop lock. Each interval runs from the last ready observation to the next command. The exact lock duration is unknown. The player offers a skip button during these intervals and the raw video keeps the entire wait.
- The [original ten-task benchmark](../RESULTS.md) stays frozen for reproducibility. Later versions and layouts in the gallery can have different outcomes. The archived controllers support the original ten-task suite. The expanded gallery provides recorded evidence and commands.

## Updating the page

Replace a task's MP4, thumbnail, manifest row and command CSV together. Keep one row per task ID. Then run `python3 tools/gallery.py` to rebuild [gallery.js](../docs/gallery.js) and verify hashes and timestamps. Check the homepage counts, preview and documentation before publishing.
