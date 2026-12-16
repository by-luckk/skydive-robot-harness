# Replay site

The [project page](https://by-luckk.github.io/skydive-robot-harness/) is a static site. The root of the `gh-pages` branch mirrors [docs/](../docs/). From the repository root, run

```bash
./reproduce
python3 tools/gallery.py --check
```

Open [docs/index.html](../docs/index.html) directly in Chrome after cloning. For HTTP hosting, use a server with byte-range support so that command seeking works. The page uses local assets and native browser video decoding. Each featured task has a deep link such as [the bowl replay](https://by-luckk.github.io/skydive-robot-harness/#stack_bowls).

## How the recordings work

- The MP4s contain the station's RGB observations and task window. They retain the submission and response times, including waits. No frames of simulated motion are inferred between observations.
- One H.264 stream supplies all three camera crops and the full desktop view. The overlay follows the `from_start_ms` column in each run's `turns.csv`. The arrow buttons pause playback and seek to command timestamps.
- The five videos are compressed copies of the reference retests. Their presentation times and frame durations match the original observation recordings. The animated README preview samples the bowl replay once a second and plays the samples at 8×.
- [tools/gallery.py](../tools/gallery.py) reads the same ten records as [report.py](../report.py). Run `python3 tools/gallery.py` to regenerate [gallery.js](../docs/gallery.js). Keep the media, task names and their reference traces together when updating the playlist.
