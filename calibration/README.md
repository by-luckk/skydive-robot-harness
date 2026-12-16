# Calibrate a fixed head camera and wrist cameras

[中文现场操作手册](README.zh-CN.md) · [Standard A4](boards/board-a4.pdf) · [Wide A4](boards/board-wide-a4.pdf) · [Synthetic results](validation/)

Estimate the head camera pose in a common robot base and the mount of each wrist camera relative to its flange. One printed ChArUco target is enough. The solver uses RGB, camera intrinsics, measured flange poses and table height. It needs no initial camera poses or object annotations.

**Validation is synthetic.** The kit runs offline and sends no motion commands. A hardware integration must provide camera and encoder readings, accurate timestamps and a common base frame. The [RoboDojo runs](../latest/) use simulator calibration.

## Try the complete workflow without hardware

Run from the repository root with Python 3.12. The optional dependencies are separate from the simulator.

```sh
cd calibration
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py results/demo
python rua_capture.py init results/demo/session results/demo/config.json
python rua_capture.py add results/demo/session results/demo/images/*.json
python rua_capture.py status results/demo/session
python rua_capture.py finish results/demo/session
python rua_handeye.py results/demo/session/capture.json results/demo/profile.json
```

The demo renders 49 observations. Inspect `config.json`, `images/000.json` (head) and `images/001.json` (left wrist) for the exact file format. Expect `"passed": true`, `"synthetic": true` and an empty failure list. The live loader rejects synthetic profiles. Choose a fresh folder on each run.

## Collect measurements on a robot

### 1. Choose one board

| Print at 100% on A4 | Board ID | Squares | Square / marker | Inner corners |
| --- | --- | --- | --- | --- |
| [Standard](boards/board-a4.pdf) | `standard` | 7 × 9 | 25 / 18 mm | 48 |
| [Wide](boards/board-wide-a4.pdf) | `wide` | 4 × 5 | 45 / 33 mm | 12 |

Disable scaling and check both printed rulers measure 100 mm. Mount the page flat on a rigid backing. Measure the height of the printed surface above the table, including the backing. Try a frame at the farthest and most oblique view. Each frame needs at least eight non-collinear corners spanning 50 mm in both axes. Try the wide board if the head image loses too many markers. Keep the same board ID throughout.

### 2. Connect a read-only data source

Copy the **structure** of the demo files into a new directory such as `local/rig-1/`. Supply actual measurements and set `synthetic` to false only for hardware data. Keep captures and hardware profiles private. Both `local/` and `results/` are ignored by Git.

- Set `rig_id` for the physical installation, `base_id` for the common base and `clock_id` for the shared clock. Base +Z points up. Supply `table_z_base_mm` and `board_surface_above_table_mm`.
- Provide a fixed `head` and at least one wrist camera. Each needs its native [width, height], OpenCV pinhole matrix `K` and distortion coefficients `dist`. For rectified streams use rectified intrinsics with zero distortion. Keep the focus and crop fixed.
- Each stationary observation includes a lossless image path relative to its JSON file and an exposure time in integer nanoseconds. For each wrist, use actual encoder readings to compute the flange pose at exposure. Supply `T_base_flange_mm` (4 × 4, flange to base), `fk_time_ns` and `fk_source="measured"`. The default time tolerance is 10 ms. Verify synchronization at the source.
- Alternatively, pass native uint8 RGB and metadata through [Sample and Capture](rua_capture.py). The [Chinese guide](README.zh-CN.md) includes a Python example and optional [burst averaging](rua_burst.py).

### 3. Record at three board placements

| Placement | Split | Head frames | Minimum poses per wrist | Purpose |
| --- | --- | ---: | ---: | --- |
| A, flat | `fit` | 1 | 8 | Initial hand–eye estimate |
| A, unchanged | `hold` | 0 | 3 | Unseen wrist poses for validation |
| B, tilted 25–35° | `tilt` | 1 | 3 | Joint fit with A |
| C, flat and moved ≥50 mm from A | `check` | 1 | 3 | Cross-camera validation |

Finish all views at one placement before moving the board. Vary wrist rotations about at least two independent axes. Two wrists require at least **37 observations**. Add new flat placements under `check_2`, `check_3` and so on to extend coverage. Run the same capture and solve commands as in the demo using the new paths.

### 4. Check the solution

[The solver](rua_handeye.py) initializes from PnP and Park hand–eye calibration, then minimizes a robust corner reprojection loss with fixed intrinsics. In each chain, a transform maps the frame on its right into the frame on its left.

```text
T_base_board = T_base_flange × T_flange_camera × T_camera_board    (wrist)
T_base_board = T_base_camera × T_camera_board                     (head)
```

Inspect `passed`, `failures` and `quality`. A profile must pass the per-frame 95th percentile limits of 2 px reprojection error and 4 mm planar error on flat views. The initial flat board height must agree within 3 mm. Geometry queries are restricted to the validated image regions. These thresholds describe the kit's acceptance tests. Physical positioning accuracy still needs measurement.

### 5. Recheck at startup

Lay the same board flat. Provide one new synchronized [Sample](rua_capture.py) per camera with matching device and base identifiers. The example assumes a two-wrist installation and a hardware adapter that supplies these samples.

```python
from rua_rig import Rig
from rua_recheck import recheck
from rua_live_geometry import snapshot

rig = Rig.load(profile_path, installation_id, base_id=base_id)
samples = {"head": head_sample, "left": left_sample, "right": right_sample}
report = recheck(rig, samples, board_surface_above_table_mm=board_height_mm)
if not report["passed"]:
    raise RuntimeError((report["status"], report["failures"]))

# Remove the board and acquire a fresh, synchronized pair.
head = snapshot(rig, "head", new_head)
left = snapshot(rig, "left", new_left)
# Pick the same physical feature in head.rgb and left.rgb after undistortion.
point = head.locate(head_uv, left, left_uv)
print(point.xyz_mm)
```

Only `consistent` passes. Check `invalid_capture`, `insufficient_coverage` or `conflict` before using a profile. Recheck compares cameras on the observed plane. All cameras can agree despite a shared base offset or yaw error. Verify absolute placement with an independent reference point and check the tool offset separately. Recalibrate after changing a mount, lens or crop.

## Reproduce the synthetic checks

```sh
python -m unittest discover -s tests -v
python rua_board_range.py
python rua_validate_rig.py
python rua_validate_burst.py
```

These scripts write to `results/`. Compare against the tracked [board visibility trials](validation/range.json), [72 noise trials](validation/synthetic.json) and [single-frame versus burst comparison](validation/burst.json). In the simulated 640 × 480 head-camera setup the standard board had too few corners and the wide board passed. At 1280 × 960 both passed. The noise trials passed 24/24 at the lowest perturbation and 0/24 at both higher levels.

To rebuild the two PDFs, install `python -m pip install -r requirements-print.txt` and run `python rua_board.py`. The print test also requires Poppler's `pdftoppm`. It checks page size, both rulers and decoded corner locations on the shipped PDFs.
