# X5 Tabletop

[Watch all 96 trials](https://by-luckk.github.io/skydive-robot-harness/tabletop/) · [Trial metrics](episodes.csv) · [中文说明](README.zh-CN.md)

The RUA scripts control two simulated ARX X5 arms. Astra assisted with policy development and debugging. The control loop runs Python vision, kinematics and trajectory code without a model call. These development trials stay separate from the [Skydive × RoboDojo gallery](../latest/).

| Task | Passed | Coverage | Watch |
| --- | ---: | --- | --- |
| Sliding drawers | 52/64 | One pose per fixture. Each yaw direction passed 26/32. | [Oblique](https://by-luckk.github.io/skydive-robot-harness/tabletop/#D06) · [Incomplete release](https://by-luckk.github.io/skydive-robot-harness/tabletop/#D54) |
| Hinged doors | 11/12 | Four doors at three orientations each. | [Open](https://by-luckk.github.io/skydive-robot-harness/tabletop/#H02) · [Short](https://by-luckk.github.io/skydive-robot-harness/tabletop/#H11) |
| NeDO shirts | 16/20 | Five cuts. Flat 5/5, shifted and rotated 5/5, dropped 6/10. | [Spread first](https://by-luckk.github.io/skydive-robot-harness/tabletop/#C07) · [Same cut A](https://by-luckk.github.io/skydive-robot-harness/tabletop/#C11) · [Same cut B](https://by-luckk.github.io/skydive-robot-harness/tabletop/#C12) |

## Start with a door

From the repository root, use Python 3.12 with a working OpenGL context. The door example includes all required scene assets. On headless NVIDIA Linux set `MUJOCO_GL=egl`. Use a distinct run name for each attempt.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r tabletop/requirements.txt
python -m unittest tabletop.test_tabletop
python -m tabletop.run x5_door 0 door-demo 1
python -m tabletop.score results/tabletop/door-demo
```

The arguments are task, zero-based layout, new run name and seed. An episode writes camera observations, commands and a separate physics audit under `results/tabletop/`. Check `verdict.json` after scoring. The operator records observations as JPEGs for review. The policy receives lossless images. The original sample H02 opened 44.26° after release. Rendering and solver versions can affect a rerun.

## Optional asset preparation

The drawer generator, original garment meshes, reference cloth evaluators, NeDO package and checkpoint are external dependencies. The gallery needs none of them. Use authorized local copies. The preparation command executes the local fixture generator and refuses to overwrite an existing collection. Set `RUA_ASSETS` to an absolute directory or use the ignored default `tabletop/private/`.

**Drawers.** Point `DRAWER_SRC` to a trusted codepolicy checkout containing `generalization/fixtures.py` and `geometry_selection.json`. The experiment used revision `a851db8a31e2f8699bfe56b14b342ab93b1c5a51`. The builder stages 48 single drawers and 16 active-drawer variants from eight twin designs. Layouts 0–63 use the ordering in [furniture.py](furniture.py). Seed 0 is frontal, 1 and 2 use opposite offsets. The recorded drawer set uses the latter two.

```sh
python -m tabletop.prepare drawers "$DRAWER_SRC"
python -m tabletop.run x5_drawer 5 drawer-demo 2
python -m tabletop.score results/tabletop/drawer-demo
```

**Shirts.** Point `SHIRT_SRC` to a shirt-codepolicy checkout with `real2sim-yellow-tee/mesh/` and the evaluation tools (tested revision `1d41ed831235ab8b9062488f40e5b44e1cd07bb4`). Set `NEDO_SRC` to a local [NeDO](https://zhoujingyu.com/nedo/) inference checkout, tested at revision `7fdfb8c074c44d8257089f992e37cb431ed58933` with `config.yaml` and `checkpoints/2026-12-08.pt`. Use a CUDA worker environment with the tabletop requirements, NeDO inference dependencies, trimesh and SciPy. The reference worker used PyTorch 2.7.0+cu128, Warp 1.18.0 and Triton 3.5.1. Set `RUA_WORKER_PYTHON` to its interpreter if different from the client. Run the evaluator in the worker environment.

```sh
export RUA_ASSETS="${RUA_ASSETS:-$PWD/tabletop/private}"
python -m tabletop.prepare shirts "$SHIRT_SRC"
ln -s "$NEDO_SRC" "$RUA_ASSETS/nedo"
export PYTHONPATH="$NEDO_SRC:$SHIRT_SRC/cloth-code-policy:$SHIRT_SRC/cloth-code-policy/real2sim:$SHIRT_SRC/newton-vbd-p7-shirt${PYTHONPATH:+:$PYTHONPATH}"
python -m tabletop.run x5_shirt 1 shirt-demo 2
"${RUA_WORKER_PYTHON:-python}" -m tabletop.score results/tabletop/shirt-demo
```

Layouts 0 and 1 use independent sewn meshes. Layouts 2–4 modify the first cut. Panels are scaled to 46% in-plane and subdivided once. The collar starts roughly toward image right. Seed 0 is flat, 1 shifts and rotates the tee, 2–9 release it under gravity for 1.36 s. The gallery includes two drops per cut. These conditions do not cover arbitrary tangled garments.

## Observation and scoring

- [run.py](run.py) starts a worker and a policy over pipes. [agent.py](agent.py) sees a language goal, calibrated head and wrist RGB, and arm and gripper readings. The [shared observation validator](../policy_io.py) rejects unexpected fields. [policy.py](policy.py) uses the shared [kinematics](../native_rua.py) with no object model. [handle.py](handle.py) estimates handle pose from multiple views. The shirt policy estimates the visible perimeter from RGB and first spreads narrow bundles.
- The [worker](worker.py) accepts an empty observation request, a wait of 1–250 ticks or a path of 1–10 dual-arm targets at 25 Hz. Each target has six joint positions in radians and one normalized opening per arm. The entire path is validated before motion. The trusted policy never receives asset IDs, seeds, segmentation, depth, object state, contacts, cloth nodes or scores. Process separation is for reproducibility, not a security sandbox.
- [score.py](score.py) samples furniture contact every 40 ms. Both fingers on one hand must exceed 0.05 N on the handle for at least three samples. Both hands must release, with no sampled arm collision. Drawers must retain 90% of travel and doors at least 30°. Among 52 drawer passes, 23 recorded simultaneous bilateral grasps and 29 used a single hand.
- [NeDO](solver.py) uses a 4 ms step, 13 iterations and moving pad colliders. Coupling is one-way. The grippers move the fabric without pins, attachment constraints or folding boards. Cloth reaction forces do not feed back to the arms. Each fold requires the same cloth points to stay in each gripper with at least 25 mm median lift. Fold left, then right, then bring the hem toward the collar. Verify release and stability over four samples spaced 120 ms apart. The final footprint must fit within 75% and 65% of the original spans and 42% of the original area, with height at most 90 mm. The additional strict alignment protocol passed 0/20 and is reported separately.
- Each row in [episodes.csv](episodes.csv) corresponds to one video. Times are simulation seconds. MP4s are web encodes of the three-camera replays at 25 fps. Camera frames are sampled at tick boundaries, so video duration can differ slightly from the simulated interval. Run `python tools/tabletop_gallery.py --check` to check all media hashes, verdicts and the browser index.

The bundled [X5 model](Assets/Robots/x5/NOTICE.txt) includes converted RoboDojo robot assets under [Apache-2.0](Assets/Robots/LICENSE) and reference configuration under its [original license](Assets/Robots/x5/official/LICENSE). No third-party drawer generator, garment mesh or solver weights are bundled.
