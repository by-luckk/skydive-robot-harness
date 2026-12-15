# Isaac Sim worker

The worker runs one RoboDojo environment per process. The reference setup used Linux x86-64, an NVIDIA RTX PRO 6000 Blackwell with Vulkan, CUDA 12.9, Python 3.11, Isaac Sim 5.1.0, Isaac Lab 0.54.3, PyTorch 2.7.0+cu128, NumPy 1.26.0, Pillow 11.3.0 and mujoco-core 4.1.0. The GUI and simulator use separate Python environments.

## Source and assets

Run this on the Linux GPU machine. Use a clean checkout in your home directory for the default SSH path. Requirements for the downloader are Git, curl and Python 3.11+.

```bash
cd "$HOME"
git clone https://github.com/by-luckk/skydive-robot-harness.git
cd skydive-robot-harness
PYTHON=python3.11 ./reproduce prepare
```

The preparation command checks out [RoboDojo at 1c17559](https://github.com/RoboDojo-Benchmark/RoboDojo/tree/1c1755931445fa74c4ccf3a6dcd240fc9bf2f85e) in `native/RoboDojo` and initializes the three pinned submodules. [The downloader](native_assets.py) fetches just the 173 files in [assets.lock.json](assets.lock.json), about 1.08 GB, from the [RoboDojo dataset at 7289160](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/tree/7289160159f99f9a65d3dc56921b053e14676326/Assets). It verifies SHA-256, reuses matching files and refuses to overwrite mismatches. No training data or weights are needed.

| Separate operation | Command from repository root |
| --- | --- |
| Fetch source only | `PYTHON=python3.11 ./reproduce prepare --source-only` |
| Resume asset download | `PYTHON=python3.11 ./reproduce assets` |
| Check assets in a different pinned checkout | `SKY_DOJO=/absolute/path/to/RoboDojo PYTHON=python3.11 ./reproduce assets` |
| Desktop or CPU check only | `PYTHON=python3.12 ./reproduce assets --robot-only` |

See [upstream installation and asset documentation](https://robodojo-benchmark.com/doc/usage/install-and-download/) for the full distribution. RoboDojo, Isaac Sim, the robot models, scenes and materials retain their upstream terms. The NVIDIA runtime may also fetch Kit extensions and materials on first launch.

## Python environment

If you have the matching RoboDojo runtime already, activate it and skip ahead to [worker configuration](#worker-configuration). We ran the ten replays in an existing environment. We separately tested a fresh pinned source tree with the 173-file subset on the pickup task. A full driver and simulator installation from a blank machine was not part of that validation.

For a new runtime, follow the [pinned installer](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/1c1755931445fa74c4ccf3a6dcd240fc9bf2f85e/scripts/install.sh) with a working NVIDIA driver, CUDA toolkit, Vulkan, CMake, build-essential, ffmpeg and Conda. Confirm `nvidia-smi` and `nvcc --version` first. Review the applicable NVIDIA terms before continuing. The upstream Isaac Lab install step sets `OMNI_KIT_ACCEPT_EULA=YES`. Run it only after accepting those terms.

```bash
conda create -y -n RoboDojo python=3.11
conda activate RoboDojo
cd "$HOME/skydive-robot-harness/native/RoboDojo"
python -m pip install -r scripts/requirements.txt
python -m pip install opencv-python-headless==4.11.0.86 pillow matplotlib scipy==1.15.3 scikit-learn
python -m pip install numpy==1.26.0
bash scripts/install.sh --from isaacsim
python -m pip install mujoco-core==4.1.0 pillow==11.3.0
python utils/update_embodiment_config_path.py
cd "$HOME/skydive-robot-harness"
```

Starting at `isaacsim` preserves the submodule commits from `prepare`. The upstream full installer updates submodules to remote branch tips and can change the environment.

## Worker configuration

From `~/skydive-robot-harness` with the worker Python environment active, confirm `command -v python` points to that environment. Create a local `worker.env` after reviewing the terms above. This file is sourced by Bash on the worker and ignored by Git. Keep any existing custom settings if updating it.

```bash
python -c 'import sys, numpy, mujoco, PIL, torch; print(sys.executable, torch.cuda.is_available())'
printf 'SKY_PYTHON=%q\n' "$(command -v python)" > worker.env
printf '%s\n' 'export OMNI_KIT_ACCEPT_EULA=YES' >> worker.env
```

If needed, add `SKY_DOJO=/absolute/path/to/RoboDojo` for an existing checkout or export site-specific `CUDA_HOME` and `VK_ICD_FILENAMES`. Defaults are `native/RoboDojo` and `native/.venv/bin/python`. The worker uses logical GPU 0. Keep both checkouts on the same skydive-robot-harness commit.

## Run locally or over SSH

For a headless smoke test on the Linux worker, the prepared Python 3.11 runtime also has the libraries needed for request replay. No desktop is required.

```bash
cd "$HOME/skydive-robot-harness"
unset SKY_HOST
SKY_CLIENT_PYTHON="$(command -v python)" ./reproduce replay general_pickup
```

For the original split setup, run these commands from a second checkout on the Mac. Configure SSH and verify the worker's host key first. Use your own SSH alias with working noninteractive SSH and SCP. No separate TCP service is needed.

```bash
export SKY_HOST=isaac-worker
export SKY_DIR=skydive-robot-harness
export PYTHON=python3.12
ssh -T -oBatchMode=yes "$SKY_HOST" 'cd skydive-robot-harness && test -r worker.env && git rev-parse HEAD'
git rev-parse HEAD
./reproduce check
./reproduce replay general_pickup
./reproduce replay all
```

`SKY_DIR` is relative to the remote home directory, or an absolute path without spaces. With `SKY_HOST` unset the launcher runs the worker in the same checkout. SSH starts the evaluator and carries one outstanding request at a time. SCP copies the journal back at the end.

## Diagnose a mismatch

- Look in `native/logs/sky/RUN_ID.log` on the worker for Kit, GPU or extension errors. Verify the NVIDIA extension registry and material endpoints are reachable. Check the Python environment and version pins before changing the controller.
- Client outputs are under `results/sky-isaac/RUN_ID/`. Compare `comparison.json`, `events.jsonl` and `evaluation.jsonl`. A new run always has its own ID. A broken connection invalidates an episode.
- `replay` feeds the saved motion requests, including rejected ones. Local visual checks and end commands create no worker request. Closing the pipe triggers a final task check when needed. `desktop` instead re-executes local vision and can reveal pixel-level differences.
- If Qt cannot start on Linux, check the Qt platform dependencies. For movie captions on Linux install Noto Sans CJK and DejaVu Sans Mono. The original live UI used macOS fonts.
