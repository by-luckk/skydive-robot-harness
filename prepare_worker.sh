#!/usr/bin/env bash
# Prepare a separate, pinned checkout. Does not install drivers or accept licenses.
set -euo pipefail
cd "$(dirname "$0")"
pin=1c1755931445fa74c4ccf3a6dcd240fc9bf2f85e
dest=native/RoboDojo
if [[ ! -d "$dest/.git" ]]; then
  if [[ -e "$dest/pyproject.toml" ]]; then
    echo "Existing source in $dest. Set SKY_DOJO for an existing installation instead." >&2
    exit 1
  fi
  git init -q "$dest"
  git -C "$dest" remote add origin https://github.com/RoboDojo-Benchmark/RoboDojo.git
fi
if ! git -C "$dest" rev-parse --verify HEAD >/dev/null 2>&1; then
  git -C "$dest" fetch --depth=1 origin "$pin"
  git -C "$dest" checkout --detach "$pin"
fi
[[ "$(git -C "$dest" rev-parse HEAD)" == "$pin" ]] || { echo 'RoboDojo revision mismatch' >&2; exit 1; }
git -C "$dest" submodule update --init --depth=1 -- third_party/IsaacLab third_party/curobo XPolicyLab
git -C "$dest" submodule status
if [[ "${1:-}" == --source-only ]]; then exit 0; fi
export SKY_DOJO="$PWD/$dest"
"${PYTHON:-python3}" native_assets.py
