#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
[[ $# == 4 && "$1" =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]{0,100}$ ]] || exit 2
if [[ -f worker.env ]]; then source ./worker.env; fi
: "${SKY_PYTHON:=$PWD/native/.venv/bin/python}"
: "${SKY_DOJO:=$PWD/native/RoboDojo}"
: "${OMNI_KIT_ACCEPT_EULA:?Set in worker.env after reviewing the NVIDIA license}"
export SKY_DOJO OMNI_KIT_ACCEPT_EULA
mkdir -p native/logs/sky
exec 3>&1
set -C
exec >"native/logs/sky/$1.log" 2>&1
export PATH="$(dirname "$SKY_PYTHON"):$PATH"
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 SKY_MOTION=1
export CC=gcc CXX=g++ LDSHARED="gcc -shared"
profile=$("$SKY_PYTHON" -c 'import sys; from catalog import SUITE; print(SUITE[sys.argv[1]]["version"])' "$2")
export PYTHONPATH="$PWD/profiles/$profile:$PWD:$SKY_DOJO:$SKY_DOJO/XPolicyLab"
unset MUJOCO_GL MUJOCO_EGL_DEVICE_ID
exec "$SKY_PYTHON" -u sky_score.py "$@"
