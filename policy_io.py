"""Pipe protocol for models. The caller selects the task at launch, not via requests."""

import base64
import io
import json
import sys

import mujoco as mj
import numpy as np
from PIL import Image

from x5_scene import CAMS, HEIGHT, WIDTH

STATE = {
    side + "_" + key: length
    for side in ("left", "right")
    for key, length in (
        ("arm_joint_state", 6),
        ("ee_joint_state", 1),
        ("ee_pose", 7),
        ("gripper_width_m", 0),
    )
}


def safe_observation(obs):
    """Fail closed on any unexpected camera, field, dimension or non-finite value."""
    if (
        set(obs) != {"vision", "state"}
        or set(obs["vision"]) != set(CAMS)
        or set(obs["state"]) != set(STATE)
    ):
        raise ValueError("invalid observation")
    for image in obs["vision"].values():
        if image.dtype != np.uint8 or image.shape != (HEIGHT, WIDTH, 3):
            raise ValueError("invalid frame")
    for name, n in STATE.items():
        value = np.asarray(obs["state"][name])
        if value.shape != ((n,) if n else ()) or not np.isfinite(value).all():
            raise ValueError("invalid robot state")
    return obs


def pack(obs, *, jpeg=False):
    safe_observation(obs)
    vision = {}
    for key in CAMS:
        out = io.BytesIO()
        frame = Image.fromarray(obs["vision"][key])
        if jpeg:
            frame.save(out, "JPEG", quality=92, subsampling=0)
        else:
            frame.save(out, "PNG", compress_level=1)
        vision[key] = base64.b64encode(out.getvalue()).decode("ascii")
    return {"vision": vision, "state": {k: obs["state"][k] for k in STATE}}


def joint_target(values, model):
    # 25 Hz. Six revolute positions (rad) and normalized gripper per side.
    if (
        type(values) is not list
        or len(values) != 14
        or any(type(v) not in (int, float) for v in values)
    ):
        raise ValueError
    a = np.asarray(values, dtype=float)
    if a.shape != (14,) or not np.all(np.isfinite(a)):
        raise ValueError
    a = a.reshape(2, 7)
    limits = model.jnt_range[:16].reshape(2, 8, 2)[:, :6]
    if (
        np.any(a[:, :6] < limits[:, :, 0])
        or np.any(a[:, :6] > limits[:, :, 1])
        or np.any((a[:, 6] < 0) | (a[:, 6] > 1))
    ):
        raise ValueError
    return a


def serve(choice, *, port=None, output=None):
    # No listener, Python evaluation, path or environment introspection.
    if port is None:
        raise ValueError("NativePort required")
    try:
        for line in sys.stdin:
            try:
                if len(line) > 2048:
                    raise ValueError
                result = port.request(json.loads(line))
            except (
                ValueError,
                TypeError,
                KeyError,
                OverflowError,
                RecursionError,
                mj.FatalError,
            ):
                result = {"error": "invalid_or_unreachable_action"}
            print(
                json.dumps(result, allow_nan=False, separators=(",", ":")),
                file=output,
                flush=True,
            )
    finally:
        port.close()
