"""Persistent SSH transport for one RUA episode. One outstanding action at a time."""

import base64
import io
import json
import math
import os
import select
import subprocess
import time

import numpy as np
from PIL import Image

from policy_io import pack, safe_observation
from x5_scene import CAMS, HEIGHT, WIDTH

ISAAC = "native"
MAX_PACKET = 5 * 1024 * 1024


class Disconnected(OSError):
    """An outstanding command must never be retried on another connection."""


def unpack(data, *, jpeg):
    if set(data) != {"vision", "state"} or set(data["vision"]) != set(CAMS):
        raise ValueError
    vision = {}
    for key in CAMS:
        buf = base64.b64decode(data["vision"][key], validate=True)
        with Image.open(io.BytesIO(buf), formats=["JPEG" if jpeg else "PNG"]) as img:
            if img.mode != "RGB" or img.size != (WIDTH, HEIGHT):
                raise ValueError
            vision[key] = np.asarray(img)
    return safe_observation({"vision": vision, "state": data["state"]})


class SSHPort:
    """Policy uses lossless PNG. Only the operator can request the desktop transport."""

    def _exchange(self, payload):
        p = self.proc
        deadline = time.monotonic() + (600 if self.host == ISAAC else 30)
        p.stdin.write(payload + b"\n")
        p.stdin.flush()
        fd = p.stdout.fileno()
        raw = bytearray()
        while len(raw) <= MAX_PACKET:
            if not select.select([fd], [], [], max(0, deadline - time.monotonic()))[0]:
                raise Disconnected
            chunk = os.read(fd, 65536)
            if not chunk:
                raise Disconnected
            raw.extend(chunk)
            if raw.endswith(b"\n"):
                self.nbytes = len(raw)
                return json.loads(raw)
        raise Disconnected

    def request(self, msg):
        payload = json.dumps(msg, allow_nan=False, separators=(",", ":")).encode()
        if len(payload) > 2047:
            raise ValueError
        start = time.perf_counter()
        try:
            result = self._exchange(payload)
            if result != {"error": "invalid_or_unreachable_action"}:
                if self.panel:
                    if set(result) != {
                        "observation",
                        "renderer",
                        "seconds",
                        "compute_ms",
                        "instruction",
                    }:
                        raise ValueError
                    if not all(
                        math.isfinite(result[k]) for k in ("seconds", "compute_ms")
                    ):
                        raise ValueError
                    if not all(
                        isinstance(result[k], str) for k in ("renderer", "instruction")
                    ):
                        raise ValueError
                    result["observation"] = unpack(result["observation"], jpeg=True)
                else:
                    # Decode, validate, then re-encode before crossing the model boundary.
                    result = pack(unpack(result, jpeg=False))
                self.connected = True
                self.rtt_ms = (time.perf_counter() - start) * 1000
                return result
        except (
            OSError,
            TypeError,
            ValueError,
            KeyError,
            OverflowError,
            RecursionError,
            Image.DecompressionBombError,
        ) as exc:
            raise Disconnected from exc
        raise ValueError("动作无效或不可达")

    def close(self):
        p = self.proc
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=0.4)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        p.stdin.close()
        p.stdout.close()
