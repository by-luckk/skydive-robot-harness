"""Matched single vs stationary burst measurement using synthetic camera images."""

import json
import tempfile
from pathlib import Path

import cv2
import numpy as np

from rua_burst import combine
from rua_capture import Capture, Sample
from rua_handeye import evaluate, read_capture, transform
from tests.test_rua_handeye import rot, scene, score


def experiment(root, n=16):
    spec, _, gt = scene(render=root)
    frames = spec.pop("frames")
    cfg = {**spec, "base_id": "fixture", "clock_id": "clock"}
    sessions = {
        label: Capture.create(root / label, **cfg) for label in ("first", "mean")
    }
    rng = np.random.default_rng(57)
    for i, f in enumerate(frames):
        image = cv2.imread(str(root / f["image"]), cv2.IMREAD_GRAYSCALE)
        samples = []
        for j in range(n):
            t = (i * 1000 + j * 30) * 1_000_000
            more = {}
            if f["camera"] != "head":
                # Independent readout jitter, not an offset of the full base frame.
                true = np.array(f["T_base_flange_mm"])
                noisy = transform(
                    rot(rng.normal(0, 0.10, 3)) @ true[:3, :3],
                    true[:3, 3] + rng.normal(0, 0.5, 3),
                )
                more = {
                    "fk_time_ns": t + 1_000_000,
                    "fk_source": "measured",
                    "T_base_flange_mm": noisy,
                }
            noise = rng.normal(0, 3, image.shape)
            rgb = cv2.cvtColor(
                np.clip(np.rint(image + noise), 0, 255).astype(np.uint8),
                cv2.COLOR_GRAY2RGB,
            )
            samples.append(Sample(rgb, t, True, "fixture", "clock", **more))
        for label, s in zip(
            ("first", "mean"), (samples[0], combine(samples)), strict=True
        ):
            sessions[label].add(f["camera"], f["split"], s)
    result = {
        "synthetic": True,
        "frames_per_pose": n,
        "observations": len(frames),
        "noise": {"gray_std": 3, "flange_xyz_std_mm": 0.5, "rotation_std_deg": 0.10},
    }
    for key, session in sessions.items():
        out = evaluate(*read_capture(session.finish()))
        result[key] = {
            "passed": out["passed"],
            "failures": out["failures"],
            "errors": score(out, gt),
            "quality": out["quality"],
        }
    return result


if __name__ == "__main__":
    Path("results").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as d:
        data = experiment(Path(d))
    Path("results/burst.json").write_text(
        json.dumps(data, indent=2, allow_nan=False)
    )
    for k in ["first", "mean"]:
        print(k, data[k]["passed"], data[k]["errors"], data[k]["failures"][:2])
