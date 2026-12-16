"""Reproducible synthetic validation of the calibration pipeline, no real motion."""

import json
import tempfile
from pathlib import Path

import cv2
import numpy as np

from rua_handeye import evaluate, project, stats
from rua_rig import lens
from tests.test_rua_handeye import scene, score


def raised_probe(camera, truth):
    # Independent 3D test grid. Probe heights are given, not measured.
    k, d = lens(camera)
    T = np.array(camera["T_base_camera_mm"])
    points = np.array(
        [
            (x, y, z)
            for x in range(-240, 241, 40)
            for y in range(-160, 161, 40)
            for z in [103.0, 203.0, 303.0]
        ]
    )
    uv = project(camera, np.linalg.inv(truth), points)
    valid = (uv >= 0).all(1) & (uv < camera["resolution"]).all(1)
    pts = points[valid]
    rays = (
        np.c_[
            cv2.undistortPoints(uv[valid].reshape(-1, 1, 2), k, d).reshape(-1, 2),
            np.ones(len(pts)),
        ]
        @ T[:3, :3].T
    )
    restored = T[:3, 3] + rays * ((pts[:, 2:3] - T[2, 3]) / rays[:, 2:3])
    return stats(np.linalg.norm(pts - restored, axis=1))


def run(n=24):
    with tempfile.TemporaryDirectory() as tmp:
        spec, views, truth = scene(render=Path(tmp))
        result = evaluate(spec, views)
        images = {
            "frames": len(views),
            "detected_corners": sum(len(v.uv) for v in views),
            "passed": result["passed"],
            "known_pose_error": score(result, truth),
            "quality": result["quality"],
        }
    return {
        "synthetic": True,
        "render": images,
        "corners": stress(n, (0.25, 0.15, 0.025)),
        "moderate": stress(n, (0.5, 0.5, 0.1)),
        "large": stress(n, (1.0, 1.0, 0.25)),
    }


def stress(n, noise):
    rows = []
    for i in range(n):
        spec, views, truth = scene(100 + i, noise=noise)
        try:
            result = evaluate(spec, views)
        except ValueError as e:
            rows.append({"seed": 100 + i, "passed": False, "rejected": str(e)})
            continue
        rows.append(
            {
                "seed": 100 + i,
                "passed": result["passed"],
                "reasons": result["failures"],
                "grid_p95_mm": raised_probe(result["cameras"]["head"], truth["head"])[
                    "p95"
                ],
                "known_pose_error": score(result, truth),
                "head_check_mm": result["quality"]["head_check"]["plane_mm"]["p95"],
                "worst_wrist_hold_mm": max(
                    result["quality"][key + "_hold"]["plane_mm"]["p95"]
                    for key in ["left", "right"]
                ),
            }
        )
    passed = [r for r in rows if r["passed"]]
    errors = (
        {
            key: {
                unit: stats([r["known_pose_error"][key][unit] for r in passed])
                for unit in ["mm", "deg"]
            }
            for key in truth
        }
        if passed
        else {}
    )
    validation = (
        {
            key: stats([r[key] for r in passed])
            for key in ["head_check_mm", "worst_wrist_hold_mm", "grid_p95_mm"]
        }
        if passed
        else {}
    )
    return {
        "pixel_std": noise[0],
        "fk_translation_std_mm": noise[1],
        "fk_rotation_std_deg": noise[2],
        "n": n,
        "passed": len(passed),
        "passed_pose_errors": errors,
        "validation": validation,
        "trials": rows,
    }


if __name__ == "__main__":
    Path("results").mkdir(exist_ok=True)
    result = run()
    path = Path("results/synthetic.json")
    path.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(result["render"]["known_pose_error"])
    for level in ["corners", "moderate", "large"]:
        print(level, result[level]["passed"], result[level]["validation"])
