"""Synthetic tests only. No benchmark frames, assets or private camera data."""

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from rua_board import board, points
from rua_handeye import View, evaluate, project, read_capture, transform
from rua_rig import Rig


def rot(angles):
    return Rotation.from_euler("xyz", angles, degrees=True).as_matrix()


def scene(seed=37, render=None, noise=(0.25, 0.15, 0.025)):
    random = np.random.default_rng(seed)
    spec = {
        "rig_id": "TEST",
        "synthetic": True,
        "table_z_base_mm": 100,
        "board_surface_above_table_mm": 3,
        "cameras": {},
        "frames": [],
    }
    cr = rot([180, 0, 0])
    mounts = {
        "head": transform(cr @ rot([14, 0, 6]), [0, -180, 850]),
        "left": transform(rot([12, 30, -60]), [22, 34, 80]),
        "right": transform(rot([21, 8, 60]), [32, -18, 50]),
    }
    # Here only, ground truth is used for generation and scoring, never for fitting.
    poses = [
        transform(cr, [-87.5, 112.5, 103]),
        transform(rot([0, 0, -9]) @ cr, [15, 92, 103]),
        transform(rot([27, 0, 10]) @ cr, [-172, 126, 208]),
    ]
    views = []
    if render:
        src = board().generateImage((1400, 1800))
        corners = np.float32(
            [[-0.5, -0.5], [1399.5, -0.5], [1399.5, 1799.5], [-0.5, 1799.5]]
        )
    for name, mount in mounts.items():
        cam = spec["cameras"][name] = {
            "K": [[920, 0, 640], [0, 925, 480], [0, 0, 1]],
            "resolution": [1280, 960],
            "dist": [0] * 5 if render else [-0.08, 0.02, 0.001, -0.001, 0],
        }
        for split, n in [("fit", 12), ("hold", 4), ("check", 4), ("tilt", 3)]:
            target = poses[2 if split == "tilt" else int(split == "check")]
            for i in range(n if name != "head" else int(split != "hold")):
                if name == "head":
                    base = mount
                else:
                    r = cr @ rot(random.uniform(-28, 28, 3))
                    center = target[:3, 3] + target[:3, :3] @ np.array([87.5, 112.5, 0])
                    base = transform(
                        r, center - r @ random.uniform([-45, -30, 370], [45, 30, 490])
                    )
                flange = np.eye(4) if name == "head" else base @ np.linalg.inv(mount)
                b = np.linalg.inv(base) @ target
                obj = points()
                tag = f"{name}_{split}_{i}.png"
                if render:
                    uv = project(
                        cam,
                        b,
                        np.array([[0, 0, 0], [175, 0, 0], [175, 225, 0], [0, 225, 0]]),
                    ).astype("float32")
                    h = cv2.getPerspectiveTransform(corners, uv)
                    img = cv2.warpPerspective(src, h, (1280, 960), borderValue=253)
                    img = cv2.GaussianBlur(img, (5, 5), 0.8)
                    if not cv2.imwrite(str(render / tag), img):
                        raise ValueError
                    spec["frames"].append(
                        {
                            "camera": name,
                            "split": split,
                            "image": tag,
                            "stationary": True,
                            "T_base_flange_mm": flange.tolist(),
                        }
                    )
                else:
                    uv = project(cam, b, obj) + random.normal(
                        0, noise[0], (len(obj), 2)
                    )
                    err = transform(
                        rot(random.normal(0, noise[2], 3)),
                        random.normal(0, noise[1], 3),
                    )
                    views.append(
                        View(
                            name,
                            split,
                            flange if name == "head" else err @ flange,
                            obj,
                            uv,
                            tag,
                        )
                    )
    if render:
        (render / "capture.json").write_text(json.dumps(spec, indent=2))
        spec, views = read_capture(render / "capture.json")
    return spec, views, mounts


def score(profile, mounts):
    errors = {}
    for name, t in mounts.items():
        pred = np.array(
            profile["cameras"][name][
                "T_base_camera_mm" if name == "head" else "T_flange_camera_mm"
            ]
        )
        errors[name] = {
            "mm": float(np.linalg.norm(t[:3, 3] - pred[:3, 3])),
            "deg": float(
                np.rad2deg(Rotation.from_matrix(t[:3, :3].T @ pred[:3, :3]).magnitude())
            ),
        }
    return errors


class TestHandEye(unittest.TestCase):
    def test_image_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            spec, views, truth = scene(render=Path(tmp))
            ans = evaluate(spec, views)
            self.assertTrue(ans["passed"], ans["failures"])
            self.assertLess(max(x["mm"] for x in score(ans, truth).values()), 5)

    def test_noisy_rig(self):
        spec, views, truth = scene()
        ans = evaluate(spec, views)
        self.assertTrue(ans["passed"], ans["failures"])
        with self.assertRaises(ValueError):
            Rig(ans, "TEST")
        err = score(ans, truth)
        self.assertLess(err["left"]["mm"], 2)
        self.assertLess(err["head"]["mm"], 5)
        # Validation cannot affect fitting.
        for v in views:
            if v.name == "head" and v.split == "check":
                v.uv[:, 0] += 14
        bad = evaluate(spec, views)
        self.assertEqual(bad["cameras"], ans["cameras"])
        self.assertFalse(bad["passed"])
        bad["synthetic"] = False
        with self.assertRaises(ValueError):
            Rig(bad, "TEST")

    def test_held_out_bad_frame_and_degenerate_baseline(self):
        spec, views, _ = scene()
        keep = [v for v in views if v.name == "left" and v.split == "hold"]
        v = keep[0]
        ix = [0, 2, 5, 18, 22, 25, 42, 47]
        v.obj, v.uv = v.obj[ix], v.uv[ix]
        v.flange[0, 3] += 20
        out = evaluate(spec, views)
        self.assertFalse(out["passed"])
        self.assertTrue(any(v.tag in msg for msg in out["failures"]))
        keep[1].flange = keep[2].flange.copy()
        keep[1].flange[0, 3] += 0.1
        with self.assertRaisesRegex(ValueError, "duplicate"):
            evaluate(spec, views)

    def test_extra_placement(self):
        from dataclasses import replace

        spec, views, _ = scene()
        more = [replace(v, split="check_2") for v in views if v.split == "check"]
        # Separate placements are scored separately and cannot change the fit.
        more[0].uv = more[0].uv + 9
        ans = evaluate(spec, views + more)
        self.assertIn("head_check_2", ans["quality"])
        self.assertFalse(ans["passed"])

    def test_degenerate(self):
        spec, views, _ = scene()
        for v in views:
            if v.name == "left":
                v.flange[:3, :3] = np.eye(3)
        with self.assertRaisesRegex(ValueError, "rotations"):
            evaluate(spec, views)

    def test_board_height(self):
        spec, views, _ = scene()
        spec["table_z_base_mm"] += 15
        self.assertFalse(evaluate(spec, views)["passed"])


if __name__ == "__main__":
    unittest.main()
