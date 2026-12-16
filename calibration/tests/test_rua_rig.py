"""Consumer contract tests with locally constructed arrays only."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from rua_rig import Rig, lens, rigid


def fixture():
    head = np.diag([1.0, -1.0, -1.0, 1.0])
    head[2, 3] = 800
    mount = np.eye(4)
    mount[:3, 3] = [12, 23, 34]
    camera = {
        "K": [[500, 0, 320], [0, 500, 240], [0, 0, 1]],
        "resolution": [640, 480],
    }
    return {
        "schema": "rua-rig-1",
        "rig_id": "fixture",
        "synthetic": False,
        "passed": True,
        "table_z_base_mm": -15.0,
        "cameras": {
            "head": {**camera, "T_base_camera_mm": head.tolist()},
            "wrist": {**camera, "T_flange_camera_mm": mount.tolist()},
        },
    }


class TestRig(unittest.TestCase):
    def test_legacy_calibration_without_coverage_still_displays(self):
        for p in (fixture(), dict(fixture(), base_id=None)):
            rig = Rig(p, "fixture")
            rgb = np.zeros((480, 640, 3), np.uint8)
            img, meta = rig.frame("head", rgb)
            self.assertEqual(img.shape, rgb.shape)
            self.assertEqual(meta["table_z_world_mm"], -15)
            self.assertIsNone(rig.coverage("head"))
            self.assertFalse(rig.covers("head", [320, 240]))
            with self.assertRaisesRegex(ValueError, "coverage"):
                rig.require_coverage("head", [320, 240])

    def test_id_and_base_binding(self):
        p = fixture()
        with self.assertRaises(ValueError):
            Rig(p, "other")
        with self.assertRaises(ValueError):
            Rig(p, "fixture", base_id="base")
        p["base_id"] = "base"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rig.json"
            path.write_text(json.dumps(p))
            Rig.load(path, "fixture", base_id="base")
            for invalid in ("other", "", None):
                with self.assertRaisesRegex(ValueError, "base_id"):
                    Rig.load(path, "fixture", base_id=invalid)

    def test_fail_closed_on_bad_profile(self):
        for key, value in [
            ("schema", "rua-rig-0"),
            ("passed", False),
            ("synthetic", True),
            ("failures", ["quality gate"]),
            ("table_z_base_mm", np.nan),
            ("table_z_base_mm", "120mm"),
            ("table_z_base_mm", [15.0]),
            ("cameras", {}),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                Rig({**fixture(), key: value}, "fixture")
        p = fixture()
        del p["cameras"]["head"]["T_base_camera_mm"]
        with self.assertRaises(ValueError):
            Rig(p, "fixture")
        p = fixture()
        p["cameras"]["wrist"]["T_flange_camera_mm"][0][0] = -1
        with self.assertRaises(ValueError):
            Rig(p, "fixture")
        for bad in (np.diag([1, 1, 1, 1.000005]), np.diag([1, 1, 1.01, 1])):
            with self.assertRaises(ValueError):
                rigid(bad)

    def test_camera_frame_composition(self):
        rig = Rig(fixture(), "fixture")
        flange = [[0, -1, 0, 10], [1, 0, 0, 15], [0, 0, 1, 70], [0, 0, 0, 1]]
        mat = np.array(rig.camera("wrist", flange)["T_world_from_opencv_mm"])
        np.testing.assert_allclose(mat[:3, 3], [-13, 27, 104])
        with self.assertRaises(ValueError):
            rig.camera("wrist")
        with self.assertRaises(ValueError):
            rig.camera("head", flange)
        with self.assertRaises(ValueError):
            rig.frame("head", np.zeros((640, 480, 3), np.uint8))

    def test_pinhole_only(self):
        c = fixture()["cameras"]["head"]
        c["dist"] = [0.01, -0.1, 0.003, 0.0005]
        _, d = lens(c)
        self.assertEqual(d.shape, (4,))
        for key, value in [
            ("model", "fisheye"),
            ("distortion_model", "equidistant"),
            ("camera_model", "KANNALA_BRANDT4"),
            ("fisheye", True),
            ("resolution", [640.001, 480]),
            ("dist", [[0, 0], [0, 0]]),
            ("dist", [np.inf, 0, 0, 0]),
            ("K", np.diag([0, 500, 1])),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                lens({**c, key: value})

    def test_coverage_in_rectified_pixels(self):
        p = fixture()
        p["cameras"]["head"]["dist"] = [-0.3, 0, 0, 0, 0]
        p["coverage"] = {"head": [[560, 200], [560, 280], [600, 280], [600, 200]]}
        rig = Rig(p, "fixture")
        raw = np.array([556.0, 230.0])
        k, d = lens(p["cameras"]["head"])
        rect = cv2.undistortPoints(raw.reshape(1, 1, 2), k, d, P=k).ravel()
        self.assertFalse(rig.covers("head", raw))
        self.assertTrue(rig.covers("head", rect))
        rig.require_coverage("head", rect)
        rgb = np.zeros((480, 640, 3), np.uint8)
        rgb[230, 556, 0] = 255
        out, meta = rig.frame("head", rgb)
        self.assertEqual(out.shape, rgb.shape)
        np.testing.assert_allclose(meta["K"], k)
        u, v = np.rint(rect).astype(int)
        self.assertGreater(out[v, u, 0], 40)

    def test_coverage_winding_boundary_and_isolation(self):
        poly = [[-5, 20], [420, 20], [420, 380], [20, 380]]
        for corners in (poly, poly[::-1], poly + [poly[0]]):
            p = dict(fixture(), coverage={"head": copy.deepcopy(corners)})
            rig = Rig(p, "fixture")
            query = [[120, 100], [420, 20], [530, 30], [-1, 20], [np.nan, 20]]
            np.testing.assert_array_equal(
                rig.covers("head", query), [True, True, False, False, False]
            )
            rig.require_coverage("head", query[:2])
            with self.assertRaises(ValueError):
                rig.require_coverage("head", query)
            self.assertFalse(rig.covers("wrist", [120, 100]))
            p["coverage"]["head"][0][0] = 10000
            rig.coverage("head")[:] = 0
            rig.camera("head")["K"][0][0] = 1
            self.assertTrue(rig.covers("head", [120, 100]))
            self.assertEqual(rig.camera("head")["K"][0][0], 500)

    def test_invalid_coverage(self):
        for coverage in [
            {"other": [[0, 1], [3, 4], [5, 8]]},
            {"head": [[0, 1], [3, 1], [5, 1]]},
            {"head": [[0, 1], [3, 1], [np.nan, 2]]},
            {"head": [[0, 0], [10, 0], [5, 5], [10, 10], [0, 10]]},
        ]:
            with self.assertRaises(ValueError):
                Rig(dict(fixture(), coverage=coverage), "fixture")


if __name__ == "__main__":
    unittest.main()
