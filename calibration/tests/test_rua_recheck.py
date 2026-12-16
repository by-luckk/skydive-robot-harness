"""Synthetic board observations for the startup check. No device or file I/O."""

import copy
import json
import unittest
from dataclasses import replace

import cv2
import numpy as np

from rua_board import board
from rua_capture import Sample
from rua_recheck import recheck
from rua_rig import Rig, lens
from tests.test_rua_rig import fixture


def model():
    p = fixture()
    p["base_id"] = "base"
    p["cameras"]["other"] = copy.deepcopy(p["cameras"]["wrist"])
    p["coverage"] = {}
    for name, c in p["cameras"].items():
        c["K"] = [[850, 0, 320], [0, 850, 240], [0, 0, 1]]
        c["dist"] = [-0.22, 0.08, 0.0008, 0.001, 0]
        p["coverage"][name] = [[5, 5], [634, 5], [634, 474], [5, 474]]
    return p


def capture(p, time=0, dx=0, pose=0):
    """Render one unknown placement using a separate forward projection."""
    samples = {}
    target = board(board_id=p.get("board_id", "standard"))
    nx, ny = target.getChessboardSize()
    width, height = nx * 200, ny * 200
    img = target.generateImage((width, height))
    src = np.float32([[0, 0], [width, 0], [width, height], [0, height]]) - 0.5
    a = np.deg2rad(11.0)
    r = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    x, y = np.asarray([nx, ny]) * target.getSquareLength() / 2
    xy = np.array([[-x, y], [x, y], [x, -y], [-x, -y]])
    world = np.c_[xy @ r.T + [dx, 0], np.full(4, p["table_z_base_mm"] + 3.0)]
    for i, (name, c) in enumerate(p["cameras"].items()):
        stamp = time + i * 1_000_000
        fields = {}
        if name == "head":
            cam = np.array(c["T_base_camera_mm"])
        else:
            cam = np.diag([1.0, -1.0, -1.0, 1.0])
            cam[:3, 3] = [(-1) ** i * 35, -20 + pose, 540 + i * 40]
            fields = {
                "fk_source": "measured",
                "fk_time_ns": stamp + 1_000_000,
                "T_base_flange_mm": cam @ np.linalg.inv(c["T_flange_camera_mm"]),
            }
        k, d = lens(c)
        local = (world - cam[:3, 3]) @ cam[:3, :3]
        px = local @ k.T
        dst = np.float32(px[:, :2] / px[:, 2:])
        hom = cv2.getPerspectiveTransform(src, dst)
        flat = cv2.warpPerspective(img, hom, (640, 480), borderValue=240)
        y, x = np.mgrid[:480, :640].astype(np.float32)
        grid = np.stack([x, y], axis=-1).reshape(-1, 1, 2)
        remap = cv2.undistortPoints(grid, k, d, P=k).reshape(480, 640, 2)
        raw = cv2.remap(flat, remap, None, cv2.INTER_LINEAR, borderValue=240)
        rgb = cv2.cvtColor(raw, cv2.COLOR_GRAY2RGB)
        samples[name] = Sample(rgb, stamp, True, "base", "time", **fields)
    return samples


def verify(p, group, height=3):
    rig = Rig(p, "fixture", base_id="base")
    before = rig.profile
    result = recheck(rig, group, board_surface_above_table_mm=height)
    assert before == rig.profile
    json.dumps(result, allow_nan=False)
    return result


class TestRecheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.batch = capture(model())

    def test_single_set_and_more_wrist_poses(self):
        p = model()
        single = copy.deepcopy(p)
        del single["cameras"]["other"], single["coverage"]["other"]
        selected = {k: self.batch[k] for k in single["cameras"]}
        self.assertTrue(verify(single, selected)["passed"])
        one = verify(p, self.batch)
        self.assertTrue(one["passed"], one)
        self.assertEqual(len(one["pairs"]), 3)
        for pair in one["pairs"]:
            self.assertGreater(pair["common"], 30)
            self.assertLess(pair["separation_mm"]["p95"], 2)
        second = capture(p, time=200_000_000, pose=40)
        result = verify(p, [self.batch, second])
        self.assertTrue(result["passed"], result)
        self.assertEqual(len(result["pairs"]), 7)

    def test_sensor_disagreement(self):
        frames = self.batch.copy()
        fk = frames["wrist"].T_base_flange_mm.copy()
        fk[0, 3] += 12
        frames["wrist"] = replace(frames["wrist"], T_base_flange_mm=fk)
        result = verify(model(), frames)
        self.assertFalse(result["passed"])
        self.assertEqual(result["status"], "conflict")
        self.assertEqual(len(result["failures"]), 2)
        self.assertIn("wrist", result["failures"][0])
        self.assertEqual(verify(model(), self.batch, 45)["status"], "conflict")

    def test_wide_board(self):
        p = dict(model(), board_id="wide")
        batch = capture(p)
        result = verify(p, batch)
        self.assertEqual(result["board_id"], "wide")
        self.assertTrue(result["passed"], result)
        self.assertEqual(verify(model(), batch)["status"], "insufficient_coverage")
        self.assertEqual(verify(p, self.batch)["status"], "insufficient_coverage")

    def test_board_moved_between_groups(self):
        p = model()
        second = capture(p, time=200_000_000, dx=25)
        self.assertTrue(verify(p, second)["passed"])
        result = verify(p, [self.batch, second])
        self.assertEqual(result["status"], "conflict")
        self.assertIn("1/head / 2/head", result["failures"][0])

    def test_missing_weak_and_disjoint_support(self):
        p = model()
        del p["coverage"]["head"]
        self.assertEqual(verify(p, self.batch)["status"], "insufficient_coverage")
        p["coverage"]["head"] = [[290, 220], [350, 220], [350, 250], [290, 250]]
        self.assertEqual(verify(p, self.batch)["status"], "insufficient_coverage")
        p["coverage"]["head"] = [[0, 0], [312, 0], [312, 479], [0, 479]]
        p["coverage"]["wrist"] = [[388, 0], [639, 0], [639, 479], [388, 479]]
        result = verify(p, self.batch)
        self.assertEqual(result["status"], "insufficient_coverage")
        self.assertTrue(any("shared" in f for f in result["failures"]))
        frames = self.batch.copy()
        frames["head"] = replace(frames["head"], rgb=np.zeros((480, 640, 3), np.uint8))
        self.assertEqual(verify(model(), frames)["status"], "insufficient_coverage")

    def test_inconsistent_capture_metadata(self):
        for change in (
            {"base_id": "wrong"},
            {"clock_id": "other"},
            {"fk_source": "command"},
            {"rgb": self.batch["other"].rgb},
            {"stationary": False},
            {"fk_time_ns": 20_000_000},
            {"image_time_ns": 100_000_000, "fk_time_ns": 100_000_000},
        ):
            batch = self.batch.copy()
            batch["wrist"] = replace(batch["wrist"], **change)
            self.assertEqual(verify(model(), batch)["status"], "invalid_capture")
        for group in ([], [self.batch, self.batch], {"head": self.batch["head"]}):
            self.assertEqual(verify(model(), group)["status"], "invalid_capture")

    def test_common_translation_is_unobservable(self):
        p = model()
        p["cameras"]["head"]["T_base_camera_mm"][0][3] += 90
        batch = self.batch.copy()
        for name in ("wrist", "other"):
            fk = batch[name].T_base_flange_mm.copy()
            fk[0, 3] += 90
            batch[name] = replace(batch[name], T_base_flange_mm=fk)
        result = verify(p, batch)
        self.assertTrue(result["passed"])
        self.assertIn("共同基座漂移", result["scope"])


if __name__ == "__main__":
    unittest.main()
