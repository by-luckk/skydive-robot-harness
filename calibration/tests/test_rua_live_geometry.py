import unittest
from dataclasses import replace

import numpy as np

from rua_capture import Sample
from rua_live_geometry import snapshot
from rua_rig import Rig
from tests.test_rua_rig import fixture


class Live(unittest.TestCase):
    def setUp(self):
        cfg = fixture()
        cfg["base_id"] = "base"
        cfg["coverage"] = {
            name: [[100, 120], [540, 120], [540, 380], [100, 380]]
            for name in ("head", "wrist")
        }
        self.rig = Rig(cfg, "fixture", base_id="base")
        t = np.array(cfg["cameras"]["head"]["T_base_camera_mm"])
        t[0, 3] += 160
        flange = t @ np.linalg.inv(cfg["cameras"]["wrist"]["T_flange_camera_mm"])
        self.head = Sample(
            np.zeros((480, 640, 3), dtype=np.uint8), 1_000_000, True, "base", "clk"
        )
        self.hand = replace(
            self.head,
            T_base_flange_mm=flange,
            fk_time_ns=1_000_000,
            fk_source="measured",
        )

    def test_real_interface(self):
        head = snapshot(self.rig, "head", self.head)
        wrist = snapshot(self.rig, "wrist", self.hand)
        pt = head.locate((320, 240), wrist, (220, 240))
        np.testing.assert_allclose(pt.xyz_mm, [0, 0, 15], atol=1e-6)
        np.testing.assert_allclose(head.plane((320, 240), 15), pt.xyz_mm, atol=1e-6)
        with self.assertRaises(ValueError):
            head.plane((20, 20), 15)
        with self.assertRaises(ValueError):
            head.locate(
                (320, 240),
                snapshot(self.rig, "wrist", replace(self.hand, clock_id="b")),
                (220, 240),
            )

    def test_bad_fk(self):
        for stale in [
            replace(self.hand, base_id="b"),
            replace(self.hand, fk_time_ns=100_000_000),
            replace(self.hand, stationary=False),
            replace(self.hand, fk_source="command"),
        ]:
            with self.assertRaises(ValueError):
                snapshot(self.rig, "wrist", stale)
