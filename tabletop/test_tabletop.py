"""Headless regression tests. No site-specific assets or OpenGL context required."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from policy_io import STATE, safe_observation
from x5_scene import CAMS

from . import patterns, score
from .run import run
from .tasks import get_choice
from .worker import Bench, Port


class TabletopTests(unittest.TestCase):
    def test_catalog(self):
        for task, count, seeds in (
            ("x5_drawer", 64, 3),
            ("x5_door", 4, 3),
            ("x5_shirt", 5, 10),
        ):
            self.assertEqual(get_choice(task, seeds - 1, count - 1).task, task)
            for pair in ((0, -1), (0, count), (seeds, 0), (-1, 1), (True, 0)):
                with self.assertRaises(ValueError):
                    get_choice(task, *pair)
        with self.assertRaises(ValueError):
            run("x5_door", 0, "../bad")

    def test_all_hinges(self):
        for i in range(4):
            for seed in range(3):
                sim = Bench(get_choice("x5_door", seed, i))
                self.assertEqual(len(sim.pads), 4)
                self.assertEqual(sim.m.ncam, 3)
                self.assertEqual(set(sim.state()), set(STATE))
                self.assertEqual(np.sign(sim.meta["yaw_deg"]), [0, 1, -1][seed])
                sim.advance(2)
                self.assertTrue(np.isfinite(sim.d.qpos).all())

    def test_port(self):
        sim = Bench(get_choice("x5_door"))
        port = Port.__new__(Port)
        port.sim = sim
        port.cameras = Mock()
        port._cached = None
        raw = {
            "vision": {cam: np.zeros((480, 640, 3), dtype=np.uint8) for cam in CAMS},
            "state": sim.state(),
        }
        port.cameras.observe.return_value = raw
        first = port.request({})
        self.assertEqual(set(first), {"vision", "state"})
        self.assertEqual(set(first["vision"]), set(CAMS))
        with self.assertRaises(ValueError):
            safe_observation(dict(raw, score=1))
        row = ([0.0] * 6 + [1.0]) * 2
        for bad in (
            {"path": [row, row[:-1]]},
            {"path": [row] * 11},
            {"path": []},
            {"path": [row], "depth": True},
            {"wait": False},
            {"wait": 251},
            {"camera": "top"},
            {"layout": 0},
            {"score": True},
            {"action": "restart"},
        ):
            with self.assertRaises(ValueError):
                port.request(bad)
        self.assertEqual(sim.tick_no, 0)
        self.assertEqual(first, port.request({}))
        port.cameras.observe.assert_called_once()
        port.request({"path": [row, row]})
        port.request({"wait": 1})
        self.assertEqual(sim.tick_no, 30)

    def test_release_repeatable(self):
        rest = np.array([[-0.2, 0, 0.004], [0.12, 0.1, 0.005], [0, -0.16, 0.006]])
        a, ticks = patterns.release(rest, 2, 1)
        b, _ = patterns.release(rest, 2, 1)
        c, _ = patterns.release(rest, 3, 1)
        self.assertEqual(ticks, 340)
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.allclose(a, c))

    def test_furniture_threshold(self):
        with tempfile.TemporaryDirectory() as path:
            p = Path(path)
            (p / "episode.json").write_text(
                json.dumps({"task": "x5_drawer", "layout": 1, "seed": 0})
            )
            (p / "asset.json").write_text(
                json.dumps({"asset_id": "test", "yaw_deg": 0})
            )

            def grade(fraction=0.9, released=True):
                (p / "assessment.json").write_text(
                    json.dumps(
                        {
                            "seconds": 5,
                            "final_mm": 100 * fraction,
                            "travel_mm": 100,
                            "fraction": fraction,
                            "per_hand_samples": [3, 0],
                            "four_pads_samples": 0,
                            "arm_contact_samples": 0,
                            "released": released,
                        }
                    )
                )
                return score.furniture(p)["pass"]

            self.assertTrue(grade())
            self.assertFalse(grade(0.899))
            self.assertFalse(grade(1, False))


if __name__ == "__main__":
    unittest.main()
