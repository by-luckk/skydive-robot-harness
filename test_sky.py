"""No desktop, GPU or layout required."""

import unittest
from types import SimpleNamespace

import numpy as np
from sky_motion import SkyPlan
from sky_vision import snap, translate

from policy_io import safe_observation
from sky_calibration import (
    pixel_to_xy,
    tcp_xyz,
    wrist_pixel_to_xy,
    xy_to_pixel,
    xy_to_wrist_pixel,
)
from sky_score import finalize
from x5_scene import CAMS


def state():
    out = {}
    for side, x in [("left", -0.30), ("right", 0.30)]:
        out[side + "_ee_pose"] = [x, -0.35, 0.92, 2**-0.5, 0, 0, 2**-0.5]
        out[side + "_arm_joint_state"] = [0.0] * 6
        out[side + "_ee_joint_state"] = [1.0]
        out[side + "_gripper_width_m"] = 0.088
    return out


class SkyTests(unittest.TestCase):
    def test_vision_only(self):
        obs = {
            "vision": {k: np.zeros((480, 640, 3), np.uint8) for k in CAMS},
            "state": state(),
        }
        safe_observation(obs)
        for d in [obs, obs["state"], obs["vision"]]:
            for key in (
                "reward",
                "success",
                "objects",
                "label",
                "depth",
                "contacts",
                "segmentation",
                "layout",
            ):
                d[key] = 0
                with self.assertRaises(ValueError):
                    safe_observation(obs)
                del d[key]

    def test_head_and_wrist(self):
        np.testing.assert_allclose(xy_to_pixel(0, 0, 0), (320, 204.34), atol=0.01)
        pose = state()["left_ee_pose"]
        np.testing.assert_allclose(tcp_xyz(pose), [-300, -205, 155])
        for u, v in [(210, 210), (320, 250), (422, 380)]:
            for h in (0, 22, 85):
                x, y = pixel_to_xy(u, v, h)
                np.testing.assert_allclose(xy_to_pixel(x, y, h), (u, v))
                x, y = wrist_pixel_to_xy(pose, u, v, h)
                np.testing.assert_allclose(xy_to_wrist_pixel(pose, x, y, h), (u, v))

    def test_rgb(self):
        image = np.full((480, 640, 3), [168, 94, 62], np.uint8)
        image[208:230, 311:338] //= 2
        image[200:220, 300:320] = [241, 236, 198]
        np.testing.assert_allclose(snap(image, 308, 209), (310, 210))
        for cmd in (
            "R SNAP 300 200",
            "L AIM 640 220 10",
            "L AIM 10 10 nan",
            "L SNAP 330 200 10",
            "R CUBE 400 220",
            "R POSE target",
            "LOAD",
        ):
            with self.assertRaises(ValueError):
                translate(cmd, {}, None)
        self.assertEqual(
            translate("L SNAP 312 206 24", {}, image),
            translate("L AIM 310 210 24", {}, None),
        )
        self.assertNotEqual(
            translate("L SNAP 312 206 24", {}, image),
            translate("L AIM 310 210 0", {}, None),
        )

    def test_ik(self):
        plan = SkyPlan(state())

        def move(cmd):
            return plan.plan({"action": cmd})

        for cmd in ("L VIEW", "L Z 120", "L D 10 10 0", "L TURN 5", "L F"):
            self.assertGreater(len(move(cmd)), 0)
        snapshot = plan.target().copy()
        for cmd in (
            "L HOME",
            "L VIEW",
            "L Z -5",
            "L XY 800 500",
            "L Z NaN",
            "L D 1 1 0 R F",
            "R D 0 0 10",
        ):
            with self.assertRaises(ValueError):
                move(cmd)
            np.testing.assert_allclose(snapshot, plan.target())
        move("L G")
        move("L HOME")
        np.testing.assert_allclose(plan.target()[0, :6], np.zeros(6), atol=1e-10)

    def test_repeat_stroke(self):
        plan = SkyPlan(state())

        def move(cmd):
            return plan.plan({"action": "R " + cmd})

        move("VIEW")
        move("Z 100")
        before = plan.target().copy()
        for cmd in (
            "TAP 35 85 0",
            "TAP 35 85 10",
            "TAP 40 40 2",
            "TAP 9 100 1",
            "TAP 35 85 2.5",
        ):
            with self.assertRaises(ValueError):
                move(cmd)
            np.testing.assert_allclose(plan.target(), before)
        targets = move("TAP 30 100 3")
        self.assertGreater(len(targets), 30)
        np.testing.assert_allclose(plan.target(), before, atol=0.001)

    def test_official_finish(self):
        rm = SimpleNamespace(
            get_reward=lambda final_check, env_idx_list: [0.0],
            get_score=lambda reward_lst: [15],
        )
        env = SimpleNamespace(
            unstable_envs=set(), end_flag=[False], success=[True], reward_manager=rm
        )
        r = finalize(env)
        self.assertFalse(r["success"])
        self.assertEqual(r["score"], 0.15)
        env.success = [True]
        self.assertTrue(finalize(env)["success"])
        env.unstable_envs = {0}
        self.assertFalse(finalize(env)["valid"])
