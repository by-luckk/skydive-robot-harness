"""Synthetic static captures and deliberate burst faults. No device access."""

import unittest
from dataclasses import replace

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from rua_board import board
from rua_burst import combine
from rua_capture import Sample
from rua_rig import rigid


def burst(n=6, wrist=True):
    rng = np.random.default_rng(310)
    gray = np.full((360, 480), 220, np.uint8)
    gray[45:315, 135:345] = 30 + board().generateImage((210, 270)) // 2
    image = gray[:, :, None] + np.array([11, 3, 0], np.uint8)
    samples = []
    for i in range(n):
        stamp = 1_801_000_000_000_000_023 + i * 33_000_001
        noise = rng.normal(0, 6, image.shape)
        rgb = np.rint(image + noise).clip(0, 255).astype(np.uint8)
        sample = Sample(rgb, stamp, True, "common", "camera-clock")
        if wrist:
            pose = np.eye(4)
            # Measured positions include a constant offset that should survive.
            sign = (-1) ** i
            pose[:3, 3] = [105 + sign * 0.25, 100, 400]
            angle = sign * 179.94
            pose[:3, :3] = Rotation.from_euler("z", angle, degrees=True).as_matrix()
            sample = replace(
                sample,
                T_base_flange_mm=pose,
                fk_time_ns=stamp + 2_000_000,
                fk_source="measured",
            )
        samples.append(sample)
    return image, samples


class TestBurst(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.image, cls.wrist = burst()
        _, cls.head = burst(5, wrist=False)

    def test_rgb_and_measured_pose(self):
        data = self.wrist
        avg = combine(iter(data), max_sync_ms=2)
        self.assertIsInstance(avg, Sample)
        expected = np.mean([s.rgb for s in data], axis=0)
        np.testing.assert_array_equal(avg.rgb, np.rint(expected).astype(np.uint8))
        self.assertLess((avg.rgb.astype(float) - self.image).std(), 3)
        self.assertEqual(avg.image_time_ns, (data[2].image_time_ns + data[3].image_time_ns) // 2)
        self.assertEqual(avg.fk_time_ns - avg.image_time_ns, 2_000_000)
        self.assertEqual(avg.fk_source, "measured")
        self.assertEqual((avg.base_id, avg.clock_id), ("common", "camera-clock"))
        pose = rigid(avg.T_base_flange_mm)
        np.testing.assert_allclose(pose[:3, 3], [105, 100, 400])
        np.testing.assert_allclose(pose[:3, :3], np.diag([-1, -1, 1]), atol=1e-8)
        self.assertFalse(np.shares_memory(avg.rgb, data[0].rgb))

    def test_head_no_fk(self):
        avg = combine(self.head, 0)
        self.assertEqual(avg.image_time_ns, self.head[2].image_time_ns)
        self.assertIsNone(avg.T_base_flange_mm)
        self.assertIsNone(avg.fk_source)
        self.assertIsNone(avg.fk_time_ns)

    def test_clock_and_source(self):
        first = self.wrist[0]
        for changes in (
            {"clock_id": "other"},
            {"base_id": "other"},
            {"stationary": False},
            {"fk_source": "command"},
            {"fk_source": None},
            {"T_base_flange_mm": None},
            {"fk_time_ns": self.wrist[2].image_time_ns + 10_000_001},
            {"fk_time_ns": first.fk_time_ns},
            {"image_time_ns": self.wrist[1].image_time_ns},
            {"image_time_ns": 1.3},
            {"fk_time_ns": None},
            {"T_base_flange_mm": np.zeros((4, 4))},
        ):
            data = self.wrist.copy()
            data[2] = replace(data[2], **changes)
            with self.subTest(field=next(iter(changes))), self.assertRaises(ValueError):
                combine(data)
        for data in (
            [first, self.head[1]],
            [self.head[0], self.wrist[1]],
            [replace(first, fk_source="command")] * 2,
            [replace(self.head[0], clock_id=""), self.head[1]],
        ):
            with self.assertRaises(ValueError):
                combine(data)

    def test_bounds(self):
        for data in ([], self.wrist[:1], self.wrist * 6, self.wrist[::-1]):
            with self.assertRaises(ValueError):
                combine(data)
        for limit in (-1, np.nan, np.inf, True, 1.999):
            with self.assertRaises(ValueError):
                combine(self.wrist, max_sync_ms=limit)
        t = self.head[0].image_time_ns + 1_000_000_001
        with self.assertRaisesRegex(ValueError, "one second"):
            combine([self.head[0], replace(self.head[-1], image_time_ns=t)])

    def test_bad_image_exposure_and_motion(self):
        rgb = self.head[2].rgb
        for changed in (
            rgb[::2],
            rgb.astype(np.float32),
            rgb[:, :, 1],
            cv2.add(rgb, (14, 14, 14, 0)),
            np.roll(rgb, 2, axis=1),
        ):
            data = self.head.copy()
            data[2] = replace(data[2], rgb=changed)
            with self.assertRaises(ValueError):
                combine(data)
        with self.assertRaisesRegex(ValueError, "texture"):
            combine([replace(s, rgb=np.full_like(rgb, 110)) for s in self.head])

    def test_fk_offset_and_gradual_drift(self):
        for delta_mm, delta_deg in ((8, 0), (0, 2), (1.5, 0), (0, 0.20)):
            samples = []
            for s, u in zip(self.wrist, np.linspace(0, 1, len(self.wrist))):
                pose = np.eye(4)
                pose[:3, 3] = [15, 25, 300 + u * delta_mm]
                pose[:3, :3] = Rotation.from_euler(
                    "x", u * delta_deg, degrees=True
                ).as_matrix()
                samples.append(replace(s, T_base_flange_mm=pose))
            with self.assertRaisesRegex(ValueError, "FK"):
                combine(samples)


if __name__ == "__main__":
    unittest.main()
