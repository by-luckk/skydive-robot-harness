"""Synthetic two-view tests. No images, scene data or robot state are read."""

import unittest

import numpy as np

from rua_scan import scan


def camera(dx=0, dy=0, dz=0, roll=0):
    c, s = np.cos(roll), np.sin(roll)
    return {
        "resolution": [640, 480],
        "K": [[400, 0, 320], [0, 400, 240], [0, 0, 1]],
        "T_world_from_opencv_mm": [
            [c, -s, 0, dx],
            [-s, -c, 0, -dy],
            [0, 0, -1, 1000 - dz],
            [0, 0, 0, 1],
        ],
        "table_z_world_mm": 500,
    }


def render(cam):
    # Analytic continuous textured plane. Intersect rays with
    # camera-0 depth d = 400 + 0.1 * X, in a down-facing frame.
    v, u = np.indices((480, 640))
    r = np.array(cam["T_world_from_opencv_mm"])
    x = (r[0, 0] * (u - 320) + r[0, 1] * (v - 240)) / 400
    y = (r[1, 0] * (u - 320) + r[1, 1] * (v - 240)) / 400
    t = (r[2, 3] - 600 + 0.1 * r[0, 3]) / (1 - 0.1 * x)
    x, y = x * t + r[0, 3], y * t + r[1, 3]
    texture = np.zeros((480, 640, 3))
    for fx, fy, phase in np.random.default_rng(13).normal(size=(10, 3)):
        texture += np.sin(x * fx * 0.55 + y * fy * 0.55 + phase)[..., None] * np.array(
            [fx, fy, phase]
        )
    return np.clip(127 + texture * 11, 0, 255).astype(np.uint8)


class ScanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rgb = np.random.default_rng(14).integers(0, 120, (480, 640, 3), np.uint8)

    def test_gain_and_fractional_click(self):
        shifted = np.roll(self.rgb, -40, axis=1) * 2 + 5
        m = scan(camera(), self.rgb, camera(40), shifted, 329.4, 258.2)
        np.testing.assert_allclose(m.xyz_mm, (9.4, -18.2, 100), atol=0.2)
        np.testing.assert_allclose(m.uv_b, (289.4, 258.2), atol=0.02)
        self.assertEqual(m.xyz_mm, m.points[0].xyz_mm)
        self.assertEqual(m.uv_a, (329.4, 258.2))
        self.assertEqual(m.count, len(m.points))
        self.assertEqual(m.count, 25)
        self.assertGreater(m.angle_deg, 3)
        self.assertGreater(m.zncc, 0.99)
        self.assertGreater(m.sigma_mm, 0)
        self.assertLess(m.z_range_mm[1] - m.z_range_mm[0], 0.5)

    def test_tilted_plane_diagonal_and_roll(self):
        a, b = camera(), camera(-19.5, 52.1, -2, 0.018)
        m = scan(a, render(a), b, render(b), 320, 240)
        np.testing.assert_allclose(m.xyz_mm, (0, 0, 100), atol=1)
        self.assertGreater(m.count, 9)
        self.assertLess(m.z_range_mm[0], 100)
        self.assertGreater(m.z_range_mm[1], 100)

    def test_foreground_with_sharp_background(self):
        # Narrow foreground at disparity 50, textured background at 32.
        # Some points in the outer ring see only the background.
        a = self.rgb.copy()
        b = np.roll(a, -32, axis=1)
        fg = self.rgb[::-1]
        a[:, 316:325] = fg[:, 316:325]
        b[:, 266:275] = fg[:, 316:325]
        m = scan(camera(), a, camera(40), b, 320, 240)
        self.assertGreaterEqual(m.count, 3)
        self.assertLess(m.count, 25)
        np.testing.assert_allclose(m.z_range_mm, (180, 180), atol=0.5)
        np.testing.assert_allclose(m.xyz_mm, (0, 0, 180), atol=0.5)

    def test_no_filling_in_weak_or_occluded_centre(self):
        for size in (0, 1, 4):
            with self.subTest(size=size), self.assertRaises(ValueError):
                a = self.rgb.copy()
                b = np.roll(a, -40, axis=1)
                a[240 - size : 241 + size, 320 - size : 321 + size] = 250
                scan(camera(), a, camera(40), b, 320, 240)

    def test_ambiguity_both_directions(self):
        for u in (320, 320.5):
            periodic = np.tile(self.rgb[:, :16], (1, 40, 1))
            with self.subTest(u=u), self.assertRaisesRegex(ValueError, "ambiguous"):
                scan(camera(), periodic, camera(40), np.roll(periodic, -40, 1), u, 240)
        a = self.rgb.copy()
        b = np.roll(a, -40, axis=1)
        a[:, 360:380] = self.rgb[:, 310:330]
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            scan(camera(), a, camera(40), b, 320, 240)

    def test_isolated_match_cannot_inherit_other_depth(self):
        # An isolated matching patch is surrounded by a different disparity.
        b = np.roll(self.rgb, -32, axis=1)
        b[237:244, 285:292] = 0
        b[237:244, 267:274] = self.rgb[237:244, 317:324]
        with self.assertRaisesRegex(ValueError, "local support"):
            scan(camera(), self.rgb, camera(50), b, 320, 240)

    def test_invalid_geometry_and_images(self):
        b = np.roll(self.rgb, -40, axis=1)
        for cal, rgb, u in (
            (camera(), b, 320),
            (camera(40), np.roll(self.rgb, -7, axis=1), 320),
            (camera(40), b, 2),
            (camera(40), b, float("nan")),
            (camera(40), b[::2], 320),
            (camera(40), b.astype(float), 320),
            (dict(camera(40), table_z_world_mm=499), b, 320),
        ):
            with self.subTest(u=u), self.assertRaises(ValueError):
                scan(camera(), self.rgb, cal, rgb, u, 240)


if __name__ == "__main__":
    unittest.main()
