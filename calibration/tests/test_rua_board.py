"""Synthetic optical checks; no simulator, robot, prior runs, or camera input."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None

HAS_ARUCO = hasattr(getattr(cv2, "aruco", None), "CharucoDetector")
if HAS_ARUCO:
    import rua_board as target


def synthetic(rvec, tvec, K, dist):
    """Back-project each distorted image pixel onto the board's metric plane."""
    # OpenCV's rasterizer provides an independent reference to the PDF renderer.
    image = target.board().generateImage((1750, 2250))
    y, x = np.mgrid[:720, :960].astype(np.float32)
    px = np.stack((x, y), axis=2).reshape(-1, 1, 2)
    xy = cv2.undistortPoints(px, K, dist).reshape(-1, 2)
    R = cv2.Rodrigues(rvec)[0]
    H = np.column_stack((R[:, :2], tvec))
    mm = cv2.perspectiveTransform(xy[:, None, :], np.linalg.inv(H))
    uv = mm.reshape(720, 960, 2) * 10 - 0.5
    shot = cv2.remap(image, uv, None, cv2.INTER_LINEAR, borderValue=255)
    return cv2.cvtColor(cv2.GaussianBlur(shot, (5, 5), 0.8), cv2.COLOR_GRAY2BGR)


@unittest.skipUnless(HAS_ARUCO, "Requires OpenCV contrib 4.x ChArUco support")
class BoardTests(unittest.TestCase):
    def test_metric_corner_ids(self):
        expected = [[x, y, 0] for y in range(25, 225, 25) for x in range(25, 175, 25)]
        np.testing.assert_array_equal(target.points(), expected)
        self.assertEqual(target.points().dtype, np.float64)

    def test_empty_frame(self):
        ids, obj, uv = target.detect(np.full((480, 640, 3), 255, np.uint8))
        self.assertEqual([a.shape for a in (ids, obj, uv)], [(0,), (0, 3), (0, 2)])

    def test_invalid_calibration(self):
        gray = np.zeros((128, 128), dtype=np.uint8)
        for K, dist in [(np.zeros((3, 3)), None), (None, [0] * 4), (np.eye(3), [0])]:
            with self.assertRaises(ValueError):
                target.detect(gray, K, dist)

    def test_tilt_and_partial_visibility(self):
        K = np.array([[840.0, 0, 480.0], [0, 845.0, 360.0], [0, 0, 1]])
        dist = np.array([-0.19, 0.05, 0.001, -0.002, 0.0])
        for angles, offset, partial in [
            ((0.21, -0.27, 0.14), (-80, -112, 410), False),
            ((-0.25, 0.2, 1.5), (117, -95, 520), False),
            ((0.29, 0.13, -0.1), (-80, -108, 425), True),
        ]:
            with self.subTest(angles=angles):
                r, t = np.array(angles), np.array(offset, dtype=float)
                bgr = synthetic(r, t, K, dist)
                if partial:
                    bgr[:, :427] = 195
                ids, obj, uv = target.detect(bgr, K, dist)
                self.assertTrue(np.all(np.diff(ids) > 0))
                self.assertGreaterEqual(len(ids), 18 if partial else 42)
                if partial:
                    self.assertLess(len(ids), 48)
                np.testing.assert_array_equal(obj, target.points()[ids])
                truth = cv2.projectPoints(obj, r, t, K, dist)[0].reshape(-1, 2)
                error = np.linalg.norm(truth - uv, axis=1)
                self.assertLess(np.sqrt(np.mean(error**2)), 0.7)
                self.assertLess(error.max(), 1.5)

    def test_printed_geometry(self):
        try:
            import reportlab  # noqa: F401
            from pypdf import PdfReader
        except ImportError:
            self.skipTest("PDF QA needs reportlab and pypdf")
        if not shutil.which("pdftoppm"):
            self.skipTest("PDF QA needs Poppler pdftoppm")
        boards = Path(__file__).resolve().parents[1] / "boards"
        for name, file in [("standard", "board-a4.pdf"), ("wide", "board-wide-a4.pdf")]:
            with self.subTest(board=name), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                pdf = boards / file
                generated = target.write_pdf(root / "test.pdf", name)
                published = PdfReader(str(pdf)).pages[0]
                rebuilt = PdfReader(str(generated)).pages[0]
                self.assertEqual(published.get_contents().get_data(), rebuilt.get_contents().get_data())
                self.check_board(name, pdf, root, PdfReader)

    def check_board(self, name, pdf, root, PdfReader):
        reader = PdfReader(str(pdf))
        self.assertEqual(len(reader.pages), 1)
        page = reader.pages[0]
        w, h = page.mediabox.width, page.mediabox.height
        np.testing.assert_allclose(np.array([w, h]) * 25.4 / 72, [210, 297], atol=0.001)
        self.assertIn("100%", page.extract_text())
        prefix = root / "sheet"
        subprocess.run(
            ["pdftoppm", "-r", "254", "-png", "-singlefile", os.fspath(pdf), os.fspath(prefix)],
            check=True,
            timeout=90,
        )
        gray = cv2.imread(str(prefix.with_suffix(".png")), cv2.IMREAD_GRAYSCALE)
        # 254 dpi equals 10 px/mm. Verify first to last tick in both directions.
        for strip in [gray[2730, 900:1950], gray[935:1975, 2000]]:
            ink = np.flatnonzero(strip < 128)
            self.assertAlmostEqual(ink[-1] - ink[0], 1000, delta=3)
        ids, obj, uv = target.detect(gray, board_id=name)
        count, left, width = (48, 175, 1750) if name == "standard" else (12, 150, 1800)
        np.testing.assert_array_equal(ids, np.arange(count))
        np.testing.assert_allclose(uv, [left, 330] + 10 * obj[:, :2] - 0.5, atol=0.8)
        # Check the printed markers against the independent rasterizer.
        expected = target.board(name).generateImage((width, 2250))
        diff = gray[330:2580, left:left + width].astype(float) - expected
        self.assertLess(np.mean(np.abs(diff)) / 255, 0.006)


if __name__ == "__main__":
    unittest.main()
