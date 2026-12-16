"""Synthetic camera adapters and rendered boards only. No device access."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from rua_capture import Capture, Sample, main
from rua_handeye import evaluate, read_capture
from tests.test_rua_handeye import scene


class TestCapture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.source.cleanup)
        cls.raw = Path(cls.source.name)
        spec, _, _ = scene(render=cls.raw)
        cls.frames = spec.pop("frames")
        cls.ids = {"head": "head", "left": "wrist_6", "right": "arm-B"}
        spec["cameras"] = {cls.ids[k]: v for k, v in spec["cameras"].items()}
        cls.config = {
            **spec,
            "base_id": "root",
            "clock_id": "sim-clock",
            "max_sync_ms": 4,
        }

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dest = self.root / "recording"
        self.session = Capture.create(self.dest, **self.config)

    def sample(self, i):
        f = self.frames[i]
        timestamp = i * 10_000_000
        args = {}
        if f["camera"] != "head":
            args.update(
                T_base_flange_mm=np.asarray(f["T_base_flange_mm"]),
                fk_source="measured",
                fk_time_ns=timestamp + 1_500_000,
            )
        rgb = cv2.imread(str(self.raw / f["image"]))[:, :, ::-1]
        return Sample(rgb, timestamp, True, "root", "sim-clock", **args)

    def test_full_acquisition_and_calibration(self):
        session = self.session
        for i, f in enumerate(self.frames):
            name = self.ids[f["camera"]]
            if i == len(self.frames) // 2:
                session = Capture.resume(self.dest)
            # Manual and read-only callbacks use the same acquisition gate.
            if i % 2:
                session.add(name, f["split"], self.sample(i))
            else:
                session.take(lambda camera, j=i: self.sample(j), name, f["split"])
        summary = session.status()
        self.assertTrue(summary["ready"], summary)
        self.assertEqual(summary["sync_ms"], 1.5)
        self.assertGreaterEqual(summary["corners"], 8)
        self.assertGreaterEqual(min(summary["corner_span_mm"]), 50)
        self.assertGreater(summary["coverage"]["arm-B"]["excitation_deg"][1], 6)
        self.assertGreater(summary["head_pnp_hints"]["check_move_mm"], 50)
        self.assertFalse(summary["warnings"])
        p = session.finish()
        self.assertEqual(p, self.dest / "capture.json")
        spec, views = read_capture(p)
        self.assertEqual(len(views), len(self.frames))
        self.assertTrue(spec["synthetic"])
        profile = evaluate(spec, views)
        self.assertTrue(profile["passed"], profile["failures"])
        self.assertEqual(profile["base_id"], "root")
        original = p.read_bytes()
        with self.assertRaises(FileExistsError):
            session.finish()
        with self.assertRaises(FileExistsError):
            session.add("head", "fit", self.sample(0))
        self.assertEqual(p.read_bytes(), original)

    def test_invalid_packets_are_not_persisted(self):
        i = next(j for j, f in enumerate(self.frames) if f["camera"] == "left")
        s = self.sample(i)
        for delta in [
            {"stationary": False},
            {"clock_id": "unaligned"},
            {"base_id": "other"},
            {"fk_source": "command"},
            {"T_base_flange_mm": np.zeros((4, 4))},
            {"fk_time_ns": s.image_time_ns + 4_000_001},
            {"rgb": s.rgb[::2]},
            {"rgb": np.zeros_like(s.rgb)},
        ]:
            with self.assertRaises(ValueError):
                self.session.add("wrist_6", "fit", replace(s, **delta))
        self.assertFalse(list((self.dest / "frames").iterdir()))
        with self.assertRaises(ValueError):
            self.session.finish()
        self.assertFalse((self.dest / "capture.json").exists())

    def test_separation_coverage_and_new_placement(self):
        i = next(j for j, f in enumerate(self.frames) if f["camera"] == "left")
        s = self.sample(i)
        self.session.add("wrist_6", "fit", s)
        t = s.T_base_flange_mm.copy()
        t[0, 3] += 9.9
        with self.assertRaisesRegex(ValueError, "姿态"):
            self.session.add(
                "wrist_6", "hold", replace(self.sample(i + 1), T_base_flange_mm=t)
            )
        for j in range(1, 8):
            t = s.T_base_flange_mm.copy()
            t[0, 3] += 11 * j
            self.session.add(
                "wrist_6", "fit", replace(self.sample(i + j), T_base_flange_mm=t)
            )
        self.assertIn("第二旋转轴", str(self.session.status()["missing"]))
        self.session.add("head", "check_2", self.sample(0))
        summary = self.session.status()
        self.assertIn("check_2 · wrist_6 还需 3", str(summary["missing"]))
        self.assertIn("tilt · arm-B 还需 3", str(summary["missing"]))

    def test_exclusive_paths_and_rgb_order(self):
        with self.assertRaises(FileExistsError):
            Capture.create(self.dest, **self.config)
        orphan = self.dest / "frames" / "000001.png"
        orphan.write_bytes(b"original")
        s = self.sample(0)
        s.rgb[0, 0] = [12, 45, 178]
        demo = self.session.inspect("head", "fit", s)
        self.assertGreaterEqual(demo["corners"], 8)
        self.assertEqual(self.session.status()["counts"]["head"]["fit"], 0)
        rec = self.session.add("head", "fit", s)
        self.assertEqual(orphan.read_bytes(), b"original")
        stored = cv2.imread(str(self.dest / rec["image"]))
        np.testing.assert_array_equal(stored[:, :, ::-1], s.rgb)
        with self.assertRaisesRegex(ValueError, "重复"):
            self.session.add("head", "check", replace(s, image_time_ns=123))
        metadata = (self.dest / rec["image"]).with_suffix(".json")
        row = json.loads(metadata.read_text())
        row["base_id"] = "unrelated"
        metadata.write_text(json.dumps(row))
        with self.assertRaisesRegex(ValueError, "元数据"):
            Capture.resume(self.dest).status()

    def test_cli_file_and_stream(self):
        config = self.root / "config.json"
        config.write_text(json.dumps(self.config))
        d = str(self.root / "cli")
        source = self.root / "frame.json"
        # The board generator emits single-channel PNGs. The actual sidecar
        # interface requires a native three-channel sensor frame.
        for i in range(2):
            self.assertTrue(
                cv2.imwrite(
                    str(self.root / f"rgb{i}.png"), self.sample(i).rgb[:, :, ::-1]
                )
            )
        first, second = [
            {
                "camera": "head",
                "split": f["split"],
                "image": str(self.root / f"rgb{i}.png"),
                "image_time_ns": i,
                "base_id": "root",
                "clock_id": "sim-clock",
                "stationary": True,
            }
            for i, f in enumerate(self.frames[:2])
        ]
        source.write_text(json.dumps(first))
        with (
            redirect_stdout(io.StringIO()),
            patch("sys.stdin", io.StringIO(json.dumps(second))),
        ):
            main(["init", d, str(config)])
            main(["add", d, str(source), "-"])
        status = Capture.resume(d).status()
        self.assertEqual(status["counts"]["head"]["fit"], 1)
        self.assertEqual(status["counts"]["head"]["check"], 1)


if __name__ == "__main__":
    unittest.main()
