"""Read-only ChArUco capture for rua_handeye. No robot commands or device SDK.

Python adapters call Capture.create(folder, **config) once, then
session.take(reader, camera, split). reader(camera) returns Sample or a dict.
Use session.inspect(camera, split, sample) for a read-only preview and
session.add(camera, split, sample) for manual acceptance of a snapshot.
The reader must verify stationarity during exposure, clock alignment and the
base frame. Use measured FK at exposure, never a commanded target or TCP.
The collector checks declarations and timing but cannot attest hardware.

CLI equivalents:
  python rua_capture.py init FOLDER config.json
  python rua_capture.py add FOLDER sample.json [sample2.json ...]
  python rua_capture.py add FOLDER -   # JSON lines from a read-only adapter
  python rua_capture.py status FOLDER
  python rua_capture.py finish FOLDER

Config fields are the keywords of Capture.create. cameras maps "head" and
arbitrary wrist IDs to {resolution:[w,h], K, dist}. Keep lenses fixed. For a
rectified stream supply rectified K and zero distortion. Each sidecar contains
camera, split and Sample fields except RGB is replaced by image, the path of
a native lossless image relative to the sidecar (or cwd for stdin).

fit and hold use the same stationary flat placement, with independent wrist
poses. Move the board once for tilt, and once per check, check_2, check_3, ...
placement. Record a fixed head frame at each board placement. Use at least
8 distinct poses per wrist for fit, 3 per wrist for every other split.
"""

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from rua_board import detect, points
from rua_handeye import View, distinct, estimate_board, read_capture
from rua_rig import lens, rigid


@dataclass(frozen=True)
class Sample:
    """Native RGB and timestamps in integer nanoseconds from one clock domain."""

    rgb: np.ndarray
    image_time_ns: int
    stationary: bool
    base_id: str
    clock_id: str
    T_base_flange_mm: np.ndarray | None = None
    fk_time_ns: int | None = None
    fk_source: str | None = None  # "measured" for a wrist, omitted for head


_PLACEMENT = {"fit": "flat-A", "hold": "flat-A", "tilt": "tilted-B", "check": "flat-C"}
_ADVICE = {
    "fit": "标定板平放并固定。腕机在不同方向观察，至少绕两个独立轴转动。",
    "hold": "板保持在 fit 原位。每个腕机另取 3 个未用于拟合的姿态。",
    "tilt": "将板固定在新的倾斜位置，倾角大于 12° 且小于 80°。本组参与拟合。",
    "check": "将板重新平放，比 fit 水平移动至少 50 mm。本组仅作跨相机验证。",
}


def _json(data):
    return json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False).encode(
        "utf8"
    )


def _publish(path, data, verify=None):
    """Commit only complete files, with no replacement even on a concurrent write."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            f.close()
            if verify is not None:
                verify(tmp)
            os.link(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def _timestamp(t):
    if isinstance(t, bool) or not isinstance(t, (int, np.integer)) or t < 0:
        raise ValueError("时间戳须为同一时钟域中的非负整数纳秒")
    return int(t)


def _coverage(poses):
    if not poses:
        return {"span_mm": [0.0] * 3, "excitation_deg": [0.0] * 3}
    t = np.array(poses)
    vectors = Rotation.from_matrix(t[0, :3, :3].T @ t[:, :3, :3]).as_rotvec()
    s = np.linalg.svd(vectors, compute_uv=False)
    return {
        "span_mm": np.ptp(t[:, :3, 3], axis=0).tolist(),
        "excitation_deg": np.pad(
            np.degrees(s / np.sqrt(len(t))), (0, 3 - len(s))
        ).tolist(),
    }


class Capture:
    def __init__(self, folder):
        self.root = Path(folder)
        self.spec = json.loads((self.root / "session.json").read_text(encoding="utf8"))
        if self.spec["schema"] != "rua-capture-1":
            raise ValueError("错误的采集配置版本")

    @classmethod
    def create(
        cls,
        folder,
        *,
        rig_id,
        base_id,
        clock_id,
        table_z_base_mm,
        board_surface_above_table_mm,
        cameras,
        synthetic,
        max_sync_ms=10.0,
        board_id="standard",
    ):
        """Start a new session in an unused folder. All translations are mm."""
        if not all(
            isinstance(s, str) and s.strip()
            for s in (rig_id, base_id, clock_id, *cameras)
        ):
            raise ValueError("需要设备、共同基座、共同时间域和相机名称")
        if type(synthetic) is not bool or "head" not in cameras or len(cameras) < 2:
            raise ValueError("需要 synthetic 布尔值、固定 head 及至少一个腕机")
        heights = float(table_z_base_mm), float(board_surface_above_table_mm)
        sync = float(max_sync_ms)
        if not np.isfinite([*heights, sync]).all() or sync < 0:
            raise ValueError("检查桌面高度、板面高度和同步容许误差")
        points(board_id)
        cams = {}
        for name, c in cameras.items():
            k, d = lens(c)
            cams[name] = {
                "K": k.tolist(),
                "dist": d.tolist(),
                "resolution": list(map(int, c["resolution"])),
            }
        spec = {
            "schema": "rua-capture-1",
            "board_id": board_id,
            "rig_id": rig_id,
            "base_id": base_id,
            "clock_id": clock_id,
            "table_z_base_mm": heights[0],
            "board_surface_above_table_mm": heights[1],
            "cameras": cams,
            "synthetic": synthetic,
            "max_sync_ms": sync,
        }
        root = Path(folder)
        root.mkdir(parents=True, exist_ok=False)
        (root / "frames").mkdir()
        _publish(root / "session.json", _json(spec))
        return cls(root)

    @classmethod
    def resume(cls, folder):
        return cls(folder)

    @contextmanager
    def _writer(self):
        # Process-owned locks are released on close or unexpected termination.
        with (self.root / "session.json").open("rb") as guard:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(guard.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if json.load(guard) != self.spec:
                raise ValueError("采集期间配置发生变化")
            if (self.root / "capture.json").exists():
                raise FileExistsError("已封存 capture.json，拒绝追加或覆盖")
            yield

    def _frames(self):
        frames = []
        for p in sorted((self.root / "frames").glob("*.json")):
            row = json.loads(p.read_text(encoding="utf8"))
            saved = row.pop("record_sha256", None)
            if saved != hashlib.sha256(_json([self.spec, row])).hexdigest():
                raise ValueError("采集元数据与原始记录不符 " + p.name)
            frames.append(row)
        return frames

    def _encode(self, camera, split, sample, frames):
        if isinstance(sample, dict):
            sample = Sample(**sample)
        if camera not in self.spec["cameras"] or not (
            split in _PLACEMENT or re.fullmatch(r"check_[1-9][0-9]*", split)
        ):
            raise ValueError("未知相机或分组，请选 fit / hold / tilt / check / check_N")
        if camera == "head" and split == "hold":
            raise ValueError("hold 只保留新的腕机姿态")
        if sample.stationary is not True:
            raise ValueError("静止状态未确认，请等机器人和板稳定后重新采集")
        if (sample.base_id, sample.clock_id) != (
            self.spec["base_id"],
            self.spec["clock_id"],
        ):
            raise ValueError("基座或时钟域与本次采集不一致")
        stamp = _timestamp(sample.image_time_ns)
        group = [f for f in frames if f["camera"] == camera]
        if any(f["image_time_ns"] == stamp for f in group):
            raise ValueError("同一相机重复曝光时间戳")
        record = {
            "camera": camera,
            "split": split,
            "placement": _PLACEMENT.get(split, "flat-" + split),
            "base_id": sample.base_id,
            "clock_id": sample.clock_id,
            "stationary": True,
            "image_time_ns": stamp,
            "sync_ms": None,
        }
        if camera == "head":
            if any(
                x is not None
                for x in (sample.fk_time_ns, sample.T_base_flange_mm, sample.fk_source)
            ):
                raise ValueError("固定 head 无需法兰 FK")
        else:
            if sample.fk_source != "measured":
                raise ValueError(
                    "需要由实测关节得到的法兰 FK，fk_source 必须为 measured"
                )
            fk_time = _timestamp(sample.fk_time_ns)
            sync = abs(stamp - fk_time) / 1e6
            if sync > self.spec["max_sync_ms"]:
                raise ValueError(
                    f"图像与 FK 同步误差 {sync:.3f} ms 超限，重新同步后采集"
                )
            t = rigid(sample.T_base_flange_mm)
            for old in group:
                if old["placement"] == record["placement"] and not distinct(
                    t, np.asarray(old["T_base_flange_mm"])
                ):
                    raise ValueError(
                        "法兰姿态过近，需平移至少 10 mm 或转动至少 4°，fit 与 hold 也要分开"
                    )
            record.update(
                T_base_flange_mm=t.tolist(),
                fk_time_ns=fk_time,
                fk_source="measured",
                sync_ms=sync,
            )
        c = self.spec["cameras"][camera]
        k, d = lens(c)
        rgb = np.asarray(sample.rgb)
        if rgb.dtype != np.uint8 or rgb.shape != (*c["resolution"][::-1], 3):
            raise ValueError("需要与相机内参同分辨率的原始 uint8 RGB 帧")
        image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        ids, obj, uv = detect(image, k, d, self.spec.get("board_id", "standard"))
        if (
            len(ids) < 8
            or np.linalg.matrix_rank(obj[:, :2] - obj[0, :2]) < 2
            or np.min(np.ptp(obj[:, :2], axis=0)) < 50
        ):
            raise ValueError(
                f"检测到 {len(ids)} 个角点，需至少 8 个且不共线，板面横纵跨度均需达到 50 mm，请检查清晰度和视野"
            )
        record["corners"] = len(ids)
        record["corner_span_mm"] = np.ptp(obj[:, :2], axis=0).tolist()
        if camera == "head":
            view = View(camera, split, np.eye(4), obj, uv, split)
            record["T_head_board_hint_mm"] = estimate_board(view, c).tolist()
        ok, png = cv2.imencode(".png", image)
        if not ok:
            raise ValueError("无法保存无损 RGB 图像")
        record["sha256"] = hashlib.sha256(png).hexdigest()
        if any(old["sha256"] == record["sha256"] for old in frames):
            raise ValueError("重复的相机图像，请确认采集源已刷新")
        return record, png.tobytes()

    def take(self, reader, camera, split):
        """Invoke a read-only snapshot callback once, using the same gate as add."""
        return self.add(camera, split, reader(camera))

    def inspect(self, camera, split, sample):
        """Check a candidate snapshot before saving, returning metadata only."""
        record, _ = self._encode(camera, split, sample, self._frames())
        return record

    def add(self, camera, split, sample):
        """Accept an externally acquired snapshot, without commanding any device."""
        with self._writer():
            frames = self._frames()
            record, data = self._encode(camera, split, sample, frames)
            # A crash can leave a PNG without its commit record. Skip that
            # number on resume, never overwrite or include the incomplete pair.
            folder = self.root / "frames"
            i = len(frames) + 1
            while (folder / f"{i:06d}.png").exists():
                i += 1
            record["image"] = f"frames/{i:06d}.png"
            _publish(self.root / record["image"], data)
            digest = hashlib.sha256(_json([self.spec, record])).hexdigest()
            _publish(
                folder / f"{i:06d}.json", _json({**record, "record_sha256": digest})
            )
        return record

    def status(self):
        frames = self._frames()
        counts, coverage, missing = {}, {}, []
        heads = {}
        splits = [*_PLACEMENT, *sorted({f["split"] for f in frames} - set(_PLACEMENT))]
        for name in self.spec["cameras"]:
            group = [f for f in frames if f["camera"] == name]
            counts[name] = {s: sum(f["split"] == s for f in group) for s in splits}
            if name == "head":
                heads = {f["split"]: np.array(f["T_head_board_hint_mm"]) for f in group}
            else:
                coverage[name] = _coverage(
                    [f["T_base_flange_mm"] for f in group if f["split"] == "fit"]
                )
        for split in splits:
            for name, c in counts.items():
                if name == "head":
                    n = int(split != "hold")
                else:
                    n = 8 if split == "fit" else 3
                if c[split] < n:
                    missing.append(
                        f"{split} · {name} 还需 {n - c[split]} 张。{_ADVICE.get(split, _ADVICE['check'])}"
                    )
                elif (
                    split == "fit"
                    and name != "head"
                    and coverage[name]["excitation_deg"][1] < 6
                ):
                    missing.append(
                        f"fit · {name} 第二旋转轴激励不足 6°，请增加绕另一轴转动的静止姿态。"
                    )
        hints, warnings = {}, []
        if "fit" in heads:
            inv = np.linalg.inv(heads["fit"])
            if "tilt" in heads:
                hints["tilt_deg"] = float(
                    np.rad2deg(np.arccos(np.clip((inv @ heads["tilt"])[2, 2], -1, 1)))
                )
                if not 12 < hints["tilt_deg"] < 80:
                    warnings.append("头图估计倾角不足或过大，请复核倾斜放置。")
            center = np.r_[
                points(self.spec.get("board_id", "standard")).mean(axis=0), 1
            ]
            for split in heads:
                if split.startswith("check"):
                    movement = float(
                        np.linalg.norm(((inv @ heads[split] - np.eye(4)) @ center)[:2])
                    )
                    hints[split + "_move_mm"] = movement
                    if movement < 50:
                        warnings.append(
                            f"{split} 头图估计板中心平移不足 50 mm，请复核验证位置。"
                        )
        last = frames[-1] if frames else {}
        return {
            "counts": counts,
            "coverage": coverage,
            "head_pnp_hints": hints,
            "warnings": warnings,
            "last_camera": last.get("camera"),
            "last_split": last.get("split"),
            "stationary": last.get("stationary"),
            "sync_ms": last.get("sync_ms"),
            "corners": last.get("corners"),
            "corner_span_mm": last.get("corner_span_mm"),
            "max_sync_ms": self.spec["max_sync_ms"],
            "ready": not missing,
            "missing": missing,
            "next": missing[0]
            if missing
            else "样本数量与姿态覆盖满足要求，可封存并运行独立标定检查。",
        }

    def finish(self):
        """Verify raw images and parser compatibility, then publish exactly once."""
        with self._writer():
            status = self.status()
            if not status["ready"]:
                raise ValueError(status["next"])
            frames = self._frames()
            for f in frames:
                path = (self.root / f["image"]).resolve()
                if (
                    path.parent != (self.root / "frames").resolve()
                    or hashlib.sha256(path.read_bytes()).hexdigest() != f["sha256"]
                ):
                    raise ValueError("原始图像路径或校验值异常")
            dest = self.root / "capture.json"
            _publish(dest, _json(dict(self.spec, frames=frames)), read_capture)
            return dest


def _sidecar(session, row, folder):
    data = dict(row)
    src = folder / data.pop("image")
    bgr = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
    if bgr is None or bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError("需要有效的原始三通道图像")
    sample = Sample(
        rgb=bgr[:, :, ::-1],
        **{k: v for k, v in data.items() if k not in ("camera", "split")},
    )
    session.add(data["camera"], data["split"], sample)
    print(json.dumps(session.status(), ensure_ascii=False), flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="op", required=True)
    for op in ("init", "add", "status", "finish"):
        cmd = sub.add_parser(op)
        cmd.add_argument("folder", type=Path)
        if op == "init":
            cmd.add_argument("config", type=Path)
        elif op == "add":
            cmd.add_argument("sources", nargs="+")
    a = p.parse_args(argv)
    try:
        if a.op == "init":
            session = Capture.create(
                a.folder, **json.loads(a.config.read_text(encoding="utf8"))
            )
        else:
            session = Capture.resume(a.folder)
        if a.op == "finish":
            print(session.finish())
        elif a.op == "add":
            for item in a.sources:
                if item == "-":
                    for line in sys.stdin:
                        if line.strip():
                            _sidecar(session, json.loads(line), Path.cwd())
                else:
                    src = Path(item)
                    _sidecar(
                        session, json.loads(src.read_text(encoding="utf8")), src.parent
                    )
        else:
            print(json.dumps(session.status(), ensure_ascii=False, indent=2))
    except (KeyError, TypeError, ValueError, OSError, cv2.error) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
