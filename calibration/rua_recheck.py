"""Read-only startup check using the same flat ChArUco target as calibration.

    rig = Rig.load(path, rig_id, base_id=common_base)
    result = recheck(rig, {"head": head, "left": left, "right": right},
                     board_surface_above_table_mm=measured_thickness)

Pass one mapping of camera names to rua_capture.Sample or an ordered iterable
of such mappings for several stationary wrist poses. Each mapping must include
a fresh synchronized exposure from every calibrated camera. Keep the board
flat and fixed throughout. Only the height of its printed surface above the
table is needed. No XY, orientation, scene model or new extrinsics are fit.

This measures agreement at the observed, previously validated pixels. It
cannot establish absolute base accuracy, exclude a common in-plane drift,
verify timing declarations or validate points away from the board plane.
"""

from collections.abc import Mapping
from itertools import combinations
from numbers import Real

import cv2
import numpy as np

from rua_board import detect, points
from rua_capture import Sample, _timestamp
from rua_handeye import View, plane_points, stats
from rua_rig import Rig


LIMIT_MM = 4.0
_ADVICE = {
    "consistent": "本次板面观测一致。仍需独立核对物理基座和设备安装。",
    "conflict": "暂停依赖标定的定位。核对板厚、板面是否平放、同步和安装，重拍仍有冲突时复标。",
    "insufficient_coverage": "请把板放到各相机共同验证过的范围内，清晰拍摄。若缺少覆盖记录，请补做独立验证并复标。",
    "invalid_capture": "请检查相机、基座、时钟、同步及实测法兰位姿，静止后重新采集。",
}


def _enough(ids, board_id):
    """Reject a narrow strip, a single line or very few shared corners."""
    if len(ids) < 8:
        return False
    xy = points(board_id=board_id)[ids, :2].astype(np.float32)
    return (
        np.min(np.ptp(xy, axis=0)) >= 50
        and cv2.contourArea(cv2.convexHull(xy)) >= 2500
    )


def _validate(batch, profile, clock, last, sync_ms):
    if not isinstance(batch, Mapping) or set(batch) != set(profile["cameras"]):
        raise ValueError("need one Sample per calibrated camera")
    stamps = []
    for name, s in batch.items():
        if not isinstance(s, Sample) or s.stationary is not True:
            raise ValueError(f"{name}: stationary Sample required")
        if not s.base_id or s.base_id != profile.get("base_id"):
            raise ValueError(f"{name}: missing or mismatched base_id")
        if not isinstance(s.clock_id, str) or not s.clock_id.strip():
            raise ValueError(f"{name}: missing clock_id")
        if clock is None:
            clock = s.clock_id
        if clock != s.clock_id:
            raise ValueError(f"{name}: different clock_id")
        stamp = _timestamp(s.image_time_ns)
        stamps.append(stamp)
        if stamp <= last.get((name, "rgb"), -1):
            raise ValueError(f"{name}: stale exposure")
        last[name, "rgb"] = stamp
        if name == "head":
            if any(v is not None for v in (s.fk_source, s.fk_time_ns, s.T_base_flange_mm)):
                raise ValueError("fixed head cannot have flange readings")
        elif s.fk_source != "measured" or s.T_base_flange_mm is None:
            raise ValueError(f"{name}: measured flange FK required")
        else:
            fk_time = _timestamp(s.fk_time_ns)
            if fk_time <= last.get((name, "fk"), -1):
                raise ValueError(f"{name}: stale FK")
            if abs(fk_time - stamp) / 1e6 > sync_ms:
                raise ValueError(f"{name}: FK time mismatch")
            last[name, "fk"] = fk_time
    if (max(stamps) - min(stamps)) / 1e6 > sync_ms:
        raise ValueError("camera exposures not synchronized")
    for a, b in combinations(batch, 2):
        if np.array_equal(batch[a].rgb, batch[b].rgb):
            raise ValueError(f"{a} and {b}: duplicate capture across cameras")
    return clock


def _observe(rig, name, sample, plane, row, board_id):
    rgb = np.asarray(sample.rgb)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"{name}: need a native uint8 RGB frame")
    image, cam = rig.frame(name, rgb, sample.T_base_flange_mm)
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    # frame() has already removed distortion. Both the hull and rays use this K.
    ids, obj, uv = detect(bgr, cam["K"], None, board_id=board_id)
    keep = rig.covers(name, uv)
    row.update(detected=len(ids), covered=int(keep.sum()))
    ids, obj, uv = ids[keep], obj[keep], uv[keep]
    if not _enough(ids, board_id):
        return None
    t = np.asarray(cam["T_world_from_opencv_mm"])
    view = View(name, "recheck", sample.T_base_flange_mm, obj, uv, row["view"])
    xyz = plane_points(view, cam, t, plane)
    if not np.isfinite(xyz).all():
        raise ValueError(f"{name}: nonfinite ray-plane intersection")
    # Printed distances give a scale check even when both cameras agree.
    i, j = np.triu_indices(len(ids), 1)
    measured = np.linalg.norm(xyz[i] - xyz[j], axis=1)
    expected = np.linalg.norm(obj[i] - obj[j], axis=1)
    row["spacing_error_mm"] = stats(np.abs(measured - expected))
    return ids, xyz


def recheck(rig, samples, *, board_surface_above_table_mm, max_sync_ms=10.0):
    """Return JSON-ready per-view scale and pairwise same-corner errors in mm.

    Only status 'consistent' passes. A failed capture, weak coverage or a
    conflict in any group rejects the whole check. No profile is modified.
    """
    if not isinstance(rig, Rig):
        raise TypeError("expected a verified Rig")
    for value in (board_surface_above_table_mm, max_sync_ms):
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not np.isfinite(value)
            or value < 0
        ):
            raise ValueError("expected nonnegative finite thickness and time tolerance")
    profile = rig.profile
    board_id = profile.get("board_id", "standard")
    height = float(profile["table_z_base_mm"]) + float(board_surface_above_table_mm)
    batches = [samples] if isinstance(samples, Mapping) else samples
    frames, pairs, weak, conflicts = [], [], [], []

    def report(status, failures):
        return {
            "passed": status == "consistent",
            "board_id": board_id,
            "status": status,
            "failures": failures,
            "advice": _ADVICE[status],
            "scope": "仅检验已覆盖板面区域的一致性，无法排除共同基座漂移。",
            "p95_limit_mm": LIMIT_MM,
            "views": frames,
            "pairs": pairs,
        }

    def compare(a, b):
        a_label, (a_ids, a_xyz) = a
        b_label, (b_ids, b_xyz) = b
        ids, i, j = np.intersect1d(a_ids, b_ids, return_indices=True)
        row = {"a": a_label, "b": b_label, "common": len(ids)}
        pairs.append(row)
        if not _enough(ids, board_id):
            weak.append(f"{a_label} / {b_label}: insufficient shared corner coverage")
            return
        err = stats(np.linalg.norm(a_xyz[i] - b_xyz[j], axis=1))
        row["separation_mm"] = err
        if err["p95"] > LIMIT_MM:
            conflicts.append(f"{a_label} / {b_label}: p95 {err['p95']:.2f} mm")

    ref, clock, last = None, None, {}
    try:
        if "head" not in profile["cameras"] or len(profile["cameras"]) < 2:
            raise ValueError("need a fixed head and at least one wrist")
        for index, batch in enumerate(batches, start=1):
            clock = _validate(batch, profile, clock, last, max_sync_ms)
            observations = []
            for name, sample in batch.items():
                label = f"{index}/{name}"
                row = {"view": label}
                frames.append(row)
                obs = _observe(rig, name, sample, height, row, board_id)
                if obs is None:
                    weak.append(f"{label}: insufficient visible corners in validated area")
                    continue
                if row["spacing_error_mm"]["p95"] > LIMIT_MM:
                    conflicts.append(f"{label}: inconsistent printed distances")
                observations.append((label, obs))
                if name == "head":
                    if ref is None:
                        ref = (label, obs)
                    else:
                        compare(ref, (label, obs))
            for a, b in combinations(observations, 2):
                compare(a, b)
        if not frames:
            raise ValueError("empty capture")
    except (ValueError, cv2.error) as exc:
        return report("invalid_capture", [str(exc), *conflicts, *weak])
    if conflicts:
        return report("conflict", conflicts + weak)
    if weak:
        return report("insufficient_coverage", weak)
    return report("consistent", [])
