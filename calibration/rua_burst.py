"""Optional averaging of a short stationary calibration burst before Capture.add.

Give combine() one uninterrupted sequence from ONE camera at ONE fixed pose,
board placement, focus and exposure. Sample has no camera serial or exposure
metadata. The adapter must enforce these conditions, verify a shared clock,
and retain the raw frames and their timestamps. Record the result as one pose.

Equal weights can reduce independent, zero-mean measurement noise. Frame times,
image agreement and FK consistency cannot prove independence or rule out a
systematic bias, clock offset, common base error or motion during exposure.
No alignment, exposure correction, sample selection or bias removal is applied.
Keep the usual corner, pose-diversity and held-out quality checks unchanged.
"""

from dataclasses import replace
from itertools import islice, pairwise
from numbers import Real

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from rua_capture import Sample, _timestamp
from rua_rig import rigid


def _times(stamps):
    values = [_timestamp(t) for t in stamps]
    if any(b <= a for a, b in pairwise(values)):
        raise ValueError("burst timestamps must be strictly increasing")
    if values[-1] - values[0] > 1_000_000_000:
        raise ValueError("burst exceeds one second")
    return values


def _middle(times):
    """Integer median without converting epoch nanoseconds to float."""
    i = len(times) // 2
    return (times[i] + times[-1 - i]) // 2


def _drift(offsets, times, limit):
    """Flag a sustained near-linear trend, even within the jitter envelope."""
    if len(times) < 4:
        return np.max(np.linalg.norm(offsets - offsets[0], axis=1)) > limit * 4
    x = np.asarray([t - times[0] for t in times], dtype=float)
    x = (x - x.mean()) / x[-1]
    y = offsets - offsets.mean(axis=0)
    slope = (x @ y) / (x @ x)
    error = y - x[:, None] * slope
    return np.linalg.norm(slope) > limit and (error**2).sum() < 0.1 * (y**2).sum()


def _mean_fk(samples, times):
    poses = np.stack([rigid(s.T_base_flange_mm) for s in samples])
    positions = poses[:, :3, 3]
    rotations = Rotation.from_matrix(poses[:, :3, :3])
    t = positions.mean(axis=0)
    r = rotations.mean()  # chordal mean on SO(3), safe across the +/-pi wrap
    mm = positions - t
    deg = np.degrees((r.inv() * rotations).as_rotvec())
    if (
        np.linalg.norm(mm, axis=1).max() > 4.0
        or np.linalg.norm(deg, axis=1).max() > 0.5
        or _drift(mm, times, 1.0)
        or _drift(deg, times, 0.125)
    ):
        raise ValueError("excessive FK spread or drift")
    result = np.eye(4)
    result[:3, :3] = r.as_matrix()
    result[:3, 3] = t
    return rigid(result)


def _mean_rgb(samples):
    """Compare all images to the first. Flow is a rejection test only."""
    for i, sample in enumerate(samples):
        rgb = np.asarray(sample.rgb)
        if (
            rgb.dtype != np.uint8
            or rgb.ndim != 3
            or rgb.shape[2] != 3
            or min(rgb.shape[:2]) < 20
        ):
            raise ValueError("expected native uint8 RGB frames")
        gray = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (5, 5), 1)
        channel_mean = cv2.mean(rgb)[:3]
        if i == 0:
            total = rgb.astype(np.uint16)
            ref = gray
            ref_mean = np.array(channel_mean)
            corners = cv2.goodFeaturesToTrack(ref, 160, 0.08, 6, blockSize=5)
            if corners is None or len(corners) < 8 or ref.std() < 8:
                raise ValueError("too little texture to check stationarity")
            continue
        if rgb.shape != total.shape:
            raise ValueError("inconsistent image size")
        if (
            np.max(np.abs(channel_mean - ref_mean)) > 8
            or cv2.mean(cv2.absdiff(gray, ref))[0] > 10
        ):
            raise ValueError("exposure or appearance changed during burst")
        tracked, status, _ = cv2.calcOpticalFlowPyrLK(
            ref, gray, corners, None, winSize=(19, 19), maxLevel=2
        )
        ok = status.ravel().astype(bool)
        if ok.sum() < max(8, 0.8 * len(corners)):
            raise ValueError("lost too many image features during burst")
        shifts = np.linalg.norm((tracked - corners).reshape(-1, 2)[ok], axis=1)
        median, p90 = np.percentile(shifts, [50, 90])
        if not np.isfinite(shifts).all() or median > 0.5 or p90 > 1.0:
            raise ValueError("image motion during burst")
        total += rgb
    # The largest possible sum is 32 * 255. Round once, preserving RGB order.
    return np.rint(total.astype(np.float32) / len(samples)).astype(np.uint8)


def combine(samples, max_sync_ms=10.0) -> Sample:
    """Reduce 2-32 ordered Samples within one second to a single Sample.

    Wrist FK must be measured and synchronized for each exposure. The output
    uses the separate median image and FK timestamps, retaining sensor skew.
    An invalid or inconsistent observation rejects the whole burst.
    """
    if (
        isinstance(max_sync_ms, bool)
        or not isinstance(max_sync_ms, Real)
        or not np.isfinite(max_sync_ms)
        or max_sync_ms < 0
    ):
        raise ValueError("max_sync_ms must be finite and nonnegative")
    samples = list(islice(samples, 33))
    if not 2 <= len(samples) <= 32 or not all(isinstance(s, Sample) for s in samples):
        raise ValueError("provide 2-32 consecutive Sample objects")
    first = samples[0]
    if not all(
        isinstance(i, str) and i.strip() for i in (first.base_id, first.clock_id)
    ):
        raise ValueError("base and clock IDs required")
    wrist = first.fk_source == "measured"
    for s in samples:
        if s.stationary is not True:
            raise ValueError("stationarity required for every exposure")
        if (s.base_id, s.clock_id) != (first.base_id, first.clock_id):
            raise ValueError("inconsistent base or clock")
        if wrist:
            if s.fk_source != "measured" or s.T_base_flange_mm is None:
                raise ValueError("wrist burst requires measured flange poses")
        elif any(
            v is not None for v in (s.fk_source, s.fk_time_ns, s.T_base_flange_mm)
        ):
            raise ValueError("mixed camera types or invalid FK source")
    times = _times(s.image_time_ns for s in samples)
    updates = {}
    if wrist:
        fk = _times(s.fk_time_ns for s in samples)
        if any(abs(t - f) / 1e6 > max_sync_ms for t, f in zip(times, fk)):
            raise ValueError("image and measured FK timestamps out of sync")
        updates = {"T_base_flange_mm": _mean_fk(samples, fk), "fk_time_ns": _middle(fk)}
    return replace(
        first, rgb=_mean_rgb(samples), image_time_ns=_middle(times), **updates
    )
