"""A read-only bridge from a calibrated real rig to the RGB geometry skills."""

from dataclasses import dataclass

import numpy as np

from rua_jaws import on_plane
from rua_rig import Rig
from rua_stereo import triangulate


@dataclass(frozen=True)
class Snapshot:
    rig: Rig
    name: str
    rgb: np.ndarray
    camera: dict
    timestamp: int
    clock: str
    max_skew_ns: int

    def plane(self, uv, height_mm):
        """A hypothesis on a specified plane, not observed depth."""
        self.rig.require_coverage(self.name, uv)
        return on_plane(self.camera, uv, height_mm)

    def locate(self, uv, other, other_uv):
        """One physical point marked in two undistorted, synchronized frames."""
        if (
            self.rig is not other.rig
            or self.clock != other.clock
            or self.name == other.name
            or abs(self.timestamp - other.timestamp)
            > min(self.max_skew_ns, other.max_skew_ns)
        ):
            raise ValueError("require a synchronized camera pair from one rig")
        self.rig.require_coverage(self.name, uv)
        self.rig.require_coverage(other.name, other_uv)
        return triangulate(self.camera, uv, other.camera, other_uv)


def snapshot(rig, name, sample, *, max_sync_ms=10.0):
    """Accept a stationary rua_capture.Sample from a robot-specific adapter."""
    if (
        not isinstance(rig, Rig)
        or not sample.base_id
        or rig.profile.get("base_id") != sample.base_id
    ):
        raise ValueError("calibration and live base frame mismatch")
    if not np.isfinite(max_sync_ms) or max_sync_ms < 0:
        raise ValueError("invalid time tolerance")
    delta = round(max_sync_ms * 1e6)
    if (
        sample.stationary is not True
        or not sample.clock_id
        or not isinstance(sample.image_time_ns, (int, np.integer))
        or sample.image_time_ns < 0
    ):
        raise ValueError("require a timestamped stationary exposure")
    if name != "head" and (
        sample.fk_source != "measured"
        or not isinstance(sample.fk_time_ns, (int, np.integer))
        or sample.fk_time_ns < 0
        or abs(int(sample.image_time_ns) - int(sample.fk_time_ns)) > delta
    ):
        raise ValueError("missing or stale measured FK")
    if (
        sample.rgb.dtype != np.uint8
        or sample.rgb.ndim != 3
        or sample.rgb.shape[-1] != 3
    ):
        raise ValueError("native RGB required")
    image, camera = rig.frame(name, sample.rgb.copy(), sample.T_base_flange_mm)
    image.flags.writeable = False
    return Snapshot(
        rig, name, image, camera, int(sample.image_time_ns), sample.clock_id, delta
    )
