"""A fixed head and one or more wrist cameras. No Isaac or X5 assumptions.

T_A_B maps B coordinates to A. Units mm. Base +Z up, pixels OpenCV.
Use same-frame measured flange FK, never the commanded pose.

Rig.load(path, rig_id, base_id=...) checks the physical installation. Supply
base_id whenever it is recorded, and express both wrists in that common base.
frame() undistorts without cropping. Call require_coverage(name, uv) on the
chosen pixels in *that frame*, before using them for metric measurements.
Coverage is a support envelope, not an accuracy bound or visibility mask.
"""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np


def _numeric(value):
    a = np.asarray(value)
    if a.dtype.kind not in "iuf":
        raise ValueError("expected numeric values")
    return np.asarray(a, dtype=float)


def rigid(t):
    t = _numeric(t)
    if (
        t.shape != (4, 4)
        or not np.isfinite(t).all()
        or not np.allclose(t[3], [0, 0, 0, 1], rtol=0, atol=1e-9)
        or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), rtol=0, atol=1e-6)
        or np.linalg.det(t[:3, :3]) < 0
    ):
        raise ValueError("expected proper rigid transform, mm")
    return t


def lens(camera):
    """OpenCV pinhole K and distortion only. Four fisheye coefficients differ."""
    if not isinstance(camera, dict) or not {"K", "resolution"} <= camera.keys():
        raise ValueError("camera requires K and resolution")
    if camera.get("fisheye") or camera.get("is_fisheye"):
        raise ValueError("fisheye lenses are not supported")
    for key in (
        "model",
        "camera_model",
        "lens_model",
        "distortion_model",
        "dist_model",
        "projection_model",
    ):
        if key not in camera:
            continue
        model = str(camera[key]).strip().lower().replace("-", "_")
        if model not in {
            "pinhole",
            "opencv",
            "opencv_pinhole",
            "plumb_bob",
            "radtan",
            "brown",
            "brown_conrady",
            "rational_polynomial",
            "rectified",
            "none",
        }:
            raise ValueError(f"unsupported lens model {model}, expected OpenCV pinhole")
    k = _numeric(camera["K"])
    d = _numeric(camera.get("dist", [0] * 5))
    size = _numeric(camera["resolution"])
    if (
        size.shape != (2,)
        or not np.isfinite(size).all()
        or np.min(size) <= 0
        or not np.array_equal(size, np.round(size))
        or k.shape != (3, 3)
        or not np.isfinite(k).all()
        or min(k[0, 0], k[1, 1]) <= 0
        or not np.array_equal(k[2], [0, 0, 1])
        or k[1, 0] != 0
        or k[0, 1] != 0
        or d.squeeze().ndim != 1
        or d.ndim > 2
        or d.size not in (4, 5, 8, 12, 14)
        or not np.isfinite(d).all()
    ):
        raise ValueError("invalid OpenCV pinhole lens")
    return k, d.reshape(-1)


def _identifier(value):
    return isinstance(value, str) and bool(value.strip()) and value.strip() == value


def _inside(hull, uv):
    """Half-space test for CCW vertices, including the boundary."""
    result = np.ones(uv.shape[:-1], dtype=bool)
    for a, b in zip(hull, np.roll(hull, -1, axis=0)):
        dx, dy = b - a
        area = dx * (uv[..., 1] - a[1]) - dy * (uv[..., 0] - a[0])
        result &= area >= -1e-6 * np.hypot(dx, dy)
    return result


def _polygon(vertices):
    hull = _numeric(vertices)
    if hull.ndim != 2 or hull.shape[1] != 2 or not np.isfinite(hull).all():
        raise ValueError("coverage requires finite Nx2 undistorted pixel coordinates")
    if len(hull) and np.array_equal(hull[0], hull[-1]):
        hull = hull[:-1]
    if len(hull) < 3 or len(np.unique(hull, axis=0)) != len(hull):
        raise ValueError("coverage requires at least three distinct vertices")
    x, y = (hull - hull[0]).T
    area = x @ np.roll(y, -1) - y @ np.roll(x, -1)
    if not np.isfinite(area) or abs(area) < 1e-6:
        raise ValueError("degenerate coverage polygon")
    if area < 0:
        hull = hull[::-1]
    if not _inside(hull, hull).all():
        raise ValueError("coverage must be an ordered convex polygon")
    return hull.copy()


class Rig:
    def __init__(self, profile, rig_id, *, base_id=None):
        if (
            not isinstance(profile, dict)
            or profile.get("schema") != "rua-rig-1"
            or not _identifier(rig_id)
            or profile.get("rig_id") != rig_id
        ):
            raise ValueError("wrong rig or profile version")
        if (base_id is not None or profile.get("base_id") is not None) and (
            not _identifier(base_id) or profile.get("base_id") != base_id
        ):
            raise ValueError("missing or mismatched robot base_id")
        if (
            profile.get("passed") is not True
            or profile.get("synthetic") is not False
            or profile.get("failures")
        ):
            raise ValueError("unverified, failed or synthetic profile")
        table = _numeric(profile.get("table_z_base_mm"))
        if table.ndim or not np.isfinite(table):
            raise ValueError("expected finite table height in base mm")
        cameras = profile.get("cameras")
        if not isinstance(cameras, dict) or not cameras:
            raise ValueError("missing camera profiles")
        for name, camera in cameras.items():
            if not _identifier(name):
                raise ValueError("invalid camera name")
            lens(camera)
            mount = "T_base_camera_mm" if name == "head" else "T_flange_camera_mm"
            if mount not in camera:
                raise ValueError(f"missing {mount} for {name}")
            rigid(camera[mount])
        coverage = profile.get("coverage", {})
        if not isinstance(coverage, dict) or not coverage.keys() <= cameras.keys():
            raise ValueError("invalid coverage camera names")
        self._hulls = {name: _polygon(p) for name, p in coverage.items()}
        self._profile = deepcopy(profile)

    @property
    def profile(self):
        """A copy, so changes to exported metadata cannot alter the loaded rig."""
        return deepcopy(self._profile)

    @classmethod
    def load(cls, path, rig_id, *, base_id=None):
        return cls(json.loads(Path(path).read_text()), rig_id, base_id=base_id)

    def _camera(self, name):
        if name not in self._profile["cameras"]:
            raise ValueError(f"unknown camera {name!r}")
        return self._profile["cameras"][name]

    def coverage(self, name):
        """Return the undistorted Nx2 pixel hull, or None if not recorded."""
        self._camera(name)
        hull = self._hulls.get(name)
        return None if hull is None else hull.copy()

    def covers(self, name, uv):
        """Test one (u,v) or an array (...,2) in the undistorted frame.

        Returns a bool or boolean array. Missing coverage fails closed. A
        vertex outside the sensor after rectification does not enlarge it.
        """
        size = self._camera(name)["resolution"]
        uv = _numeric(uv)
        if uv.shape[-1:] != (2,):
            raise ValueError("expected pixel coordinates (..., 2)")
        ok = np.all(np.isfinite(uv) & (uv >= 0) & (uv < size), axis=-1)
        hull = self._hulls.get(name)
        if hull is None:
            ok = np.zeros_like(ok)
        else:
            ok = ok & _inside(hull, np.where(np.isfinite(uv), uv, 0))
        return bool(ok) if ok.ndim == 0 else ok

    def require_coverage(self, name, uv):
        """Reject unvalidated points before metric use, without cropping frames."""
        ok = self.covers(name, uv)
        if not np.size(ok) or not np.all(ok):
            raise ValueError(f"{name}: pixel outside validated calibration coverage")

    def camera(self, name, T_base_flange=None):
        """Projection dictionary for undistorted frames and rua_stereo."""
        c = self._camera(name)
        if name == "head":
            if T_base_flange is not None:
                raise ValueError("fixed head expected")
            t = rigid(c["T_base_camera_mm"])
        else:
            if T_base_flange is None:
                raise ValueError(f"missing measured T_base_flange for {name}")
            t = rigid(T_base_flange) @ rigid(c["T_flange_camera_mm"])
        return {
            "K": deepcopy(c["K"]),
            "resolution": list(c["resolution"]),
            "T_world_from_opencv_mm": t.tolist(),
            "table_z_world_mm": float(self._profile["table_z_base_mm"]),
        }

    def frame(self, name, image, T_base_flange=None):
        """Undistort a native RGB image without changing K, size or channel order."""
        cam = self.camera(name, T_base_flange)
        if image is None or tuple(cam["resolution"]) != image.shape[1::-1]:
            raise ValueError("wrong capture resolution")
        k, d = lens(self._camera(name))
        if np.any(d):
            import cv2

            image = cv2.undistort(image, k, d, None, k)
        return image, cam
