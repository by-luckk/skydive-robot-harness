"""Two-view measurements from simultaneous RGB frames and public calibrations.

Both cameras use sky_calibration conventions. No scene model, depth map, prior
object pose or learned template is used. The caller must supply the wrist
calibration for the same robot observation as the images. Reprojection cannot
detect two unrelated points lying on corresponding epipolar lines.
"""

from dataclasses import dataclass, replace

import numpy as np

# These are image geometry / match quality gates, shared across all cameras.
_MIN_SIN = np.sin(np.deg2rad(3.0))
_MAX_ERROR_PX = 3.0


@dataclass(frozen=True)
class Measurement:
    xyz_mm: tuple[float, float, float]
    error_px: float  # Maximum per-view Euclidean reprojection residual.
    sigma_mm: float  # Worst principal-axis 1σ for independent 1 px input noise.
    angle_deg: float  # Acute angle between the two sight lines.
    uv_b: tuple[float, float]
    zncc: float | None = None


class _View:
    def __init__(self, cal, uv=None):
        k = np.asarray(cal["K"], dtype=float)
        t = np.asarray(cal["T_world_from_opencv_mm"], dtype=float)
        self.size = np.asarray(cal["resolution"], dtype=float)
        if (
            k.shape != (3, 3)
            or t.shape != (4, 4)
            or self.size.shape != (2,)
            or not np.isfinite(k).all()
            or not np.isfinite(t).all()
            or not np.all(self.size > 0)
            or not np.allclose(k[2], [0, 0, 1])
            or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-6)
            or not (k[0, 0] > 0 and k[1, 1] > 0)
        ):
            raise ValueError("invalid camera calibration")
        self.center = t[:3, 3] - np.array([0, 0, cal["table_z_world_mm"]])
        if not np.isfinite(self.center).all():
            raise ValueError("invalid camera origin")
        self.p = k @ t[:3, :3].T
        self.inv = np.linalg.inv(self.p)
        if uv is not None:
            self.uv = np.asarray(uv, dtype=float)
            if self.uv.shape != (2,) or not self.inside(self.uv):
                raise ValueError("pixel outside image")
            self.ray = self.rays(self.uv)

    def inside(self, uv):
        return np.all((uv >= 0) & (uv < self.size))

    def rays(self, uv):
        rays = uv @ self.inv[:, :2].T + self.inv[:, 2]
        return rays / np.linalg.norm(rays, axis=-1, keepdims=True)

    def project(self, point):
        px = self.p @ (point - self.center)
        if px[2] <= 0:
            raise ValueError("point behind camera")
        pred = px[:2] / px[2]
        jac = (self.p[:2] - np.outer(pred, self.p[2])) / px[2]
        return pred, jac


def triangulate(cal_a, uv_a, cal_b, uv_b):
    """Triangulate corresponding native pixels. Return table-frame millimetres.

    Reject ill-conditioned pairs, behind-camera points, and inconsistent
    observations. sigma_mm models pixel noise only, not calibration biases.
    """
    a, b = _View(cal_a, uv_a), _View(cal_b, uv_b)
    sine = np.linalg.norm(np.cross(a.ray, b.ray))
    if sine < _MIN_SIN:
        raise ValueError("insufficient parallax")
    d = np.column_stack([a.ray, -b.ray])
    sa, sb = np.linalg.lstsq(d, b.center - a.center, rcond=None)[0]
    if min(sa, sb) <= 0:
        raise ValueError("point behind camera")
    point = (a.center + sa * a.ray + b.center + sb * b.ray) / 2
    # Start at the midpoint of closest approach, then minimise pixel error
    # instead of ray distance, since cameras may have different focal lengths.
    for _ in range(10):
        pa, ja = a.project(point)
        pb, jb = b.project(point)
        jac = np.vstack([ja, jb])
        residual = np.array([a.uv - pa, b.uv - pb])
        delta = np.linalg.lstsq(jac, residual.ravel(), rcond=None)[0]
        if np.linalg.norm(delta) < 1e-6:
            break
        point += delta
    else:
        raise ValueError("unstable triangulation")
    error = np.linalg.norm(residual, axis=1).max()
    if error > _MAX_ERROR_PX or not (a.inside(pa) and b.inside(pb)):
        raise ValueError("inconsistent reprojection")
    smallest = np.linalg.svd(jac, compute_uv=False)[-1]
    if smallest <= np.finfo(float).eps:
        raise ValueError("singular geometry")
    return Measurement(
        tuple(map(float, point)),
        float(error),
        float(1 / smallest),
        float(np.rad2deg(np.arcsin(min(1.0, sine)))),
        tuple(map(float, b.uv)),
    )


def _rgb(view, image):
    rgb = np.asarray(image)
    if rgb.dtype != np.uint8 or rgb.shape != (*view.size[::-1], 3):
        raise ValueError("expected native uint8 RGB frame")
    return rgb


def _sample(rgb, uv):
    """Bilinear interpolation at a batch of in-bounds coordinates."""
    x, y = np.moveaxis(uv.astype(int), -1, 0)
    dx, dy = np.moveaxis(uv - np.floor(uv), -1, 0)[..., None]
    top = rgb[y, x] * (1 - dx) + rgb[y, x + 1] * dx
    bot = rgb[y + 1, x] * (1 - dx) + rgb[y + 1, x + 1] * dx
    return top * (1 - dy) + bot * dy


def _search(a, rgb_a, b, rgb_b):
    # Search the entire visible epipolar line, with no scene depth interval.
    offset = b.center - a.center
    line = np.cross(b.p @ offset, b.p @ a.ray)
    i = int(np.argmax(np.abs(line[:2])))
    if abs(line[i]) < 1e-10:
        raise ValueError("degenerate epipolar line")
    uv = np.empty((int(b.size[1 - i]) * 2, 2))
    uv[:, 1 - i] = np.arange(len(uv)) * 0.5
    uv[:, i] = -(line[2] + line[1 - i] * uv[:, 1 - i]) / line[i]
    uv = uv[np.all((uv >= 0) & (uv < b.size), axis=1)]
    rays = b.rays(uv)
    dot = rays @ a.ray
    valid = 1 - dot**2 >= _MIN_SIN**2
    uv, rays, dot = uv[valid], rays[valid], dot[valid]
    dist = (offset @ a.ray - dot * (rays @ offset)) / (1 - dot**2)
    valid = (dist > 0) & (dist * dot > rays @ offset)
    uv, rays, dist = uv[valid], rays[valid], dist[valid]
    if not len(uv):
        raise ValueError("no common field of view")

    patch = a.uv + np.mgrid[-4:5, -4:5].reshape(2, -1).T
    if not np.all((patch >= 0) & (patch < a.size - 1)):
        raise ValueError("reference patch crosses image border")
    ref = _sample(rgb_a, patch)
    ref -= ref.mean(axis=0)
    if ref.std() < 3:
        raise ValueError("insufficient RGB texture")
    ref /= np.linalg.norm(ref)

    # A tangent plane perpendicular to the ray bisector compensates local
    # rotation and magnification without assuming a known surface height.
    normal = rays + a.ray
    patch_rays = a.rays(patch)
    denom = normal @ patch_rays.T
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (dist * (normal @ a.ray))[:, None] / denom
        projected = z[..., None] * (patch_rays @ b.p.T) - b.p @ offset
        coords = projected[..., :2] / projected[..., 2:]
    valid = np.all((z > 0) & (projected[..., 2] > 0), axis=1)
    valid &= np.all((coords >= 0) & (coords < b.size - 1), axis=(1, 2))
    uv = uv[valid]
    if not len(uv):
        raise ValueError("no visible matching patch")
    candidates = _sample(rgb_b, coords[valid])
    candidates -= candidates.mean(axis=1, keepdims=True)
    std = candidates.std(axis=(1, 2))
    score = np.einsum("nij,ij->n", candidates, ref) / (
        np.maximum(std, 1e-9) * np.sqrt(ref.size)
    )
    score[std < 3] = -1
    best = np.argmax(score)
    # Alternatives within the patch radius are part of the same local peak.
    other = score[np.linalg.norm(uv - uv[best], axis=1) > 4]
    if score[best] < 0.8 or not len(other) or score[best] - other.max() < 0.08:
        raise ValueError("weak or ambiguous RGB match")
    return uv[best], float(np.clip(score[best], -1, 1))


def match(cal_a, rgb_a, uv_a, cal_b, rgb_b):
    """Conservative bidirectional epipolar ZNCC on native uint8 RGB frames.

    Returns a Measurement only for distinctive patches with a consistent
    reverse match. For occlusions or weak matches use two explicit clicks.
    """
    a, b = _View(cal_a, uv_a), _View(cal_b)
    rgb_a, rgb_b = _rgb(a, rgb_a), _rgb(b, rgb_b)
    uv_b, score = _search(a, rgb_a, b, rgb_b)
    back, reverse = _search(_View(cal_b, uv_b), rgb_b, a, rgb_a)
    if np.linalg.norm(back - a.uv) > 1.0:
        raise ValueError("inconsistent reverse match")
    return replace(triangulate(cal_a, uv_a, cal_b, uv_b), zncc=min(score, reverse))
