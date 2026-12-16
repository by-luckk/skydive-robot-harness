"""Local stereo from a short lateral motion of one wrist camera.

The caller supplies two undistorted uint8 RGB frames and their respective
sky_calibration poses. The scene must remain static with the gripper open,
off the scene and clear of the patch in both frames. This module does not
command motion or check that precondition. A moving surface, a reflection,
or a repeated pattern can produce plausible but wrong geometry.

scan(cal0, rgb0, cal1, rgb1, u, v) returns a Scan or raises ValueError.
The clicked pixel is always measured directly. Nearby pixels can veto the
measurement but never substitute for a missing centre correspondence.
"""

from dataclasses import dataclass

import numpy as np

from rua_stereo import _rgb, _sample, _View, triangulate


@dataclass(frozen=True)
class Point:
    uv_a: tuple[float, float]
    uv_b: tuple[float, float]
    xyz_mm: tuple[float, float, float]
    sigma_mm: float
    zncc: float
    angle_deg: float


@dataclass(frozen=True)
class Scan(Point):
    """Table-relative mm. z_range_mm is visible support, not object extent.

    sigma_mm is the worst-axis standard deviation for independent 1 px
    perturbations in each image, without calibration or motion uncertainty.
    points[0] is the centre. count includes that centre.
    """

    z_range_mm: tuple[float, float]
    points: tuple[Point, ...]

    @property
    def count(self):
        return len(self.points)


# A small photometric window, with extra checks on the clicked core to
# reject a sharp surrounding background that dominates an occluded centre.
_PATCH = np.mgrid[-3:4, -3:4].reshape(2, -1).T
_CORE = np.max(np.abs(_PATCH), axis=1) <= 1


def _normalize(data):
    zero = data - data.mean(axis=-2, keepdims=True)
    norm = np.sqrt(np.einsum("...ij,...ij->...", zero, zero))
    valid = norm >= 3 * np.sqrt(data.shape[-2] * data.shape[-1])
    return zero / np.maximum(norm[..., None, None], 1e-9), valid


class _Search:
    def __init__(self, a, rgb_a, b, rgb_b):
        self.a, self.b = a, b
        self.src, self.dst = rgb_a, rgb_b
        self.h = b.p @ a.inv
        self.e = b.p @ (a.center - b.center)
        self.delta = _PATCH @ self.h[:, :2].T

    def match(self, uv):
        source = uv + _PATCH
        if not np.all((source >= 0) & (source < self.a.size - 1)):
            raise ValueError("reference patch outside frame")
        patch = _sample(self.src, source)
        ref, ok = _normalize(patch)
        core, core_ok = _normalize(patch[_CORE])
        if not (ok and core_ok):
            raise ValueError("insufficient texture at selected pixel")

        # q(z) ~ h [u, v, 1] z + e. Search from infinity in the only
        # positive-depth direction along the epipolar line, without a
        # surface-height prior. s measures pixels on the dominant axis.
        ray = self.h @ [*uv, 1.0]
        if ray[2] <= 0:
            raise ValueError("views do not face the same direction")
        anchor = ray[:2] / ray[2]
        d = self.e[:2] - self.e[2] * anchor
        scale = np.max(np.abs(d))
        if scale < 1e-9:
            raise ValueError("no lateral parallax")
        direction = d / scale
        axis = np.argmax(np.abs(d))
        steps = (np.arange(int(self.b.size[axis])) - anchor[axis]) * direction[axis]
        steps = steps[steps >= 0]

        def score(s):
            # Warp all offsets using a local plane parallel to sensor A
            # at the candidate centre's depth. ratio = depth_a / depth_b.
            q = anchor + s[:, None] * direction
            ratio = (1 - self.e[2] * s / scale) / ray[2]
            delta = ratio[:, None, None] * self.delta
            denom = 1 + delta[..., 2:]
            with np.errstate(divide="ignore", invalid="ignore"):
                coords = (q[:, None] + delta[..., :2]) / denom
            valid = (ratio > 0) & np.all(denom[..., 0] > 0, axis=1)
            valid &= np.all((coords >= 0) & (coords < self.b.size - 1), axis=(1, 2))
            values = np.full(len(s), -np.inf)
            samples = _sample(self.dst, coords[valid])
            patches, textured = _normalize(samples)
            zncc = np.einsum("nij,ij->n", patches, ref)
            values[valid] = np.where(textured, zncc, -np.inf)
            return values

        values = score(steps)
        if not np.isfinite(values).any():
            raise ValueError("no visible textured match")
        index = np.argmax(values)
        peak = steps[index]
        # Subpixel refinement also works when the input is a fractional click.
        fine = peak + np.arange(-4, 5) / 4
        scores = score(fine)
        best = np.argmax(scores)
        if best == 0 or best == len(fine) - 1 or scores[best] < 0.8:
            raise ValueError("weak RGB match")
        neighbors = scores[best - 1 : best + 2]
        if not np.isfinite(neighbors).all():
            raise ValueError("peak clipped by image boundary")
        left, middle, right = neighbors
        curvature = 2 * middle - left - right
        if curvature < 1e-5:
            raise ValueError("flat correlation peak")
        shift = fine[best] + 0.125 * (right - left) / curvature
        # Compare like-for-like integer samples. Comparing a refined peak
        # against unrefined alternatives would reward half-pixel ties.
        other = values[np.abs(steps - shift) > 2.5]
        if shift <= 0 or not len(other) or values[index] - other.max() < 0.08:
            raise ValueError("ambiguous RGB match")

        q = anchor + shift * direction
        delta = self.delta * ((1 - self.e[2] * shift / scale) / ray[2])
        coords = (q + delta[:, :2]) / (1 + delta[:, 2:])
        target = _sample(self.dst, coords)
        candidate, textured = _normalize(target)
        inner, inner_ok = _normalize(target[_CORE])
        zncc = np.sum(ref * candidate)
        if not (textured and inner_ok) or zncc < 0.8 or np.sum(core * inner) < 0.7:
            raise ValueError("unreliable centre of patch")
        # A single differently moving centre pixel must not borrow all
        # its evidence from surrounding, well-matched texture.
        mid = len(ref) // 2
        residual = np.linalg.norm(ref[mid] - candidate[mid]) * np.sqrt(len(ref))
        if residual > 1.0:
            raise ValueError("inconsistent centre pixel")
        return q, float(np.clip(zncc, -1, 1))


def scan(cal0, rgb0, cal1, rgb1, u, v):
    """Measure (u, v) in frame 0 and an 8 px neighbourhood of that surface."""
    a, b = _View(cal0, (u, v)), _View(cal1)
    if cal0["table_z_world_mm"] != cal1["table_z_world_mm"]:
        raise ValueError("incompatible table frames")
    rgb0, rgb1 = _rgb(a, rgb0), _rgb(b, rgb1)
    forward = _Search(a, rgb0, b, rgb1)
    reverse = _Search(b, rgb1, a, rgb0)

    def measure(uv):
        q, score = forward.match(uv)
        back, second = reverse.match(q)
        if np.linalg.norm(back - uv) > 0.75:
            raise ValueError("inconsistent reverse match")
        m = triangulate(cal0, uv, cal1, q)
        return Point(
            tuple(map(float, uv)),
            m.uv_b,
            m.xyz_mm,
            m.sigma_mm,
            min(score, second),
            m.angle_deg,
        )

    center = measure(a.uv)
    points = {(0, 0): center}
    # Require a connected group near the centre disparity. Compare in
    # pixels after transporting centre depth through the actual poses.
    depth = a.p[2] @ (np.asarray(center.xyz_mm) - a.center)
    for radius in (1, 2):
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                if max(abs(dx), abs(dy)) != radius:
                    continue
                parent = (np.sign(dx), np.sign(dy))
                if radius == 2 and parent not in points:
                    continue
                uv = a.uv + np.array([dx, dy]) * 4
                try:
                    p = measure(uv)
                    predicted, _ = b.project(a.center + depth * (a.inv @ [*uv, 1]))
                except ValueError:
                    continue
                if np.linalg.norm(p.uv_b - predicted) <= 0.8 + 0.15 * np.linalg.norm(
                    uv - a.uv
                ):
                    points[dx, dy] = p
        if radius == 1 and len(points) < 3:
            raise ValueError("insufficient local support for centre disparity")
    heights = [p.xyz_mm[2] for p in points.values()]
    return Scan(
        uv_a=center.uv_a,
        uv_b=center.uv_b,
        xyz_mm=center.xyz_mm,
        sigma_mm=center.sigma_mm,
        zncc=center.zncc,
        angle_deg=center.angle_deg,
        z_range_mm=(min(heights), max(heights)),
        points=tuple(points.values()),
    )
