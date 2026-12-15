"""Fit a horizontal circular edge near a user-selected pixel in one RGB frame.

The fitted circle lies on the caller's assumed plane. It does not determine
the height, classify objects, or tell whether a grasp is possible.
"""

import numpy as np

from sky_calibration import HEIGHT, WIDTH, calibration, pixel_to_xy


def _rectify(image, u, v, h):
    """Sample a square patch on the plane at roughly native pixel resolution."""
    cal = calibration()
    transform = np.array(cal["T_world_from_opencv_mm"])
    origin = np.array(pixel_to_xy(u, v, h))
    scale = np.linalg.norm(pixel_to_xy(u - 1 if u >= 1 else u + 1, v, h) - origin)
    center = np.r_[origin, h + cal["table_z_world_mm"]]
    basis = np.column_stack(([scale, 0, 0], [0, scale, 0], center - transform[:3, 3]))
    matrix = np.asarray(cal["K"]) @ transform[:3, :3].T @ basis
    y, x = np.mgrid[-96:97, -96:97]
    a, b, c = matrix @ np.stack([x.ravel(), y.ravel(), np.ones(x.size)])
    # Calibration pixels use the top-left image corner as (0, 0).
    a = a / c - 0.5
    b = b / c - 0.5
    valid = (c > 0) & (a >= 1) & (b >= 1) & (a < WIDTH - 2) & (b < HEIGHT - 2)
    a, b = a.clip(0, WIDTH - 2), b.clip(0, HEIGHT - 2)
    i, j = a.astype(int), b.astype(int)
    da, db = (a - i)[:, None], (b - j)[:, None]
    top = image[j, i] * (1 - da) + image[j, i + 1] * da
    bottom = image[j + 1, i] * (1 - da) + image[j + 1, i + 1] * da
    crop = ((1 - db) * top + db * bottom).reshape((*x.shape, 3))
    return origin, scale, x, y, crop, valid.reshape(x.shape)


def _edges(rgb, valid):
    """RGB gradient magnitude and its direction modulo pi."""
    gy, gx = np.gradient(rgb, axis=(0, 1))
    xx, yy, xy = (gx * gx).sum(2), (gy * gy).sum(2), (gx * gy).sum(2)
    phi = 0.5 * np.arctan2(2 * xy, xx - yy)
    contrast = np.sqrt((xx + yy) / 3)
    keep = valid & (contrast > 9)
    return (
        keep,
        np.cos(phi[keep]),
        np.sin(phi[keep]),
        np.clip(contrast[keep] / 40, 0, 1),
    )


def _propose(x, y, nx, ny, strength):
    """Vote in center-radius space for edges whose normals pass near center."""
    centers = np.mgrid[-18:19:2, -18:19:2].reshape(2, -1).T
    candidates = []
    for cx, cy in centers:
        dx, dy = x - cx, y - cy
        d2 = dx * dx + dy * dy
        score = (dx * nx + dy * ny) ** 2 / np.maximum(1, d2)
        weight = strength * np.clip((score - 0.72) / 0.28, 0, 1)
        radii = np.rint(np.sqrt(d2)).astype(int)
        votes = np.bincount(radii, weight, minlength=84)
        # Favor full circles over long partial arcs or straight segments.
        support = np.convolve(votes, [1, 2, 3, 2, 1], mode="same")[6:77]
        rs = np.arange(6, 77)
        costs = support / (rs**0.8) * np.exp(-(cx * cx + cy * cy) / (2 * 23**2))
        k = int(np.argmax(costs))
        candidates.append((costs[k], cx, cy, rs[k]))
    return max(candidates)[1:]


def rim(rgb, u, v, h):
    """Return (center_x_mm, center_y_mm, radius_mm), or raise ValueError.

    Pass native 640x480 uint8 RGB, an approximate rim center in head image
    pixels and the estimated height of the lip in mm above the table.
    The estimate assumes a horizontal circle. A wrong plane affects all
    three outputs. The selected contour can be the inner or the outer lip.
    """
    img = np.asarray(rgb)
    if (
        img.shape != (HEIGHT, WIDTH, 3)
        or img.dtype != np.uint8
        or not (0 <= u < WIDTH and 0 <= v < HEIGHT and 0 <= h <= 380)
    ):
        raise ValueError("Invalid RGB image, pixel or plane")
    origin, scale, x, y, crop, valid = _rectify(img, u, v, h)
    keep, nx, ny, strength = _edges(crop, valid)
    if keep.sum() < 30:
        raise ValueError("No visible rim")
    x, y = x[keep], y[keep]
    # Vertical walls create extra contours toward the camera. Prefer
    # support on the far side of the candidate for initializing the lip,
    # then fit the full circumference with symmetric residual weights.
    ray = origin - np.asarray(calibration()["T_world_from_opencv_mm"])[:2, 3]
    if np.linalg.norm(ray) > 0:
        ray /= np.linalg.norm(ray)
    score = strength * (
        1
        + 0.5
        * np.clip((x * ray[0] + y * ray[1]) / np.maximum(1, np.hypot(x, y)), -1, 1)
    )
    cx, cy, r = _propose(x, y, nx, ny, score)
    for width in (4.0, 3.0, 2.5, 2.0, 2.0, 2.0):
        dx, dy = x - cx, y - cy
        d = np.hypot(dx, dy)
        mask = (abs(d - r) < width) & (d > 0)
        dx, dy, ds = dx[mask] / d[mask], dy[mask] / d[mask], d[mask]
        cosine = np.abs(dx * nx[mask] + dy * ny[mask])
        w = (
            strength[mask]
            * np.clip((cosine - 0.8) / 0.2, 0, 1)
            * (1 - ((ds - r) / width) ** 2)
        )
        mat = np.column_stack((dx, dy, np.ones_like(dx)))
        update, _, rank, _ = np.linalg.lstsq(mat * w[:, None], (ds - r) * w, rcond=None)
        if rank < 3 or np.linalg.norm(update) > width:
            raise ValueError("Unstable fit")
        cx, cy, r = np.array([cx, cy, r]) + update
    # Reject extrapolation from small arcs, lines and unselected neighbors.
    angles = np.arctan2(dy, dx)
    coverage = np.histogram(angles[w > 0.13], bins=24, range=(-np.pi, np.pi))[0]
    if np.count_nonzero(coverage) < 20 or np.hypot(cx, cy) > 20 or not (6 < r < 76):
        raise ValueError("No supported rim near this pixel")
    return (
        float(origin[0] + scale * cx),
        float(origin[1] + scale * cy),
        float(scale * r),
    )
