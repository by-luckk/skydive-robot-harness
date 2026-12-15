"""Locate a thin dark opening near a user-selected point on the head RGB.

No simulator geometry or object parameters. The caller must estimate the
height of the opening above the tabletop. The fit assumes a horizontal slot.
"""

from math import atan2, degrees

import numpy as np

from sky_calibration import HEIGHT, WIDTH, pixel_to_xy, wrist_calibration, xy_to_pixel


def _interior_blobs(mask):
    """8-connected dark regions wholly inside the search window."""
    work = np.pad(mask, 1)
    for y, x in zip(*np.nonzero(work), strict=True):
        if not work[y, x]:
            continue
        work[y, x] = False
        stack = [(x, y)]
        pts = []
        touches = False
        while stack:
            a, b = stack.pop()
            touches |= a in (1, mask.shape[1]) or b in (1, mask.shape[0])
            pts.append((a - 1, b - 1))
            for j in range(b - 1, b + 2):
                for i in range(a - 1, a + 2):
                    if work[j, i]:
                        work[j, i] = False
                        stack.append((i, j))
        if not touches and len(pts) >= 8:
            yield np.asarray(pts)


def _estimate(gray, pts, offset, h):
    # A thin straight component has a dominant axis and negligible
    # curvature. The covariance also gives a scale for the contrast test.
    mean = pts.mean(0)
    values, axes = np.linalg.eigh((pts - mean).T @ (pts - mean) / len(pts))
    short, long = np.sqrt(values + 1 / 12)
    if long < 4 * short:
        return None
    samples = mean + np.linspace(-1.5, 1.5, 13)[:, None] * long * axes[:, 1]
    sides = np.vstack([samples + sign * 4 * short * axes[:, 0] for sign in [-1, 1]])
    i, j = np.rint(sides).astype(int).T
    if (
        i.min() < 0
        or j.min() < 0
        or i.max() >= gray.shape[1]
        or j.max() >= gray.shape[0]
    ):
        return None
    margin = gray[j, i]
    shade = gray[pts[:, 1], pts[:, 0]]
    bright = float(np.median(margin))
    dark = float(np.median(shade))
    contrast = bright - dark
    if (
        contrast < 0.4 * bright
        or contrast < 32
        or np.percentile(margin, 15) < dark + 0.55 * contrast
    ):
        return None
    # Include the partially covered edge pixels of the thin line, which
    # encode subpixel slope even if its binary silhouette is nearly flat.
    halo = np.zeros_like(gray, dtype=bool)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            halo[pts[:, 1] + dy, pts[:, 0] + dx] = True
    j, i = np.nonzero(halo)
    weight = np.clip((bright - gray[j, i]) / contrast, 0, 1)
    weight[weight < 0.05] = 0
    pixels = np.column_stack((i, j)) + offset + 0.5
    xy = np.array([pixel_to_xy(u, v, h) for u, v in pixels])
    center = np.average(xy, axis=0, weights=weight)
    relative = xy - center
    cov = (relative.T * weight) @ relative / weight.sum()
    _, vectors = np.linalg.eigh(cov)
    dx, dy = vectors[:, 1]
    angle = (degrees(atan2(dy, dx)) + 90) % 180 - 90
    return float(center[0]), float(center[1]), float(angle)


def slot(rgb, u, v, h, window=60):
    """Return center x, y in table mm and undirected world angle in degrees.

    Give a native 640x480 uint8 frame, approximate center in original
    pixels and opening height in mm. The major-axis angle is measured
    from +X toward +Y and wrapped to [-90, 90). This is NOT a gripper yaw.
    Raises ValueError when no sufficiently supported line is found.
    """
    image = np.asarray(rgb)
    if (
        image.shape != (HEIGHT, WIDTH, 3)
        or image.dtype != np.uint8
        or not (0 <= u < WIDTH and 0 <= v < HEIGHT and 0 <= h <= 380)
    ):
        raise ValueError("Invalid RGB image, pixel or plane")
    half = window
    x, y = int(u), int(v)
    offset = np.array([max(0, x - half), max(0, y - half)])
    region = image[offset[1] : y + half, offset[0] : x + half]
    gray = region.mean(2)
    threshold = np.percentile(gray, 90) * 0.45
    candidates = []
    for pts in _interior_blobs(gray < threshold):
        distance = np.linalg.norm(pts.mean(0) + offset + 0.5 - [u, v])
        if distance > min(20, half / 3):
            continue
        estimate = _estimate(gray, pts, offset, h)
        if estimate is not None:
            candidates.append((distance, estimate))
    if not candidates:
        raise ValueError("No clear dark slot near this pixel")
    return min(candidates)[1]


def stereo_slot(head, wrist, ee, u, v, a, b):
    """Triangulate a horizontal slit selected in two initial RGB views."""
    x, y, angle = slot(head, u, v, 0)
    # Undo the temporary plane projection to get the weighted pixel.
    wx, wy, wa = slot(wrist, a, b, 0, 90)
    uv = xy_to_pixel(wx, wy, 0)
    cal = wrist_calibration(ee)
    t = np.asarray(cal["T_world_from_opencv_mm"])
    ray = t[:3, :3] @ np.linalg.solve(cal["K"], [*uv, 1.0])
    p = t[:3, 3] - [0, 0, cal["table_z_world_mm"]]
    q = np.array([x, y, 0.0])
    hx, hy = pixel_to_xy(*xy_to_pixel(x, y, 0), 1)
    direction = np.array([hx - x, hy - y, 1.0])
    A = np.column_stack([direction, -ray])
    h, d = np.linalg.lstsq(A, p - q, rcond=None)[0]
    center = q + h * direction
    other = p + d * ray
    if not (
        0 <= h <= 380
        and d > 0
        and np.linalg.norm(center - other) < 6
        and np.linalg.cond(A) < 10
    ):
        raise ValueError("No consistent stereo match")
    # Also reject inconsistent directions when matching multiple dark edges.
    delta = np.array([np.cos(np.deg2rad(wa)), np.sin(np.deg2rad(wa))])
    pixel = xy_to_pixel(*(np.array([wx, wy]) + delta), 0)
    edge_ray = t[:3, :3] @ np.linalg.solve(cal["K"], [*pixel, 1.0])
    normal = np.cross(ray, edge_ray)
    along = np.cross(normal, [0, 0, 1])
    diff = (degrees(atan2(along[1], along[0])) - angle + 90) % 180 - 90
    if abs(diff) > 20:
        raise ValueError("Inconsistent slit directions")
    return (*map(float, (center + other) / 2), angle)
