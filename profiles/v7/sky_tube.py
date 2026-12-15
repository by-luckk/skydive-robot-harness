"""Estimate a recumbent tube's grip pose from two clicks on head RGB."""

from math import atan2, degrees

import numpy as np

from sky_calibration import HEIGHT, WIDTH, pixel_to_xy


def _body(mask, seed):
    """White component nearest the midpoint of the selected segment."""
    y, x = np.nonzero(mask)
    if not len(x):
        raise ValueError("No bright body")
    k = np.argmin((x + 0.5 - seed[0]) ** 2 + (y + 0.5 - seed[1]) ** 2)
    stack = [(x[k], y[k])]
    mask[y[k], x[k]] = False
    points = []
    while stack:
        i, j = stack.pop()
        if i in (0, mask.shape[1] - 1) or j in (0, mask.shape[0] - 1):
            raise ValueError("Incomplete silhouette")
        points.append((i, j))
        for u, v in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
            if mask[v, u]:
                mask[v, u] = False
                stack.append((u, v))
    if len(points) < 60:
        raise ValueError("Insufficient support")
    return np.asarray(points) + 0.5


def tube(rgb, u_cap, v_cap, u_tip, v_tip, h):
    """Return (x_mm, y_mm, turn_degrees) near the cap on the white body.

    Mark the orange cap and the opposite tip in a native head RGB image.
    Supply the estimated height of the horizontal centerline above the table
    in mm. TURN 0 points the cap along +Y, TURN +90 along -X. The estimate
    assumes a visible silhouette and a distinct cap. Raises ValueError if
    either is missing or the selected endpoints are inconsistent.
    """
    image = np.asarray(rgb)
    picks = np.array([[u_cap, v_cap], [u_tip, v_tip]], dtype=float)
    span = np.linalg.norm(picks[1] - picks[0])
    if (
        image.shape != (HEIGHT, WIDTH, 3)
        or image.dtype != np.uint8
        or not ((picks >= 0) & (picks < [WIDTH, HEIGHT])).all()
        or not 0 <= h <= 380
        or not 15 <= span <= min(HEIGHT, WIDTH) / 2
    ):
        raise ValueError("Invalid image, endpoints or plane")
    pad = max(24, span * 0.55)
    origin = np.maximum(0, np.floor(picks.min(axis=0) - pad)).astype(int)
    x1, y1 = np.ceil(picks.max(axis=0) + pad).astype(int)
    crop = image[origin[1] : y1, origin[0] : x1].astype(np.int16)
    white = (crop.min(axis=2) >= 150) & (np.ptp(crop, axis=2) <= 36)
    body_uv = _body(white, picks.mean(axis=0) - origin) + origin
    r, g, b = crop.transpose(2, 0, 1)
    j, i = np.nonzero((r > 204) & (r - g > 18) & (g - b > 12))
    cap_uv = np.column_stack((i, j)) + origin + 0.5
    cap_uv = cap_uv[np.linalg.norm(cap_uv - picks[0], axis=1) < pad]
    if len(cap_uv) < 12:
        raise ValueError("No visible cap")

    # Fit on the assumed plane so camera foreshortening does not bias yaw.
    xy = np.array([pixel_to_xy(u, v, h) for u, v in body_uv])
    cap = np.array([pixel_to_xy(u, v, h) for u, v in cap_uv])
    marks = np.array([pixel_to_xy(u, v, h) for u, v in picks])
    center = xy.mean(axis=0)
    values, axes = np.linalg.eigh(np.cov(xy.T))
    if values[1] < 5 * values[0]:
        raise ValueError("Body is not elongated")
    normal, forward = axes.T
    if (marks[0] - marks[1]) @ forward < 0:
        forward = -forward
    along = (xy - center) @ forward
    tail, shoulder = np.percentile(along, [0.5, 99.5])
    length = shoulder - tail
    width = np.ptp(np.percentile((xy - center) @ normal, [1, 99]))
    if min(length, width) <= 0:
        raise ValueError("Degenerate body")
    ends = center + np.outer([shoulder, tail], forward)
    if np.max(np.linalg.norm(marks - ends, axis=1)) > 0.52 * length:
        raise ValueError("Clicks too far from tube ends")
    offset = cap - ends[0]
    support = (
        (np.abs(offset @ normal) < 0.8 * width)
        & (offset @ forward > -0.15 * width)
        & (offset @ forward < width)
    )
    if support.sum() < 12:
        raise ValueError("Cap does not meet shoulder")
    grip = ends[0] - 0.25 * length * forward
    return float(grip[0]), float(grip[1]), degrees(atan2(-forward[0], forward[1]))
