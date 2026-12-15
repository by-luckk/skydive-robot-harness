"""Register two similarly shaped, flat colour regions in calibrated RGB images.

The operator selects a pixel inside each top surface and supplies its estimated
height above the tabletop in millimetres. Keep a clear, unoccluded reference
image of the target before moving the source. Positive angles turn +X toward
+Y as seen from above. No depth, object templates or simulator state are used.
"""

from math import isfinite

import numpy as np

from sky_calibration import HEIGHT, WIDTH, calibration, pixel_to_xy


def _region(rgb, u, v):
    """Find a compact connected region near an interior point."""
    im = np.asarray(rgb)
    if im.shape != (HEIGHT, WIDTH, 3) or im.dtype != np.uint8:
        raise ValueError("need original head-camera RGB")
    if not (0 <= u < WIDTH and 0 <= v < HEIGHT):
        raise ValueError("invalid pixel")
    # Bound the search and reject components truncated by the crop.
    x0, y0 = max(0, int(u) - 100), max(0, int(v) - 100)
    a = im[y0 : int(v) + 101, x0 : int(u) + 101].astype(np.float32)
    h, w = a.shape[:2]
    y, x = np.indices((h, w))
    d2 = (x + x0 + 0.5 - u) ** 2 + (y + y0 + 0.5 - v) ** 2
    # Vote for coherent colours close to the chosen point. Avoid assuming
    # a particular surface hue, table material or illumination level.
    region = d2 < 9**2
    patch = a[region]
    weight = np.exp(-d2[region] / 40)
    candidates = []
    for _ in range(4):
        if weight.sum() < 2:
            break
        votes = np.sum((patch[:, None] - patch) ** 2, axis=2) < 22**2
        idx = (votes @ weight).argmax()
        selected = votes[idx]
        colour = np.median(patch[selected], axis=0)
        weight[selected] = 0
        mask = np.sum((a - colour) ** 2, axis=2) < 30**2
        if not mask[region].any():
            continue
        sy, sx = np.unravel_index(np.where(mask, d2, np.inf).argmin(), mask.shape)
        stack = [(int(sx), int(sy))]
        mask[sy, sx] = False
        points = []
        while stack:
            i, j = stack.pop()
            if i in (0, w - 1) or j in (0, h - 1) or len(points) > 8000:
                points = []
                break
            points.append((i, j))
            for c, r in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                if mask[r, c]:
                    mask[r, c] = False
                    stack.append((c, r))
        if len(points) < 50:
            continue
        p = np.asarray(points)
        locality = np.exp(-d2[p[:, 1], p[:, 0]] / 40).sum()
        candidates.append((locality, p + (x0 + 0.5, y0 + 0.5)))
    if not candidates:
        raise ValueError("no isolated flat colour patch at selected pixel")
    return max(candidates, key=lambda item: item[0])[1]


def _shape(rgb, u, v, h):
    if not (isfinite(h) and 0 <= h <= 380):
        raise ValueError("check estimated plane height")
    uv = _region(rgb, u, v)
    # An equal-area pixel near the horizon covers more of the physical
    # surface. The planar homography has Jacobian proportional to depth^3.
    camera = calibration()
    fx = camera["K"][0][0]
    T = camera["T_world_from_opencv_mm"]
    slope = (uv[:, 1] - camera["K"][1][2]) / fx
    depth = (T[2][3] - camera["table_z_world_mm"] - h) / (-T[2][2] - T[2][1] * slope)
    weight = depth**3
    xy = np.array([pixel_to_xy(i, j, h) for i, j in uv])
    centre = np.average(xy, axis=0, weights=weight)
    z = (xy - centre) @ np.array([1, 1j])
    radius = np.sqrt(np.average(abs(z) ** 2, weights=weight))
    # Under rotation by theta, each complex moment of order k acquires
    # the phase k*theta. Odd orders distinguish opposing orientations.
    coeff = np.array(
        [(weight @ (z**k)) / (weight @ (abs(z) ** k)) for k in range(2, 7)]
    )
    return centre, radius, coeff


def measure(rgb, u, v, h, U, V, H, reference=None):
    """Estimate source centroid x, y, required centroid dx, dy (mm) and yaw (°).

    (u, v, h) selects the source in the current frame. (U, V, H) selects
    the target in the optional earlier reference frame, or the same frame.
    The change of yaw is about the source centroid. A different rotation
    pivot requires compensating translation. A poor fit raises ValueError.
    """
    source, r, a = _shape(rgb, u, v, h)
    target, s, b = _shape(rgb if reference is None else reference, U, V, H)
    if not 0.7 <= r / s <= 1.4:
        raise ValueError("region sizes disagree")
    angles = np.arange(-180.0, 180.0, 0.25)
    phases = np.exp(1j * np.deg2rad(angles[:, None]) * np.arange(2, 7))
    score = (phases @ (a * b.conj())).real
    k = score.argmax()
    if score[k] < 0.10 or score[k] < 0.83 * np.linalg.norm(a) * np.linalg.norm(b):
        raise ValueError("shapes disagree or yaw is unobservable")
    # Do not report a unique orientation for near-symmetric silhouettes.
    far = np.abs((angles - angles[k] + 180) % 360 - 180) > 30
    if score[far].max() > 0.97 * score[k]:
        raise ValueError("ambiguous yaw")
    return tuple(map(float, (*source, *(target - source), angles[k])))


def match(rgb, u, v, h, U, V, H, reference=None):
    """Return dx, dy, yaw correction from measure()."""
    return measure(rgb, u, v, h, U, V, H, reference)[2:]


def align_tcp(tcp_xy, rgb, u, v, h, U, V, H, reference=None):
    """Return absolute TCP x/y (mm) and relative yaw (°) for a rigid planar grasp.

    The source in rgb must still be at the position where it was grasped.
    Use a clear pre-grasp RGB if fingers obscure the source. The grasp point
    need not lie on the region centroid. Do not apply a second centroid shift.
    """
    p = np.asarray(tcp_xy, dtype=float)
    if p.shape != (2,) or not np.isfinite(p).all():
        raise ValueError("expected a finite TCP xy pair in millimetres")
    x, y, dx, dy, angle = measure(rgb, u, v, h, U, V, H, reference)
    theta = np.deg2rad(angle)
    a, b = np.cos(theta), np.sin(theta)
    offset = np.array([[a, -b], [b, a]]) @ (p - [x, y])
    goal = [x + dx, y + dy] + offset
    return float(goal[0]), float(goal[1]), angle


def surface_height(head, wrist, ee, u, v, a, b):
    """Triangulate a user-selected flat colour component seen in both cameras.

    Supply an unobstructed head frame and a recent wrist frame of an unchanged
    scene feature. Every ray is intersected with a common hypothetical plane.
    The Jacobian of the perspective warp keeps the area centroid consistent
    between views. Each centroid is affine in height.
    """
    from sky_calibration import wrist_calibration

    uv = _region(wrist, a, b)
    cal = wrist_calibration(ee)
    t = np.array(cal["T_world_from_opencv_mm"])
    origin = t[:3, 3] - [0, 0, cal["table_z_world_mm"]]
    rays = (
        np.column_stack([uv, np.ones(len(uv))])
        @ np.linalg.inv(cal["K"]).T
        @ t[:3, :3].T
    )
    if np.max(rays[:, 2]) > -0.05:
        raise ValueError("Need a downward looking wrist")
    slope = np.average(
        rays[:, :2] / rays[:, 2:3], axis=0, weights=abs(rays[:, 2]) ** -3
    )
    foot = origin[:2] - origin[2] * slope
    x0 = _shape(head, u, v, 0)[0]
    diff = _shape(head, u, v, 1)[0] - x0 - slope
    if diff @ diff < 0.05:
        raise ValueError("Insufficient parallax")
    h = diff @ (foot - x0) / (diff @ diff)
    if not 0 <= h < min(380, origin[2]) or np.linalg.norm(x0 - foot + h * diff) > 6:
        raise ValueError("Inconsistent RGB measurements")
    return float(h)
