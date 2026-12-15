"""RGB + robot state only. Local foreground snap on the operator's saved view."""

import numpy as np

from sky_calibration import pixel_to_xy, wrist_pixel_to_xy


def vertical_height(u, v, a, b):
    """Estimate height from clicks on the foot and top of a vertical line."""
    foot = np.array(pixel_to_xy(u, v))
    lo = np.array(pixel_to_xy(a, b))
    ray = np.array(pixel_to_xy(a, b, 1)) - lo
    if ray @ ray < 0.01:
        raise ValueError("Not enough parallax")
    h = (foot - lo) @ ray / (ray @ ray)
    if not 0 <= h <= 380 or np.linalg.norm(lo + ray * h - foot) > 16:
        raise ValueError("Inconsistent vertical line")
    return float(h)


def snap(image, u, v):
    # Estimate background color in an annulus. Find nearby contiguous contrast.
    x0, y0 = int(u) - 40, int(v) - 40
    if x0 < 0 or y0 < 0 or x0 + 81 > 640 or y0 + 81 > 480:
        raise ValueError
    img = image[y0 : y0 + 81, x0 : x0 + 81, :3].astype(float)
    r, c = np.indices((81, 81)) - 40
    border = img[(r * r + c * c > 32**2) & (r * r + c * c < 40**2)]
    bg = np.median(border, axis=0)

    # Scale the expected background for cast shadows. Preserve bright parts.
    def distance(a):
        shade = np.clip(a @ bg / max(bg @ bg, 1), 0.26, 1)
        return np.linalg.norm(a - shade[..., None] * bg, axis=-1)

    mask = distance(img) > max(34, np.percentile(distance(border), 55) * 1.8)
    candidates = []
    for y, x in zip(*np.where(mask)):
        if not mask[y, x]:
            continue
        stack = [(x, y)]
        mask[y, x] = False
        pts = []
        while stack:
            a, b = stack.pop()
            pts.append((a, b))
            for i, j in ((a - 1, b), (a + 1, b), (a, b - 1), (a, b + 1)):
                if 0 <= i <= 80 and 0 <= j <= 80 and mask[j, i]:
                    mask[j, i] = False
                    stack.append((i, j))
        if len(pts) < 45:
            continue
        low, high = np.min(pts, axis=0), np.max(pts, axis=0)
        if min(low) == 0 or max(high) == 80:
            continue
        xy = (low + high + 1) / 2
        dist = np.linalg.norm(xy - 40)
        if dist < 20:
            candidates.append((dist, xy + [x0, y0]))
    if not candidates:
        raise ValueError
    return min(candidates, key=lambda a: a[0])[1]


def translate(command, obs, ref):
    w = command.upper().split()
    if w == ["WAIT"]:
        return {"wait": 5}
    if len(w) < 2 or w[0] not in ("L", "R") or len(command) > 90:
        raise ValueError
    side = "left" if w[0] == "L" else "right"
    if w[1] in ("RIM", "NEST"):
        from sky_rim import rim

        if ref is None:
            raise ValueError
        if w[1] == "RIM":
            u, v, h, angle = map(float, w[2:])
            x, y, r = rim(ref, u, v, h)
            if not np.isfinite(angle):
                raise ValueError
            a = np.radians(angle)
            return {
                "action": f"{w[0]} XY {x + r * np.cos(a):.2f} {y + r * np.sin(a):.2f}"
            }
        u, v, a, b, h = map(float, w[2:])
        x, y, _ = rim(ref, u, v, h)
        i, j, _ = rim(ref, a, b, h)
        return {"action": f"{w[0]} D {i - x:.2f} {j - y:.2f} 0"}
    if w[1] in ("SHIFT", "VEC"):
        if w[1] == "VEC":
            u, v, h, a, b, z = map(float, w[2:])
        else:
            u, v, a, b, h = map(float, w[2:])
            z = h
        if not (0 <= h <= 380 and 0 <= z <= 380):
            raise ValueError
        x, y = pixel_to_xy(u, v, h)
        i, j = pixel_to_xy(a, b, z)
        return {"action": f"{w[0]} D {i - x:.2f} {j - y:.2f} 0"}
    if w[1] in ("AIM", "SNAP", "WRIST"):
        u, v, h = map(float, w[2:])
        if not (0 <= h <= 380 and 0 <= u < 640 and 0 <= v < 480):
            raise ValueError
        if w[1] == "SNAP":
            if ref is None:
                raise ValueError
            u, v = snap(ref, u, v)
        if w[1] == "WRIST":
            x, y = wrist_pixel_to_xy(obs["state"][side + "_ee_pose"], u, v, h)
        else:
            x, y = pixel_to_xy(u, v, h)
        return {"action": f"{w[0]} XY {x:.2f} {y:.2f}"}
    if w[1] == "POSE" and (
        len(w) != 7 or not all(np.isfinite(float(v)) for v in w[2:])
    ):
        raise ValueError
    if w[1] not in (
        "XY",
        "D",
        "Z",
        "G",
        "F",
        "VIEW",
        "HOME",
        "READY",
        "TURN",
        "TILT",
        "WIDTH",
        "POSE",
        "SLIDE",
        "SWEEP",
        "PICK",
        "DROP",
        "TAP",
    ):
        raise ValueError
    return {"action": " ".join(w)}
