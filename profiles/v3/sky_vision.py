"""RGB + robot state only. Local foreground snap on the operator's saved view."""

import numpy as np

from sky_calibration import pixel_to_xy, wrist_pixel_to_xy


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
        "TAP",
    ):
        raise ValueError
    return {"action": " ".join(w)}
