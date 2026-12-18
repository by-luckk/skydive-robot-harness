"""Colour-independent bar detection in calibrated RGB. No access to assets."""

import numpy as np

from sky_calibration import calibration, wrist_calibration


def stripe(im, view, cutoff=60):
    bounds = [
        (155, 485, cutoff, 186, 13),
        (315, 640, 13, 180, 24),
        (0, 325, 13, 180, 24),
    ]
    l, r, t, b, h = bounds[view]
    data = im[: b + h, l:r].astype(float)
    top, mid, bot = (data[t + i : b + i] for i in [-min(t, h), 0, h])
    gap = np.max(abs(top - bot), axis=2)
    score = (
        np.minimum(np.max(abs(mid - bot), 2), np.max(abs(mid - top), 2)) - 0.85 * gap
    )
    score = np.where(score > 9, np.minimum(1, score / 25), 0.0)
    yy, xx = np.nonzero(score)
    if len(xx) < 16:
        raise ValueError("insufficient contrast")
    strengths = score[yy, xx]
    best = -1
    for m in np.arange(-0.31, 0.311, 0.01):
        a = (yy - m * (xx - (r - l) / 2) + 120).round().astype(int)
        totals = np.bincount(a, weights=strengths, minlength=500)
        totals = np.convolve(totals, np.ones(4), "same")
        k = totals.argmax()
        v = totals[k] / (1 + 2 * m * m if view else 1 + 0.3 * m * m)
        if v > best:
            best = v
            guess = m, k - 120
    m, q = guess
    for _ in range(3):
        near = abs(yy - (xx - (r - l) / 2) * m - q) < (0.72 * h)
        ids = np.unique(xx[near])
        groups = np.split(ids, np.flatnonzero(np.diff(ids) > 7) + 1)
        gr = max(groups, key=len)
        if len(gr) < 6:
            raise ValueError("occluded")
        a, b = gr[[0, -1]]
        good = near & (xx >= a) & (xx <= b)
        m, q = np.polyfit(xx[good] - (r - l) / 2, yy[good], 1)
    return np.array(
        [[x + l + 0.5, t + q + (x - (r - l) / 2) * m + 0.5] for x in (a, b)]
    )


def ray(cal, x, y):
    t = np.array(cal["T_world_from_opencv_mm"])
    v = t[:3, :3] @ np.linalg.solve(cal["K"], [x, y, 1])
    return t[:3, 3] - [0, 0, 765], v


def locate(obs, second=False, allow_compact=True):
    head = calibration()
    im = obs["vision"]["cam_head"]
    if second and allow_compact:
        try:
            point = compact(im, 0)
            return knob(obs, np.array([point, point]))
        except ValueError:
            pass
    uv = stripe(im, 0, 80 if second else 60)
    if second and allow_compact and uv[1, 0] - uv[0, 0] < 31:
        return knob(obs, uv)
    points = []
    for i, side in enumerate(("left", "right")):
        cam = wrist_calibration(obs["state"][side + "_ee_pose"])
        bar = stripe(obs["vision"]["cam_" + side + "_wrist"], i + 1)
        # Each wrist sees the outer part of the handle. Intersect a pair of
        # head rays with the plane swept out by its image line.
        origin, a = ray(cam, *bar[0])
        _, b = ray(cam, *bar[1])
        normal = np.cross(a, b)
        eye, v = ray(head, *uv[i])
        points.append(eye + v * ((origin - eye) @ normal) / (v @ normal))
    line = points[1] - points[0]
    if not np.isfinite(points).all() or abs(line[2]) > 26 or not 65 < line[0] < 415:
        raise ValueError("uncertain stereo")
    return (
        np.mean(points, 0),
        np.degrees(np.arctan2(line[1], line[0])),
        np.linalg.norm(line[:2]),
    )


def rotate(degrees):
    t = np.radians(degrees)
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


def hinge(obs, p, yaw):
    # The exposed hinge barrels have a vertical silhouette separate from the grip.
    im = obs["vision"]["cam_head"]
    ends = stripe(im, 0)[:, 0]
    y, x = np.nonzero(im[36:232].max(2) < 72)
    y += 36
    valid = (abs(x - 320) < 187) & ((x < ends[0] - 25) | (x > ends[1] + 25))
    cols = np.bincount(x[valid], minlength=640)
    x0 = np.argmax(cols)
    bar = valid & (abs(x - x0) < 14)
    if bar.sum() < 35:
        raise ValueError("hinge not visible")
    # Find the hinge axis from the visible barrels on the front panel.
    side = np.sign(x0 - ends.mean())
    rv = rotate(yaw)
    anchor = p[:2] + rv[:, 1] * 34
    normal = rv[:, 1]
    origins = []
    for u, v in zip(x[bar][::5], y[bar][::5]):
        eye, r = ray(calibration(), u + 0.5, v + 0.5)
        origins.append(
            eye[:2] + r[:2] * ((anchor - eye[:2]) @ normal) / (r[:2] @ normal)
        )
    pivot = np.median(origins, 0)
    if not 180 < np.linalg.norm(pivot - p[:2]) < 510:
        raise ValueError("uncertain hinge radius")
    return pivot, side


def operate(arms, door=False):
    try:
        p, yaw, width = locate(arms.obs)
        if (
            abs(yaw) > 21
            or p[1] < 36
            or p[1] > 205
            or not 66 < p[2] < 248
            or abs(p[0]) > 200
        ):
            raise ValueError
    except ValueError:
        # Re-centre both cameras on an uncertain or partly occluded grip.
        arms.approach([[-175, -176, 164, 0, 0, 0], [175, -176, 164, 0, 0, 0]], 22)
        p, yaw, width = locate(arms.obs, True, not door)
    print("RGB bar", p, yaw, width, flush=True)
    if abs(yaw) > 25 or not 55 < p[2] < 265 or abs(p[0]) > 200:
        raise ValueError("outside reach")
    if door:
        pivot, direction = hinge(arms.obs, p, yaw)
    half = np.clip(width * 0.29, 58, 98)
    single = width < 156
    active = int(p[0] > 0)
    if single and door:
        raise ValueError("short swing bar")

    def pose(d, angle=0.0):
        center = p[:2] if not door else pivot + rotate(angle) @ (p[:2] - pivot)
        rv = rotate(yaw + angle)
        wrist = yaw + angle * 0.53 if door else yaw * np.clip((330 - d) / 135, 0, 1)
        if single:
            poses = [[-255, -196, 182, 0, 0, 0], [255, -196, 182, 0, 0, 0]]
            poses[active] = [*(center + rv @ [0, -d]), p[2], 90, 0, wrist]
            return poses
        return [[*(center + rv @ [a * half, -d]), p[2], 90, 0, wrist] for a in [-1, 1]]

    arms.approach(pose(114))
    arms.width(55)
    arms.move(pose(-2 if width < 55 else 3), 16)
    arms.wait(4)
    arms.width(([-14, 55] if active == 0 else [55, -14]) if single else -14)
    arms.wait(5)
    arms.report()
    if (
        max(
            arms.obs["state"][k + "_gripper_width_m"]
            for k in (
                ("left", "right")[active : active + 1] if single else ("left", "right")
            )
        )
        < 0.003
    ):
        arms.width(53)
        arms.move(pose(-8), 7)
        arms.width(([-14, 55] if active == 0 else [55, -14]) if single else -14)
        arms.wait(5)
    last = 0
    for d in np.arange(3, 46, 3) if door else np.arange(22, 405, 18):
        try:
            goal = pose(3, d * direction) if door else pose(d)
            arms.move(goal, 6 if door or single else 4)
        except ValueError:
            break
        last = d
        widths = [
            arms.obs["state"][k + "_gripper_width_m"] * 1000 for k in ("left", "right")
        ]
        if (widths[active] if single else max(widths)) < 3:
            break
        from sky_calibration import tcp_xyz

        tips = np.array(
            [tcp_xyz(arms.obs["state"][k + "_ee_pose"]) for k in ("left", "right")]
        )
        error = np.linalg.norm(np.array(goal)[:, :3] - tips, axis=1)
        if error.max() > 8:
            break
    arms.wait(5)
    arms.report()
    arms.width(56)
    try:
        arms.move(pose(58, last * direction) if door else pose(last + 50), 12)
    except ValueError:
        pass
    arms.wait(10)
    arms.report()


def knob(obs, uv):
    # Re-observed compact pull. Triangulate its centre and fit the panel slope.
    eye, v = ray(calibration(), *uv.mean(0))
    samples = []
    for i, k in enumerate(("left", "right")):
        try:
            point = compact(obs["vision"]["cam_" + k + "_wrist"], i + 1)
            bar = np.array([point, point])
        except ValueError:
            continue
        if bar[1, 0] - bar[0, 0] > 100:
            continue
        q, u = ray(wrist_calibration(obs["state"][k + "_ee_pose"]), *bar.mean(0))
        a, c = np.linalg.lstsq(np.stack([v, -u], 1), q - eye, rcond=None)[0]
        if np.linalg.norm(eye + v * a - q - u * c) < 14:
            samples.append(0.5 * (eye + v * a + q + u * c))
    if not samples:
        raise ValueError("knob uncertain")
    f = obs["vision"]["cam_head"].astype(float).mean(2)
    y, x = np.where(abs(f[39:220, 148:492] - f[37:218, 148:492]) > 9)
    if len(x) < 50:
        raise ValueError("panel uncertain")
    m = max(
        np.linspace(-0.30, 0.30, 101),
        key=lambda a: np.bincount(np.rint(y - a * (x - 172) + 80).astype(int)).max(),
    )
    return np.mean(samples, 0), np.degrees(np.arctan(-m / 0.68)), 30


def compact(im, view):
    """A small knob has a contrasting surround in all four directions."""
    l, r, t, b, h = [
        (247, 393, 80, 146, 13),
        (385, 616, 35, 150, 24),
        (24, 255, 35, 150, 24),
    ][view]
    f = im[:180].astype(float)
    mid = f[t:b, l:r]
    contrast = []
    for x, y in [(h, 0), (-h, 0), (0, h), (0, -h)]:
        contrast.append(np.max(abs(mid - f[t + y : b + y, l + x : r + x]), axis=2))
    energy = np.min(contrast, axis=0)
    # Require positive support in a neighbourhood so a single edge is rejected.
    radius = 2 if view == 0 else 4
    smooth = (
        sum(
            np.roll(np.roll(energy, i, 0), j, 1)
            for i in (-radius, 0, radius)
            for j in (-radius, 0, radius)
        )
        / 9
    )
    a, c = np.unravel_index(np.argmax(smooth), smooth.shape)
    if smooth[a, c] < 10:
        raise ValueError("insufficient local contrast")
    v, u = np.where(energy > max(7, smooth[a, c] * 0.24))
    ok = (abs(v - a) < h) & (abs(u - c) < h)
    return np.array([np.median(u[ok]) + l + 0.5, np.median(v[ok]) + t + 0.5])
