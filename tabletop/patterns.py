"""Private asset and gravity initialization. All distances in metres."""

import numpy as np


def cut(root, index):
    # All variants keep welded seams and front/back panels. The rest shape
    # changes BEFORE creating the NeDO elastic model.
    src = root / "shirts/mesh" / ("independent-cut" if index == 1 else "") / "shirt.npz"
    mesh = np.load(src)
    v = mesh["vertices"]
    x, y, z = v.T
    t = (y - y.min()) / np.ptp(y)
    if index == 2:  # wider crop top with flared cuffs
        x = x * (1.07 + 0.08 * t)
        y = y * 0.84
    if index == 3:  # fitted longer tee with a flared hem
        x = x * (0.98 - 0.16 * np.sin(np.pi * t) ** 2 + 0.09 * (1 - t) ** 5)
        y = y * 1.07
    if index == 4:  # elbow-length, dropped sleeves with a narrower torso
        sleeve = np.clip((abs(x) - 0.235) / 0.165, 0, 1)
        y = y * 0.94 - 0.12 * sleeve
        x = x * 0.89 + np.sign(x) * 0.112 * sleeve
    rgb = [
        "1 .72 .06 1",
        "1 .72 .06 1",
        ".06 .73 .89 1",
        ".92 .19 .64 1",
        ".23 .81 .31 1",
    ][index]
    return (
        np.column_stack((y * 0.46, -x * 0.46, z - z.min() + 0.003)),
        mesh["faces"].astype(int),
        rgb,
    )


def release(rest, seed, number):
    p = rest.copy()
    if seed == 0:
        p[:, 1] -= 0.155
        return p, 45
    rng = np.random.default_rng(47111 + number * 23 + seed * 337)
    yaw = rng.uniform(3, 8) * (-1 if number % 2 else 1)
    if seed >= 2:
        # Bend an unsupported sheet into a hanging, gently curved U then let
        # gravity form the pile. Arc length is preserved along the bend.
        sign = rng.choice([-1, 1])
        off = rng.uniform(-0.035, 0.035)
        angle = rng.uniform(1.17, 1.5)
        radius = rng.uniform(0.022, 0.041)
        s = p[:, 1] - off
        turn = np.clip(s / radius, -angle, angle)
        remain = s - radius * turn
        z = p[:, 2] - 0.0045
        p[:, 1] = (
            off
            + radius * np.sin(turn)
            + remain * np.cos(turn)
            - sign * z * np.sin(turn)
        )
        p[:, 2] = sign * (
            radius * (1 - np.cos(turn)) + remain * np.sin(turn)
        ) + z * np.cos(turn)
        lean = rng.uniform(-0.5, 0.5)
        p[:, 1:] = p[:, 1:] @ rotate(lean).T
        p[:, [0, 2]] = p[:, [0, 2]] @ rotate(rng.uniform(-0.18, 0.18)).T
        p[:, 2] += rng.uniform(0.065, 0.155) - p[:, 2].min()
        yaw = rng.uniform(-20, 20)
    p[:, :2] = p[:, :2] @ rotate(np.deg2rad(yaw)).T
    p[:, :2] += [rng.uniform(-0.022, 0.022), rng.uniform(-0.165, -0.138)]
    return p, 340 if seed >= 2 else 55


def rotate(t):
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
