"""X5 demonstration policy. Inputs are the goal, synchronized RGB and proprioception."""

import numpy as np

from native_rua import RobotPlan
from sky_calibration import calibration, tcp_xyz


class Arms:
    def __init__(self, request):
        self.request = request
        self.obs = request({})
        self.plan = RobotPlan(self.obs["state"])
        self.q = self.plan.target()
        self.cart = None

    def send(self, path):
        for i in range(0, len(path), 8):
            self.obs = self.request(
                {"path": np.array(path[i : i + 8]).reshape(-1, 14).round(6).tolist()}
            )
        self.q = path[-1].copy()

    def wait(self, n):
        self.obs = self.request({"wait": n})

    def report(self):
        s = self.obs["state"]
        print(
            "TCP",
            np.array([tcp_xyz(s[k + "_ee_pose"]) for k in ["left", "right"]])
            .round(1)
            .tolist(),
            "gaps",
            [round(s[k + "_gripper_width_m"] * 1000, 2) for k in ["left", "right"]],
            flush=True,
        )

    def solve(self, poses, seed):
        q = seed.copy()
        for i, p in enumerate(poses):
            try:
                q[i, :6] = self.plan.ik.solve(i, p, q[i, :6])
            except ValueError:
                raise ValueError((i, p))
        return q

    def approach(self, poses, n=28):
        poses = np.array(poses, dtype=float)
        seed = self.q.copy()
        if poses[0, 4] > 45:
            seed[:, :6] = [0, 1.7, 2, -1.87, 0, 0]
        goal = self.solve(poses, seed)
        self.joints(goal, n)
        self.cart = poses

    def joints(self, goal, n):
        n = max(n, int(np.ceil(np.max(abs(goal[:, :6] - self.q[:, :6])) * 8)))
        self.send(
            [
                self.q + (goal - self.q) * u * u * (3 - 2 * u)
                for u in np.linspace(0, 1, n + 1)[1:]
            ]
        )

    def move(self, poses, n=10, arc=0, opening=None):
        poses = np.asarray(poses, dtype=float)
        path = []
        q = self.q
        for u in np.linspace(0, 1, n + 1)[1:]:
            v = u * u * (3 - 2 * u)
            p = self.cart + (poses - self.cart) * v
            p[:, 2] += arc * 4 * v * (1 - v)
            q = self.solve(p, q)
            if opening is not None:
                q[:, 6] = self.q[:, 6] * (1 - v) + v * (opening + 20) / 108
            path.append(q)
        if np.max(abs(np.diff(np.array([self.q] + path)[:, :, :6], axis=0))) > 0.198:
            return self.move(poses, n * 2, arc, opening) if n < 100 else self._failed()
        self.send(path)
        self.cart = poses.copy()

    def _failed(self):
        raise ValueError("discontinuous trajectory")

    def width(self, width, n=8):
        q = self.q.copy()
        q[:, 6] = np.clip((np.array(width) + 20) / 108, 0, 1)
        self.joints(q, n)


def drawer(arms):
    from .handle import operate

    operate(arms)


def door(arms):
    from .handle import operate

    operate(arms, door=True)


def band(y, mask):
    values = y[mask]
    if not values.size:
        raise ValueError("garment edge is occluded")
    return values


def contour(obs):
    r, g, b = obs["vision"]["cam_head"].astype(float).transpose(2, 0, 1)
    yellow = (r > 160) & (g > 120) & (b < 100) & (g > 1.8 * b)
    blue = (b > 102) & (g > 95) & (r < 0.48 * g)
    green = (g > 95) & (r < 0.58 * g) & (b < 0.65 * g)
    pink = (r > 130) & (g < 0.5 * r) & (b > 0.52 * r)
    v, u = np.where(yellow | blue | green | pink)
    if len(u) < 220:
        raise ValueError("garment outline missing")
    dy = (v + 0.5 - 240) / calibration()["K"][1][1]
    depth = 540 / (np.sqrt(0.75) + 0.5 * dy)
    x = (u + 0.5 - 320) * depth / calibration()["K"][0][0]
    y = -410 + (0.5 - dy * np.sqrt(0.75)) * depth
    return x, y


def spread(arms, x, y):
    # If the torso is narrow, separate two visible edges first. Avoid lifting
    # high enough to suspend the entire garment by one corner.
    left, right = np.percentile(x, [4, 96])
    xs = [left + 0.23 * (right - left), left + 0.77 * (right - left)]
    ys = []
    for i, u in enumerate(xs):
        region = band(y, abs(x - u) < 17)
        ys.append(
            np.clip(
                np.percentile(region, 94 if i == 0 else 6) + (-23 if i == 0 else 4),
                -293,
                -40,
            )
        )
    if not (90 < xs[1] - xs[0] < 232 and ys[0] - ys[1] > 14):
        return

    def grip(h, dist=0.0):
        return [
            [x0, np.clip(y0 + sgn * dist, -305, -25), h, 0, 77, -90 * sgn]
            for x0, y0, sgn in zip(xs, ys, [1, -1])
        ]

    arms.approach(grip(100))
    arms.width(34)
    arms.move(grip(23), 14)
    arms.width(4.5, 12)
    arms.move(grip(55), 10)
    dist = np.clip((214 - (ys[0] - ys[1])) / 2, 22, 73)
    arms.move(grip(40, dist), 19, arc=26)
    arms.width(20, 8)
    arms.move(grip(104, dist), 14)
    arms.width(53)
    arms.move([[a, -180, 145, 0, 77, b] for a, b in [(-243, -90), (243, 90)]], 19)
    arms.wait(15)
    print("RGB spread", xs, ys, dist, flush=True)


def shirt(arms):
    x, y = contour(arms.obs)
    l, r = np.percentile(x, [1, 99])
    mid = y[(x > l + 0.1 * (r - l)) & (x < l + 0.51 * (r - l))]
    if np.ptp(np.percentile(mid, [3, 97])) < 158:
        spread(arms, x, y)
        x, y = contour(arms.obs)
    hem, collar = np.percentile(x, [0.3, 99.7])
    length = collar - hem
    mid = y[(x > hem + 0.1 * length) & (x < hem + 0.45 * length)]
    lo, hi = np.percentile(mid, [1, 99])
    center = (lo + hi) / 2
    samples = np.linspace(hem + 0.12 * length, hem + 0.5 * length, 11)
    centers = [
        np.mean(np.percentile(band(y, abs(x - k) < 7), [4, 96])) for k in samples
    ]
    slope = np.clip(np.polyfit(samples, centers, 1)[0], -0.32, 0.32)
    if abs(slope) < 0.035:
        slope = 0.0
    print("RGB", hem, collar, lo, hi, slope)
    if length < 155 or length > 420:
        raise ValueError("no reliable torso axis")

    def edge(x0, side):
        return np.percentile(band(y, abs(x - x0) < 9), 98 if side > 0 else 2)

    def side(sign):
        xx = [hem + 0.09 * length, hem + 0.75 * length]
        yy = np.clip(
            [edge(xx[0], sign) - sign * 15, edge(xx[1], sign) - sign * 19], -311, -10
        )

        def pos(z, amount=0):
            return [
                [
                    a,
                    b
                    + amount * (center + slope * (a - samples.mean()) - b - sign * 10),
                    z,
                    0,
                    77,
                    (-90 if i == 0 else 90),
                ]
                for i, (a, b) in enumerate(zip(xx, yy))
            ]

        print("side", pos(13))
        if arms.cart is None:
            arms.approach(pos(92))
        else:
            arms.move(pos(92), 23)
        arms.width(38, 9)
        arms.move(pos(14.0), 12)
        arms.wait(3)
        arms.report()
        arms.width(1.5, 14)
        arms.wait(3)
        arms.report()
        arms.move(pos(42), 8)
        arms.wait(3)
        arms.report()
        arms.move(pos(39, 1), 24, arc=50)
        arms.width(23, 9)
        withdraw = np.array(pos(88, 1))
        withdraw[:, 0] += [-13, 13]
        arms.move(withdraw, 14)
        arms.width(48, 8)
        arms.move(pos(115, 1), 9)
        arms.wait(8)
        arms.move([[a, -180, 145, 0, 77, b] for a, b in [(-243, -90), (243, 90)]], 22)

    side(1)
    x, y = contour(arms.obs)
    side(-1)
    fold_hem(arms, *contour(arms.obs), length)


def fold_hem(arms, x, y, length):
    hem, collar = np.percentile(x, [0.5, 99.5])
    near = band(y, (x > hem + 10) & (x < hem + 0.28 * length))
    low, high = np.percentile(near, [3, 97])
    c = np.clip((high + low) / 2 - 7, -212, -119)
    half = np.clip(0.22 * (high - low), 25, 28)
    start = np.clip(hem + 29, -181, 5)
    end = min(collar - 20, 109)
    print("hem", start, end, c, half)

    end_y = np.median(band(y, (x > collar - 0.27 * length) & (x < collar - 12))) - 14

    def hem_pose(x0, z):
        # Resolve the alignment along the newly observed strip after both folds.
        cy = c if x0 == start else c + np.clip(end_y - c, -29, 29)
        return [[x0 - 6, cy + half, z, 0, 68, -100], [x0 + 6, cy - half, z, 0, 70, 70]]

    arms.move(hem_pose(start, 76), 40)
    arms.width(32, 10)
    arms.move(hem_pose(start, 14.0), 15)
    arms.wait(3)
    arms.report()
    arms.width(1.3, 17)
    arms.wait(3)
    arms.report()
    arms.move(hem_pose(start, 50), 10)
    arms.report()
    midway = (np.array(hem_pose(start, 0)) + np.array(hem_pose(end, 0))) / 2
    midway[:, 2] = min(147, 0.46 * (end - start) + 37)
    lift = np.array(hem_pose(start, 111))
    lift[:, 0] += 15
    arms.move(lift, 10)
    arms.move(midway, 12, arc=7)
    arms.move(hem_pose(end, 56), 15, arc=15)
    arms.report()
    release = np.array(hem_pose(end, 56))
    release[:, :2] += [[1, 6], [1, -6]]
    arms.move(release, 10, opening=13)
    arms.wait(4)
    release[:, :3] += [[-5, 7, 20], [4, -7, 20]]
    arms.move(release, 11, opening=25)
    release[:, :3] += [[-28, 11, 40], [4, -11, 40]]
    arms.move(release, 13, opening=46)
    arms.wait(8)
    arms.report()
    arms.move([[-24, -106, 141, 0, 74, -95], [202, -220, 145, 0, 75, 78]], 25)
    arms.wait(70)
