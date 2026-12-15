"""Task-independent Cartesian actions for the native X5 worker. No scene queries."""

import math
from dataclasses import dataclass

import numpy as np

from native_rua import RobotPlan
from x5 import X5, commands
from x5_scene import DT


@dataclass(frozen=True)
class Target:
    arm: int
    key: str
    dest: tuple


class Servo(X5):
    def start(self, action, fast=True, preview=False):
        if not isinstance(action, Target):
            return X5.start(self, action, fast)
        if self.current:
            raise ValueError("执行中")
        i = action.arm
        j = slice(8 * i, 8 * i + 6)
        pose = np.array(action.dest)
        if not (10 <= pose[2] <= 750 and abs(pose[0]) <= 850 and abs(pose[1]) <= 750):
            raise ValueError("超出操作范围")
        delta = pose - self.pose[i]
        length = np.linalg.norm(delta[:3])
        angle = np.linalg.norm(delta[3:])
        count = max(1, math.ceil(max(length / 8, angle / 3)))
        path = [self.d.ctrl[j].copy()]
        if action.key in ("VIEW", "HOME"):
            # Keep an empty gripper clear while changing the viewpoint.
            if self.pose[i, 2] < 120:
                start = self.pose[i].copy()
                for z in np.linspace(start[2], 120, 16)[1:]:
                    start[2] = z
                    path.append(self.solve(i, start, path[-1]))
            goal = (
                np.zeros(6)
                if action.key == "HOME"
                else self.solve(i, pose, [0, 1.7, 2.0, -1.87, 0, 0])
            )
            path.extend(np.linspace(path[-1], goal, 32)[1:])
            count = 0
        for alpha in np.linspace(1 / max(1, count), 1, count):
            path.append(self.solve(i, self.pose[i] + alpha * delta, path[-1]))
        if preview:
            return True
        count = len(path) - 1
        path = np.array(path)
        # The empty-hand transfers interpolate joints, not a Cartesian path.
        free = action.key in ("VIEW", "HOME")
        duration = max(
            0.98 if free else 0.14,
            0 if free else 1.55 * length / (690 if action.key == "CLEAR" else 520),
            0 if free else 1.55 * angle / 145,
            1.55 * count * np.max(abs(np.diff(path, axis=0))) / 5,
        )
        n = math.ceil(duration / DT)
        self.pose[i] = pose
        self.current = action
        self.tick = 0
        self.motion = (j, path, n, n + math.ceil(0.16 / DT))


class SkyPlan(RobotPlan):
    def __init__(self, state):
        super().__init__(state)
        self.home = self.ik.pose.copy()
        self.ik.start = Servo.start.__get__(self.ik)

    def plan(self, msg):
        if not msg or set(msg) == {"wait"}:
            return super().plan(msg)
        if set(msg) != {"action"} or not isinstance(msg["action"], str):
            raise ValueError
        w = msg["action"].upper().split()
        if len(w) < 2 or w[0] not in ("L", "R"):
            raise ValueError
        i = "LR".index(w[0])
        k = w[1]
        values = [float(a) for a in w[2:]]
        if not all(math.isfinite(a) and abs(a) < 1000 for a in values):
            raise ValueError
        goal = self.ik.pose[i].copy()
        if k in ("G", "F", "READY") and not values:
            return self.motions(commands(msg["action"]))
        if k in ("VIEW", "HOME") and not values:
            if self.ik.d.ctrl[i * 8 + 6] < 0:
                raise ValueError
            goal = (
                self.home[i] if k == "HOME" else [(-278, 278)[i], -325, 198, 0, 90, 0]
            )
        elif np.allclose(goal, self.home[i]):
            raise ValueError
        elif k == "WIDTH" and len(values) == 1 and 0 <= values[0] <= 88:
            self.ik.d.ctrl[8 * i + 6 : 8 * i + 8] = values[0] * 0.0005
            return [self.target()] * 8
        elif (
            k == "POSE"
            and len(values) == 5
            and 0 <= values[3] <= 110
            and abs(values[4]) <= 160
        ):
            goal[:3] = values[:3]
            goal[4:] = values[3:]
        elif k == "SLIDE" and len(values) == 3 and abs(values[2]) <= 160:
            goal[:2] = values[:2]
            goal[5] = values[2]
        elif k == "SWEEP" and len(values) == 5:
            # Four robot-only waypoints, preserving the chosen jaw spacing.
            a, b, x, y, z = values
            if not 15 <= z <= 180:
                raise ValueError
            path = [
                Target(i, "CLEAR", (a, b, z + 44, 0, 90, 90)),
                Target(i, "Z", (a, b, z, 0, 90, 90)),
                Target(i, k, (x, y, z, 0, 90, 90)),
                Target(i, "Z", (x, y, z + 44, 0, 90, 90)),
            ]
            return self.motions(path)
        elif k in ("PICK", "DROP") and len(values) == 2:
            low, high = values
            if not 10 <= low < high <= 450 or goal[2] < low:
                raise ValueError
            goal[2] = low
            approach = Target(i, "Z", tuple(goal))
            finger = commands(w[0] + (" F" if k == "PICK" else " G"))[0]
            goal[2] = high
            return self.motions([approach, finger, Target(i, "Z", tuple(goal))])
        elif k == "TAP" and len(values) == 3:
            # Repeated, purely geometric down-up cycles, no contact or task feedback.
            low, high, times = values
            if not (
                10 <= low < high <= 250
                and 1 <= times <= 9
                and times.is_integer()
                and goal[2] >= low
            ):
                raise ValueError
            path = []
            for _ in range(int(times)):
                for h in (low, high):
                    goal[2] = h
                    path.append(Target(i, "Z", tuple(goal)))
            return self.motions(path)
        elif k == "XY" and len(values) == 2:
            goal[:2] = values
        elif k == "Z" and len(values) == 1:
            goal[2] = values[0]
        elif k == "D" and len(values) == 3:
            goal[:3] += values
        elif k == "TURN" and len(values) == 1 and abs(values[0]) <= 160:
            goal[5] = values[0]
        elif k == "TILT" and len(values) == 1 and 0 <= values[0] <= 110:
            goal[4] = values[0]
        else:
            raise ValueError
        targets = self.motions([Target(i, k, tuple(goal))])
        return targets
