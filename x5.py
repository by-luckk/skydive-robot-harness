"""Dual X5 motion and the narrow RGB + proprioception boundary used by RUA."""

import math
from dataclasses import dataclass

import mujoco as mj
import numpy as np

from catalog import INDEX, Choice
from twin import AXES, SIDES, parse
from x5_scene import DT, Z0


@dataclass(frozen=True)
class Ready:
    arm: int
    key = "READY"
    level = 0

    def __str__(self):
        return SIDES[self.arm] + ":READY"


def commands(line):
    """Only relative motion and fixed, object-independent joint gestures."""
    if not isinstance(line, str) or len(line) > 256:
        raise ValueError("动作格式有误")
    arm = None
    actions = []
    for token in line.upper().split():
        if token in SIDES:
            arm = SIDES.index(token)
        elif arm is None:
            raise ValueError("先指定 L 或 R")
        elif token == "READY":
            actions.append(Ready(arm))
        else:
            actions.extend(parse(SIDES[arm] + " " + token))
    if not 1 <= len(actions) <= 48:
        raise ValueError("每次限 1–48 个动作")
    return actions


def orientation(angles):
    r, p, y = angles
    q = np.empty(4)
    matrix = np.empty(9)
    mj.mju_euler2Quat(q, np.radians([90 + y, p, r]), "zyx")
    mj.mju_quat2Mat(matrix, q)
    return matrix.reshape(3, 3)


def get_choice(task, seed=0, number=0):
    choice = Choice(task, seed, number)
    if number not in INDEX.get(task, {}).get(str(seed), ()):
        raise ValueError("未知场景")
    return choice


class X5:
    dt = DT
    # Retain compatibility with the timer. No reward or phase transition is computed.
    phase = 0

    def solve(self, i, pose, seed):
        m, d = self.m, self.ik
        idx = slice(8 * i, 8 * i + 6)
        target = pose[:3] * 0.001 + [0, 0, Z0]
        goal = orientation(pose[3:])
        q = d.qpos[idx]
        q[:] = seed
        jac = np.zeros((6, m.nv))
        dq, angular = np.empty(4), np.empty(3)
        for _ in range(60):
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            # The site is fixed on link6 along the gripper's local X.
            bid = self.links[i]
            rot = d.xmat[bid].reshape(3, 3)
            pos = d.xpos[bid] + rot[:, 0] * 0.145
            dist = target - pos
            mj.mju_mat2Quat(dq, (goal @ rot.T).ravel())
            mj.mju_quat2Vel(angular, dq, 1.0)
            if np.linalg.norm(dist) < 0.000025 and np.linalg.norm(angular) < 0.0001:
                return q.copy()
            mj.mj_jac(m, d, jac[:3], jac[3:], pos, bid)
            j = jac[:, idx]
            update = j.T @ np.linalg.solve(
                j @ j.T + np.eye(6) * 0.000045, np.r_[dist, angular]
            )
            low, high = m.jnt_range[idx].T
            q[:] = np.clip(
                q + update / max(1, np.max(abs(update)) / 0.16),
                low + 0.0005,
                high - 0.0005,
            )
        raise ValueError("当前姿态不可达，可先用 READY 进入下抓姿态")

    def start(self, action, fast=True):
        if self.current:
            raise ValueError("执行中")
        i, k = action.arm, action.key
        j = slice(i * 8, i * 8 + 6)
        target = self.pose[i].copy()
        seed = self.d.ctrl[j].copy()
        path = [seed]
        if k in ("F", "G"):
            self.d.ctrl[i * 8 + 6 : i * 8 + 8] = -0.010 if k == "F" else 0.044
            duration = 0.0
            settle = 0.32 if fast else 0.46
        elif k == "READY":
            target = np.array([(-235.0, 235.0)[i], -150.0, 180.0, 0.0, 90.0, 0.0])
            goal = self.solve(i, target, [0, 1.7, 2.0, -1.87, 0, 0])
            path.append(goal)
            duration = 1.1 if fast else 1.7
            settle = 0.18
        else:
            axis, sign = AXES[k]
            target[axis] += sign * action.amount
            if (
                target[2] < 10
                or target[2] > 750
                or abs(target[0]) > 850
                or abs(target[1]) > 750
            ):
                raise ValueError("超出操作范围")
            count = math.ceil(action.amount / (8 if axis < 3 else 3))
            for a in np.linspace(1 / count, 1, count):
                path.append(
                    self.solve(i, self.pose[i] * (1 - a) + target * a, path[-1])
                )
            speed = 420 if axis < 3 else 100
            duration = max(0.14, 1.55 * action.amount / speed) * (1 if fast else 1.65)
            settle = 0.16 if fast else 0.24
        path = np.array(path)
        if len(path) > 1:
            duration = max(
                duration,
                1.55 * (len(path) - 1) * np.max(np.abs(np.diff(path, axis=0))) / 5.0,
            )
        self.pose[i] = target
        self.current = action
        self.tick = 0
        n = math.ceil(duration / DT)
        self.motion = (j, path, n, n + math.ceil(settle / DT))
