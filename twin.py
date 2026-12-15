"""Relative X5 command parser from RUA."""

import re
from dataclasses import dataclass

SIDES = ("L", "R")
AXES = {
    "W": (1, 1),
    "S": (1, -1),
    "A": (0, -1),
    "D": (0, 1),
    "Q": (2, 1),
    "E": (2, -1),
    "T": (3, 1),
    "Y": (3, -1),
    "U": (4, 1),
    "I": (4, -1),
    "O": (5, 1),
    "P": (5, -1),
}
DEG = (1, 5, 10, 15, 30, 45, 60, 90)


@dataclass(frozen=True)
class Action:
    arm: int
    key: str
    level: int = 1
    fine: bool = False

    @property
    def amount(self):
        if self.key in "FG":
            return 0
        if AXES[self.key][0] >= 3:
            return DEG[self.level - 1]
        return self.level * (1 if self.fine else 20)

    def __str__(self):
        suffix = (
            "" if self.key in "FG" else ("." if self.fine else "") + str(self.level)
        )
        return SIDES[self.arm] + ":" + self.key + suffix


def expand(arm, key, level=1, fine=False):
    """A grasp gesture is a relative vertical round trip, using ordinary actions."""
    if key in ("PICK", "DROP"):
        return [
            Action(arm, "E", level, fine),
            Action(arm, "F" if key == "PICK" else "G"),
            Action(arm, "Q", level, fine),
        ]
    if key in ("F", "G"):
        return [Action(arm, key)]
    return [Action(arm, key, level, fine and key in "WSADQE")]


def parse(line):
    result = []
    arm = None
    for part in line.upper().split():
        if part in SIDES:
            arm = SIDES.index(part)
            continue
        if arm is None:
            raise ValueError("先指定 L 或 R")
        if part in ("G", "F"):
            result.append(Action(arm, part))
            continue
        m = re.fullmatch("(PICK|DROP|[WSADQETYUIOP])([.]?)([1-8])", part)
        if not m:
            raise ValueError("无法识别 " + part)
        key, dot, n = m.groups()
        if dot and key in AXES and AXES[key][0] >= 3:
            raise ValueError("角度无需小数点")
        result.extend(expand(arm, key, int(n), bool(dot)))
    if not 1 <= len(result) <= 48:
        raise ValueError("展开后每次须提交 1–48 个动作")
    return result
