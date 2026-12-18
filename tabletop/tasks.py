"""Operator-only catalogue. The policy receives a language goal, never a layout."""

import os
from pathlib import Path

from catalog import Choice

ROOT = Path(os.environ.get("RUA_ASSETS", "tabletop/private")).expanduser().resolve()
SPECIAL = {
    "x5_drawer": ("双臂拉抽屉", "夹住把手，拉开抽屉后松开退回", 64),
    "x5_door": ("双臂开柜门", "观察铰链，抓住横把手拉开柜门并松开", 4),
    "x5_shirt": ("NeDO 折上衣", "依次内折左侧、右侧，双手将下摆折到领口", 5),
}
OPTIONS = {
    key: {str(i): list(range(n)) for i in range(10 if key == "x5_shirt" else 3)}
    for key, (_, _, n) in SPECIAL.items()
}


def get_choice(task, seed=0, number=0):
    if (
        type(seed) is not int
        or type(number) is not int
        or number not in OPTIONS.get(task, {}).get(str(seed), ())
    ):
        raise ValueError("unknown tabletop layout or seed")
    return Choice(task, seed, number)
