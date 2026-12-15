"""Only the ten recorded tasks are selectable, at seed 0 and layout 0."""

import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SUITE = json.loads((ROOT / "suite.json").read_text())
INDEX = {name: {"0": [0]} for name in SUITE}


@dataclass(frozen=True)
class Choice:
    task: str
    seed: int = 0
    number: int = 0

    @property
    def path(self):
        return f"{self.seed}/{self.task}_{self.number}.json"
