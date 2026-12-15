"""Validate each historical controller independently against the recorded step trace."""

import json
import sys

from catalog import ROOT, SUITE
from report import read_task


def check(task):
    sys.path.insert(0, str(ROOT / "profiles" / SUITE[task]["version"]))
    import sky_lab
    from sky_motion import SkyPlan

    record, rows = read_task(task)
    state = json.loads((ROOT / "reference" / task / "initial.json").read_text())
    plan = SkyPlan(state)
    steps = 0
    limit = record["final"]["step_limit"]
    final_move = max(int(r["turn"]) for r in rows if r["rtt_ms"])
    for row in rows:
        if not row["request"]:
            continue
        if steps == limit:
            accepted = False
        else:
            try:
                path = plan.plan(json.loads(row["request"]))
                # take_action stops at the first terminal native step, even
                # mid-way through the last command. IK alone cannot score it.
                end = min(limit, steps + len(path))
                if record["final"]["success"] and int(row["turn"]) == final_move:
                    terminal = record["final"]["steps"]
                    if not steps < terminal <= end:
                        raise RuntimeError(
                            f"{task}: terminal step outside final trajectory"
                        )
                    end = terminal
                steps = end
                accepted = True
            except ValueError:
                accepted = False
        if accepted != bool(row["rtt_ms"]) or steps != int(row["steps"]):
            raise ValueError(
                f"{task} turn {row['turn']} expected {row['steps']}, got {steps}, accepted={accepted}"
            )
    if steps != record["final"]["steps"]:
        raise ValueError(task)
    print(task, SUITE[task]["version"], steps, "steps OK", sky_lab.Display.__name__)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        check(sys.argv[1])
    else:
        import subprocess

        for task in SUITE:
            subprocess.run([sys.executable, __file__, task], check=True)
