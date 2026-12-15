"""Replay the original post-vision messages, retaining rejected requests."""

import csv
import json
import uuid

from catalog import ROOT, SUITE
from sky_link import Trial


def replay(task):
    src = ROOT / "reference" / task
    run = "replay-" + task + "-" + uuid.uuid4().hex[:10]
    print("Starting", run, flush=True)
    trial = Trial(run, task, 0)
    changed = []
    try:
        with (src / "turns.csv").open() as f:
            for row in csv.DictReader(f):
                if not row["request"]:
                    continue
                try:
                    trial.move(json.loads(row["request"]))
                    accepted = True
                except ValueError:
                    accepted = False
                if accepted != bool(row["rtt_ms"]):
                    changed.append(int(row["turn"]))
    finally:
        trial.finish()
    final = json.loads((trial.root / "evaluation.jsonl").read_text().splitlines()[-1])
    if final["event"] != "final" or not final["valid"]:
        raise RuntimeError("Invalid episode")
    from viewer import render

    render(trial.root, final)
    print(task, final, flush=True)
    expected = json.loads((src / "result.json").read_text())["final"]
    differences = {
        k: {"reference": expected[k], "observed": final[k]}
        for k in ("valid", "success", "score", "steps", "step_limit", "reason")
        if expected[k] != final[k]
    }
    if changed:
        differences["changed_acceptance_at"] = changed
    comparison = {
        "task": task,
        "matches_reference": not differences,
        "differences": differences,
        "final": final,
    }
    (trial.root / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    return comparison


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["all", *SUITE])
    arg = parser.parse_args().task
    results = {}
    for task in SUITE if arg == "all" else [arg]:
        results[task] = replay(task)
    print(json.dumps(results, indent=2))
    if not all(r["matches_reference"] for r in results.values()):
        raise SystemExit("Replay diverged. See comparison.json in each run folder.")
