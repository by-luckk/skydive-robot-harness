"""Post-episode report. This is only run by the operator, never by the policy."""

import csv
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent / "results/sky-isaac"


def records(f):
    return [json.loads(l) for l in f.read_text().splitlines() if l]


def summarize(run):
    folder = ROOT / run
    events = records(folder / "events.jsonl")
    ev = records(folder / "evaluation.jsonl")

    def first(key):
        return next(r for r in events if r["event"] == key)

    request = folder / "request.json"
    t0 = (
        json.loads(request.read_text())["request_ms"]
        if request.exists()
        else first("present")["ms"]
    )
    end = first("end")
    assert (
        ev[-1]["event"] == "final" and ev[-1]["valid"] and end["reason"] != "disconnect"
    )
    assert "Isaac" in ev[1]["renderer"]
    final = ev[-1]
    rows = []
    ready = t0
    for e in events:
        key = e["event"]
        if key == "ready":
            if rows:
                rows[-1]["response_ms"] = e["ms"] - rows[-1]["submit_ms"]
                rows[-1]["observation"] = e["detail"]
            ready = max(t0, e["ms"])
        if key == "submit":
            rows.append(
                {
                    "turn": e["count"],
                    "cmd": e["cmd"],
                    "submit_ms": e["ms"],
                    "from_start_ms": e["ms"] - t0,
                    "wait_to_submit_ms": e["ms"] - ready,
                    "response_ms": None,
                    "observation": "",
                    "request": "",
                    "rtt_ms": None,
                    "steps": None,
                }
            )
        if key == "send" and rows:
            row = rows[-1]
            row["request"] = json.dumps(e["msg"])
            row["steps"] = ev[e["n"] + 2]["steps"]
        if key == "recv" and rows:
            rows[-1]["rtt_ms"] = e["rtt_ms"]
    assert 1 <= len(rows) <= 50
    write_csv(folder / "turns.csv", rows)
    stats = {
        "run": run,
        "task": ev[0]["task"],
        "seed": ev[0]["seed"],
        "layout": ev[0]["layout"],
        "success": final["success"],
        "score": final["score"],
        "steps": final["steps"],
        "limit": final["step_limit"],
        "reason": final["reason"],
        "exit": end["reason"],
        "submits": len(rows),
        "rejected": sum(r["event"] == "rejected" for r in ev),
        "elapsed_s": round((end["ms"] - t0) / 1000, 3),
        "clock": "request" if request.exists() else "present",
        "first_s": round(rows[0]["from_start_ms"] / 1000, 3),
        "median_next_s": median([r["wait_to_submit_ms"] for r in rows[1:]] or [0])
        / 1000,
        "motion_s": sum(r["rtt_ms"] or 0 for r in rows) / 1000,
    }
    return stats, rows, first("present")["goal"]


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
