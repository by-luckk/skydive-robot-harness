"""Recompute the ten-task result from final evaluation records and individual turns."""

import csv
import hashlib
import json
import statistics
from decimal import ROUND_HALF_UP, Decimal

from catalog import ROOT, SUITE


def seconds(value):
    return str(
        (Decimal(str(value)) / 1000).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
    )


def read_task(task):
    base = ROOT / "reference" / task
    record = json.loads((base / "result.json").read_text())
    final = record["final"]
    with (base / "turns.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    timing = record["timing"]
    start = timing[record["clock"] + "_ms"]
    if timing["end_ms"] - start != record["elapsed_ms"]:
        raise ValueError(f"Clock origin mismatch: {task}")
    for row in rows:
        submit = int(row["submit_ms"])
        delay = submit - max(start, int(row["ready_ms"]))
        if submit - start != int(row["from_start_ms"]) or delay != int(
            row["wait_to_submit_ms"]
        ):
            raise ValueError(f"Timestamp mismatch: {task} turn {row['turn']}")
    if (
        record["task"] != task
        or record["layout"] != 0
        or record["seed"] != 0
        or final["event"] != "final"
        or not final["valid"]
        or final["run_id"] != SUITE[task]["run"]
        or record["exit"] not in ("DONE", "STOP", "limit")
        or not 1 <= len(rows) <= 50
        or int(rows[-1]["from_start_ms"]) > record["elapsed_ms"]
        or [int(r["turn"]) for r in rows] != list(range(1, len(rows) + 1))
    ):
        raise ValueError(f"Invalid episode: {task}")
    return record, rows


def report():
    wait = []
    trip = []
    stats = []
    for task, meta in SUITE.items():
        record, rows = read_task(task)
        final = record["final"]
        wait.extend(int(r["wait_to_submit_ms"]) for r in rows[1:])
        trip.extend(int(r["rtt_ms"]) for r in rows if r["rtt_ms"])
        stats.append(
            dict(
                task=task,
                version=meta["version"],
                passed=final["success"],
                points=round(final["score"] * 100),
                submits=len(rows),
                steps=final["steps"],
                limit=final["step_limit"],
                elapsed_ms=record["elapsed_ms"],
            )
        )
    total = {
        k: sum(r[k] for r in stats)
        for k in ("passed", "points", "submits", "elapsed_ms")
    }
    lines = [
        "# Skydive × RoboDojo | Fixed-layout retests",
        "",
        "Latest complete retest per task, seed 0 and layout 0. Each task links to the original desktop commands and the requests the simulator received.",
        "",
        "| Task | Profile | Passed | Points | Submits | Steps / limit | Wall time (s) |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for row in stats:
        row = dict(row)
        row["seconds"] = seconds(row["elapsed_ms"])
        row["passed"] = "Yes" if row["passed"] else "No"
        lines.append(
            "| [{task}](reference/{task}/turns.csv) | {version} | {passed} | {points} | {submits} | {steps} / {limit} | {seconds} |".format(
                **row
            )
        )
    lines.extend(
        [
            "| **Total** | | **{passed}/10** | **{points}/1000** | **{submits}** | | **{seconds}** |".format(
                **total, seconds=seconds(total["elapsed_ms"])
            ),
            "",
            f"Median ready-to-submit interval across {len(wait)} noninitial turns: **{seconds(statistics.median(wait))} s**.",
            f"Median action round trip across {len(trip)} returned observations: **{seconds(statistics.median(trip))} s**.",
            "",
            "Read the [protocol and limitations](README.md#protocol) before comparing with a new run. A partial score does not count as a pass.",
        ]
    )
    with (ROOT / "reference/history.csv").open() as f:
        history = list(csv.DictReader(f))
    index = {r["run"]: r for r in history}
    for task, row in zip(SUITE, stats):
        old = index[SUITE[task]["run"]]
        if (
            old["task"] != task
            or (old["success"] == "True") != row["passed"]
            or int(old["submits"]) != row["submits"]
            or int(old["steps"]) != row["steps"]
            or round(float(old["score"]) * 100) != row["points"]
        ):
            raise ValueError(f"Inconsistent historical record: {task}")
    failed = [r for r in history if r["success"] == "False"]
    groups = {
        "Step budget reached": 0,
        "Submission budget reached": 0,
        "DONE without success": 0,
        "Stopped early": 0,
    }
    for r in failed:
        if r["reason"] == "step_limit":
            key = "Step budget reached"
        elif int(r["submits"]) == 50:
            key = "Submission budget reached"
        elif r["exit"] == "DONE":
            key = "DONE without success"
        else:
            key = "Stopped early"
        groups[key] += 1
    lines.extend(
        [
            "",
            "## Historical failures",
            "",
            f"The [full history](reference/history.csv) has {len(history)} complete episodes, including first attempts and superseded retries. {len(failed)} failed. This is a separate denominator from the table above. A step limit takes precedence when both limits apply.",
            "",
        ]
    )
    lines += [f"- {key}: {value}" for key, value in groups.items()]
    return "\n".join(lines) + "\n", stats


if __name__ == "__main__":
    for item in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = item.split("  ", 1)
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise SystemExit("Input checksum mismatch: " + name)
    md, rows = report()
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(md)
    if md != (ROOT / "RESULTS.md").read_text():
        raise SystemExit("Generated report differs from RESULTS.md")
    print("Verified inputs and RESULTS.md. Wrote results/summary.csv.")
