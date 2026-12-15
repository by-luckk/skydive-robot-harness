"""Run recorded GUI submissions against new RGB frames, without a live agent."""

import argparse
import concurrent.futures as cf
import json
import os
import subprocess
import sys
import uuid

from catalog import ROOT, SUITE
from report import read_task
from sky_report import summarize


def desktop(task, *, strict=False):
    # Each historical profile imports modules by their original names.
    sys.path.insert(0, str(ROOT / "profiles" / SUITE[task]["version"]))
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from sky_lab import Display, QApplication, QTimer, Trial

    from viewer import render

    _, rows = read_task(task)
    run = "desktop-" + task + "-" + uuid.uuid4().hex[:10]
    trial = Trial(run, task, 0)
    app = QApplication([])
    problems = []

    def abort(kind, exc, trace):
        sys.__excepthook__(kind, exc, trace)
        problems.append(str(exc))
        app.quit()

    with cf.ThreadPoolExecutor(max_workers=2) as pool:
        sys.excepthook = abort

        class Script(Display):
            def ready(self, detail):
                super().ready(detail)
                if self.active:
                    QTimer.singleShot(100, self.feed)

            def feed(self):
                self.entry.setText(rows[self.count]["cmd"])
                self.submit()

            def finish(self, reason):
                super().finish(reason)
                QTimer.singleShot(50, self.close)

        ui = Script([trial], [SUITE[task]["goal"]], pool)
        ui.showFullScreen()
        app.exec()
        sys.excepthook = sys.__excepthook__
        if not ui.closures:
            trial.finish()
        for f in ui.closures:
            f.result()
    if problems:
        raise RuntimeError(problems)
    stats, observed, _ = summarize(run)
    actual = json.loads((trial.root / "evaluation.jsonl").read_text().splitlines()[-1])
    render(trial.root, actual)
    return compare(task, trial.root, stats, observed, actual, strict=strict)


def compare(task, folder, stats, observed, actual, *, strict=False):
    record, rows = read_task(task)
    changes = {}
    for a, b in zip(rows, observed, strict=True):
        before = {
            "cmd": a["cmd"],
            "request": json.loads(a["request"] or "null"),
            "returned": bool(a["rtt_ms"]),
            "steps": int(a["steps"]) if a["steps"] else None,
        }
        after = {
            "cmd": b["cmd"],
            "request": json.loads(b["request"] or "null"),
            "returned": b["rtt_ms"] is not None,
            "steps": b["steps"],
        }
        diff = {
            k: {"reference": before[k], "observed": after[k]}
            for k in before
            if before[k] != after[k]
        }
        if diff:
            changes[b["turn"]] = diff
    expected = record["final"]
    differences = {
        k: [expected[k], actual[k]]
        for k in ("valid", "success", "score", "steps", "step_limit", "reason")
        if expected[k] != actual[k]
    }
    if record["exit"] != stats["exit"]:
        differences["exit"] = [record["exit"], stats["exit"]]
    comparison = dict(
        task=task,
        run=folder.name,
        scripted=True,
        changed_turns=list(changes),
        turn_differences=changes,
        final_differences=differences,
        final=actual,
    )
    (folder / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    print(json.dumps(comparison), flush=True)
    # New renders can change a visual estimate while preserving both the
    # step trace and the outcome. Always expose these deviations in the report.
    return int(
        bool(differences)
        or any(strict or set(diff) != {"request"} for diff in changes.values())
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["all", *SUITE])
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail also on numerical changes in motion requests",
    )
    args = parser.parse_args()
    name = args.task
    flags = ["--strict"] if args.strict else []
    if name == "all":
        failures = [
            t
            for t in SUITE
            if subprocess.run([sys.executable, __file__, t, *flags]).returncode
        ]
        if failures:
            raise SystemExit("See logs and comparison.json for " + ", ".join(failures))
    else:
        sys.exit(desktop(name, strict=args.strict))
