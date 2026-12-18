"""Verify the 96 public X5 replays and generate the offline browser index."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs/tabletop"
TASKS = {"D": "drawer", "H": "door", "C": "shirt"}
EXPECTED = {"D": (52, 64), "H": (11, 12), "C": (16, 20)}


def load():
    with (ROOT / "tabletop/episodes.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    expected = {
        f"{task}{i + 1:02}"
        for task, (_, count) in EXPECTED.items()
        for i in range(count)
    }
    if len(rows) != len(expected) or {row["id"] for row in rows} != expected:
        raise ValueError("missing or duplicate episode")
    media = PAGE / "media"
    if {p.name for p in media.iterdir() if not p.name.startswith(".")} != {
        key + ext for key in expected for ext in (".mp4", ".jpg")
    }:
        raise ValueError("unexpected media inventory")
    for row in rows:
        key = row["id"]
        if row["task"] != TASKS[key[0]]:
            raise ValueError(key)
        for ext in ("mp4", "jpg"):
            path = media / (key + "." + ext)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if not path.stat().st_size or digest != row.pop(ext + "_sha256"):
                raise ValueError(f"media mismatch {path}")
        for k in ("layout", "seed", "simultaneous", "left", "right", "frames"):
            if row[k]:
                row[k] = int(row[k])
        for k in ("seconds", "yaw", "opening", "fraction"):
            if row[k]:
                row[k] = float(row[k])
        if abs((row["frames"] - 1) / 25 - row["seconds"]) > 0.041:
            raise ValueError(f"timing mismatch {key}")
        if row["task"] == "shirt":
            passed = all(
                row[k] == "1"
                for k in (
                    "completed",
                    "ordered",
                    "held",
                    "retracted",
                    "compact",
                    "released",
                    "settled",
                    "above",
                    "no_crossings",
                    "arms_clear",
                )
            )
        else:
            distance = (
                row["fraction"] >= 0.90 if key.startswith("D") else row["opening"] >= 30
            )
            passed = (
                distance
                and row["released"] == "1"
                and row["arms_clear"] == "1"
                and max(row["left"], row["right"]) >= 3
            )
        if row["pass"] != str(int(passed)):
            raise ValueError(f"score mismatch {key}")
        row["pass"] = passed
    for group, (passed, total) in EXPECTED.items():
        sub = [row for row in rows if row["id"].startswith(group)]
        if (sum(row["pass"] for row in sub), len(sub)) != (passed, total):
            raise ValueError(group)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    episodes = load()
    data = (
        "const trials = "
        + json.dumps(
            episodes, ensure_ascii=True, separators=(",", ":"), allow_nan=False
        )
        + ";\n"
    )
    dst = PAGE / "episodes.js"
    if args.check:
        if dst.read_text() != data:
            raise SystemExit("stale tabletop gallery")
    else:
        dst.write_text(data)
    print(len(episodes), "verified tabletop trials", EXPECTED)
