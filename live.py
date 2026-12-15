"""Start a fresh desktop trial with the original UI and controller for its task."""

import argparse
import shutil
import sys
import uuid

from catalog import ROOT, SUITE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", nargs="+", choices=list(SUITE))
    tasks = parser.parse_args().tasks
    versions = {SUITE[t]["version"] for t in tasks}
    prompts = {(ROOT / f"prompts/{t}.txt").read_text() for t in tasks}
    if (
        len(versions) != 1
        or len(prompts) != 1
        or len(tasks) > 4
        or len(set(tasks)) != len(tasks)
    ):
        parser.error("Select 1–4 distinct tasks with the same prompt and controller")
    sys.path.insert(0, str(ROOT / "profiles" / versions.pop()))
    import sky_lab

    import sky_report

    group = uuid.uuid4().hex[:10]
    jobs = {t: f"live-{group}-{t}" for t in tasks}
    print(
        "After the station is ready, use this prompt in a fresh Skydive session:\n",
        prompts.pop(),
        flush=True,
    )
    sys.argv = [sys.argv[0]] + [f"{run}:{t}:0" for t, run in jobs.items()]
    sky_lab.main()
    for t, run in jobs.items():
        shutil.copyfile(ROOT / f"prompts/{t}.txt", sky_report.ROOT / run / "prompt.txt")
        print(sky_report.summarize(run)[0])


if __name__ == "__main__":
    main()
