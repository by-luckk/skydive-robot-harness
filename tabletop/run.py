"""Operator only. Start independent worker and policy processes on restricted pipes."""

import base64
import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from policy_io import safe_observation

from .tasks import SPECIAL, get_choice


def run(task, layout, name, seed=0):
    if not re.fullmatch("[a-zA-Z0-9_-]{1,64}", name) or task not in SPECIAL:
        raise ValueError("invalid episode")
    get_choice(task, seed, layout)
    log = Path("results/tabletop") / name
    if log.exists():
        raise FileExistsError(log)
    worker = [
        os.environ.get("RUA_WORKER_PYTHON", sys.executable),
        "-u",
        "-m",
        "tabletop.worker",
        task,
        str(seed),
        str(layout),
        "--audit",
        str(log),
    ]
    agent = [sys.executable, "-u", "-m", "tabletop.agent"]
    # Keep operator-only configuration out of the controller environment.
    env = {
        key: os.environ[key]
        for key in ("PATH", "LANG", "TMPDIR", "SYSTEMROOT")
        if key in os.environ
    }
    env.update(
        SKY_DOJO=str(Path(__file__).resolve().parent),
        PYTHONUTF8="1",
        OPENBLAS_NUM_THREADS="1",
    )
    with subprocess.Popen(worker, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as sim:
        try:
            with subprocess.Popen(
                agent, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE
            ) as client:
                try:
                    client.stdin.write((SPECIAL[task][1] + "\n").encode())
                    client.stdin.flush()
                    for seq, msg in enumerate(client.stdout):
                        if len(msg) > 2048:
                            raise ValueError("oversize request")
                        sim.stdin.write(msg)
                        sim.stdin.flush()
                        raw = sim.stdout.readline()
                        obs = json.loads(raw)
                        if set(obs) != {"vision", "state"}:
                            raise ValueError("invalid response")
                        for key, png in obs["vision"].items():
                            with Image.open(
                                io.BytesIO(base64.b64decode(png, validate=True)),
                                formats=["PNG"],
                            ) as img:
                                obs["vision"][key] = np.asarray(img)
                        safe_observation(obs)
                        for key, im in obs["vision"].items():
                            Image.fromarray(im).save(
                                log / f"{seq:03}_{key}.jpg", quality=92
                            )
                        with (log / "requests.jsonl").open("a") as f:
                            print(
                                json.dumps(
                                    {
                                        "seq": seq,
                                        "msg": json.loads(msg),
                                        "state": obs["state"],
                                    }
                                ),
                                file=f,
                            )
                        client.stdin.write(raw)
                        client.stdin.flush()
                finally:
                    client.stdin.close()
            if client.returncode:
                (log / "agent_failed").touch()
                raise RuntimeError("agent failed")
        finally:
            sim.stdin.close()
    if sim.returncode or not (log / "audit.npz").exists():
        raise RuntimeError("worker failed")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=SPECIAL)
    parser.add_argument("layout", type=int)
    parser.add_argument("name", help="New run name under results/tabletop")
    parser.add_argument("seed", type=int, nargs="?", default=0)
    args = parser.parse_args()
    run(args.task, args.layout, args.name, args.seed)
