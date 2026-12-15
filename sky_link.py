"""Operator-side launcher. Never forward a worker log or error string into the UI."""

import json
import os
import re
import shlex
import subprocess
import time
from pathlib import Path

from PIL import Image

from remote import ISAAC, SSHPort, unpack
from x5 import get_choice

BASE = Path(__file__).resolve().parent / "results/sky-isaac"


class Trial(SSHPort):
    def __init__(self, run, task, layout, seed=0):
        if not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_.-]{0,80}", run):
            raise ValueError
        get_choice(task, int(seed), int(layout))
        self.run, self.host, self.panel = run, ISAAC, False
        self.root = BASE / run
        self.root.mkdir(parents=True, exist_ok=False)
        self.start = time.time_ns() // 1000000
        self.ssh_host = os.environ.get("SKY_HOST", "")
        self.remote_dir = os.environ.get("SKY_DIR", "skydive-robot-harness")
        if not re.fullmatch(r"[a-zA-Z0-9_./-]+", self.remote_dir):
            raise ValueError("Use a shell-safe checkout path")
        args = ["bash", "run_sky_score.sh", run, task, str(seed), str(layout)]
        if self.ssh_host:
            if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_@.-]*", self.ssh_host):
                raise ValueError("Use an SSH config alias")
            args = [
                "ssh",
                "-T",
                "-oBatchMode=yes",
                "-oServerAliveInterval=7",
                "-oServerAliveCountMax=3",
                "-oClearAllForwardings=yes",
                "-oForwardAgent=no",
                self.ssh_host,
                "cd " + self.remote_dir + " && exec " + shlex.join(args),
            ]
        self.proc = subprocess.Popen(
            args,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            cwd=Path(__file__).resolve().parent,
        )
        self.log("launch", task=task, seed=seed, layout=layout)
        self.seq = 0
        self.obs = self.move({})

    def log(self, event, **kw):
        row = dict(ms=time.time_ns() // 1000000, event=event, **kw)
        with (self.root / "events.jsonl").open("a") as f:
            print(json.dumps(row, ensure_ascii=False), file=f)
        if event != "key":
            print(self.run, event, str(kw)[:110], flush=True)

    def move(self, msg):
        n = self.seq
        self.seq += 1
        self.log("send", n=n, msg=msg)
        obs = unpack(self.request(msg), jpeg=False)
        self.log("recv", n=n, rtt_ms=round(self.rtt_ms), state=obs["state"])
        for camera, rgb in obs["vision"].items():
            Image.fromarray(rgb).save(
                self.root / f"{n:02}-{camera}.png", compress_level=1
            )
        return obs

    def finish(self):
        self.proc.stdin.close()
        try:
            self.proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.close()
        log = f"native/logs/sky/{self.run}.jsonl"
        dest = self.root / "evaluation.jsonl"
        if self.ssh_host:
            subprocess.run(
                [
                    "scp",
                    "-q",
                    "-oBatchMode=yes",
                    f"{self.ssh_host}:{self.remote_dir}/{log}",
                    dest,
                ],
                check=True,
            )
        else:
            import shutil

            shutil.copyfile(Path(__file__).resolve().parent / log, dest)
        self.log("closed", returncode=self.proc.returncode)
        if self.proc.returncode:
            raise RuntimeError("Worker failed; inspect " + log)
