"""Cache missing original RoboDojo USDs for a layout, verified against pinned LFS hashes."""

import hashlib
import json
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

RELEASE = "7289160159f99f9a65d3dc56921b053e14676326"
ROOT = Path(__file__).resolve().parent
DOJO = Path(os.environ.get("SKY_DOJO", ROOT / "native/RoboDojo")).expanduser().resolve()
ASSETS = DOJO / "Assets"


def fetch(item):
    relative, size, sha = item
    file = ASSETS / relative
    if file.is_file() and file.stat().st_size == size:
        with file.open("rb") as h:
            if hashlib.file_digest(h, "sha256").hexdigest() == sha:
                return
    if file.exists():
        raise RuntimeError(
            f"Existing file differs from pinned version: {file}. Use a separate checkout."
        )
    file.parent.mkdir(parents=True, exist_ok=True)
    link = f"https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/resolve/{RELEASE}/Assets/{quote(relative)}"
    with tempfile.NamedTemporaryFile(dir=file.parent, delete=False) as fp:
        tmp = Path(fp.name)
    try:
        subprocess.run(
            [
                "curl",
                "--max-time",
                "150",
                "--retry",
                "2",
                "-fsSL",
                link,
                "-o",
                str(tmp),
            ],
            check=True,
        )
        with tmp.open("rb") as h:
            if hashlib.file_digest(h, "sha256").hexdigest() != sha:
                raise OSError(f"Asset digest mismatch for {relative}")
        os.replace(tmp, file)
    finally:
        tmp.unlink(missing_ok=True)


def ensure(robot_only=False):
    manifest = json.loads((ROOT / "assets.lock.json").read_text())
    entries = [
        (p, n, h)
        for p, (n, h) in manifest.items()
        if not robot_only or p == "Robots/x5/X5A.urdf"
    ]
    print(
        f"Verifying {len(entries)} files ({sum(x[1] for x in entries) / 1e6:.1f} MB) in {ASSETS}",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(fetch, entries))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--robot-only", action="store_true")
    ensure(parser.parse_args().robot_only)
