"""Create a fully synthetic capture example for the public CLI. No device access."""

import argparse
import json
from pathlib import Path

import cv2

from tests.test_rua_handeye import scene


def make_example(folder):
    folder.mkdir(parents=True, exist_ok=False)
    images = folder / "images"
    images.mkdir()
    spec, _, _ = scene(render=images)
    # The synthetic renderer's internal manifest is not a hardware sidecar.
    (images / "capture.json").unlink()
    order = ("fit", "hold", "tilt", "check")
    frames = sorted(spec.pop("frames"), key=lambda frame: order.index(frame["split"]))
    config = dict(spec, board_id="standard", base_id="demo-base", clock_id="demo-clock")
    (folder / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    for index, frame in enumerate(frames):
        path = images / frame["image"]
        rgb = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if rgb is None or not cv2.imwrite(str(path), rgb):
            raise OSError(path)
        t = (index + 1) * 1_000_000_000
        frame.update(base_id=config["base_id"], clock_id=config["clock_id"], image_time_ns=t)
        if frame["camera"] == "head":
            del frame["T_base_flange_mm"]
        else:
            frame.update(fk_time_ns=t, fk_source="measured")
        (images / f"{index:03}.json").write_text(json.dumps(frame, indent=2) + "\n")
    print(f"Generated {len(frames)} synthetic observations in {folder}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="New directory for generated data")
    make_example(parser.parse_args().folder)
