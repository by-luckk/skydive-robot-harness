"""Synthetic optical stress fixture. Never imports benchmark layouts or captures."""

import json
import tempfile
from pathlib import Path

import cv2
import numpy as np

from rua_board import board, detect, dimensions
from rua_handeye import evaluate, project, read_capture, transform
from tests.test_rua_handeye import rot, score


def camera(k, w=640, h=480):
    return {
        "K": [[k, 0, w / 2], [0, k, h / 2], [0, 0, 1]],
        "resolution": [w, h],
        "dist": [0.0] * 5,
    }


def head():
    return transform(rot([-150, 0, 0]), [0, -410, 543])


def plate(x, y, tilt=0):
    r = rot([tilt, 0, 0]) @ rot([180, 0, 0])
    return transform(r, [x, y, 112.5 * np.sin(np.deg2rad(tilt))] - r @ [90, 112.5, 0])


def image(board_id, cam, pose, t):
    (nx, ny), s, _ = dimensions(board_id)
    w, h = nx * s, ny * s
    uv = project(
        cam,
        np.linalg.inv(pose) @ t,
        np.array([[0, 0, 0], [w, 0, 0], [w, h, 0], [0, h, 0]]),
    )
    ink = board(board_id).generateImage((nx * 200, ny * 200))
    W, H = ink.shape[1] - 0.5, ink.shape[0] - 0.5
    corners = np.float32([[-0.5, -0.5], [W, -0.5], [W, H], [-0.5, H]])
    hom = cv2.getPerspectiveTransform(corners, uv.astype("float32"))
    # 3x supersampling and area integration to avoid unrealistically sharp aliases.
    hom = np.array([[3, 0, 1], [0, 3, 1], [0, 0, 1]]) @ hom
    img = cv2.warpPerspective(
        ink, hom, tuple(3 * i for i in cam["resolution"]), borderValue=245
    )
    return cv2.GaussianBlur(
        cv2.resize(img, tuple(cam["resolution"]), interpolation=cv2.INTER_AREA),
        (5, 5),
        0.55,
    )


def probe(board_id, scale):
    cam = camera(288.13 * scale, 640 * scale, 480 * scale)
    counts = []
    for y in (-180, -100, 0, 100):
        t = plate(0, y)
        a = image(board_id, cam, head(), t)
        ids, _, _ = detect(a, cam["K"], cam["dist"], board_id)
        counts.append(len(ids))
    return counts


def trial(root, board_id="wide", scale=1, seed=31):
    rng = np.random.default_rng(seed)
    cameras = {
        "head": camera(288.13 * scale, 640 * scale, 480 * scale),
        "left": camera(397.0),
        "right": camera(397.0),
    }
    spec = {
        "board_id": board_id,
        "synthetic": True,
        "rig_id": "optical-fixture",
        "table_z_base_mm": 0,
        "board_surface_above_table_mm": 0,
        "cameras": cameras,
        "frames": [],
    }
    truth = {
        "head": head(),
        "left": transform(rot([8, 15, -50]), [21, 19, 80]),
        "right": transform(rot([15, -20, 8]), [-15, 30, 45]),
    }
    counts = {k: [] for k in cameras}
    for split, t, count in [
        ("fit", plate(0, -110), 12),
        ("hold", plate(0, -110), 4),
        ("tilt", plate(-75, -105, 28), 3),
        ("check", plate(95, -150), 3),
    ]:
        for name, cam in cameras.items():
            for i in range(int(split != "hold") if name == "head" else count):
                if name == "head":
                    pose = truth["head"]
                else:
                    r = t[:3, :3] @ rot(rng.uniform(-26, 26, 3))
                    center = t[:3, 3] + t[:3, :3] @ [90, 112.5, 0]
                    pose = transform(
                        r, center - r @ rng.uniform([-25, -20, 340], [25, 20, 430])
                    )
                a = image(board_id, cam, pose, t)
                ids, _, _ = detect(a, cam["K"], cam["dist"], board_id)
                counts[name].append(len(ids))
                tag = f"{split}_{name}_{i}.png"
                if not cv2.imwrite(str(root / tag), a):
                    raise OSError
                spec["frames"].append(
                    {
                        "camera": name,
                        "split": split,
                        "image": tag,
                        "stationary": True,
                        "T_base_flange_mm": (
                            pose @ np.linalg.inv(truth[name])
                        ).tolist(),
                    }
                )
    (root / "capture.json").write_text(json.dumps(spec, indent=2))
    report = {"scale": scale, "board": board_id, "counts": counts}
    try:
        solution = evaluate(*read_capture(root / "capture.json"))
    except ValueError as e:
        return {**report, "passed": False, "error": str(e)}
    return {
        **report,
        "passed": solution["passed"],
        "reasons": solution["failures"],
        "pose_error": score(solution, truth),
        "quality": solution["quality"],
    }


if __name__ == "__main__":
    Path("results").mkdir(exist_ok=True)
    results = {"synthetic": True, "probe": {}, "trials": []}
    for bid in ["standard", "wide"]:
        for s in [1, 2, 3]:
            counts = probe(bid, s)
            results["probe"][f"{bid}-{s}"] = counts
            print(bid, s, counts)
        for s in [1, 2]:
            with tempfile.TemporaryDirectory() as d:
                result = trial(Path(d), bid, s)
            results["trials"].append(result)
            print(
                bid,
                s,
                result["passed"],
                result["counts"]["head"],
                result.get("error", result.get("reasons")),
                result.get("pose_error"),
            )
    Path("results/range.json").write_text(json.dumps(results, indent=2))
