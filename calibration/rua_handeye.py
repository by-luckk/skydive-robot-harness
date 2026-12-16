"""Offline stationary-board self calibration with withheld views and board placement.

No robot control, scene database, sim intrinsics or prior extrinsics.
"""

import argparse
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from rua_rig import lens, rigid


def transform(r, t):
    a = np.eye(4)
    a[:3, :3] = r
    a[:3, 3] = np.ravel(t)
    return rigid(a)


def pack(a):
    return np.r_[Rotation.from_matrix(a[:3, :3]).as_rotvec(), a[:3, 3]]


def unpack(x):
    return transform(Rotation.from_rotvec(x[:3]).as_matrix(), x[3:])


def apply(t, xyz):
    return xyz @ t[:3, :3].T + t[:3, 3]


def project(c, t, obj):
    k, d = lens(c)
    p = apply(t, obj)
    if np.min(p[:, 2]) <= 0:
        raise ValueError("board behind a camera")
    return cv2.projectPoints(p, np.zeros(3), np.zeros(3), k, d)[0].reshape(-1, 2)


@dataclass
class View:
    name: str
    split: str
    flange: np.ndarray
    obj: np.ndarray
    uv: np.ndarray
    tag: str


def estimate_board(v, c):
    k, d = lens(c)
    if len(v.obj) < 8 or len(v.obj) != len(v.uv) or not np.isfinite(v.uv).all():
        raise ValueError("not enough corners in " + v.tag)
    ok, r, t = cv2.solvePnP(v.obj, v.uv, k, d, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok or not np.isfinite(t).all() or t[2, 0] <= 0:
        raise ValueError("invalid PnP in " + v.tag)
    return transform(cv2.Rodrigues(r)[0], t)


def initialise(group, c):
    """Park AX=XB followed by a pixel-space fit. Need two rotation axes."""
    hands = [v.flange for v in group]
    rotations = np.stack([t[:3, :3] for t in hands])
    relatives = Rotation.from_matrix(rotations[0].T @ rotations).as_rotvec()
    excitation = np.degrees(
        np.linalg.svd(relatives, compute_uv=False) / np.sqrt(len(hands))
    )
    if excitation[1] < 6:
        raise ValueError("insufficient independent rotations for " + group[0].name)
    board = [estimate_board(v, c) for v in group]
    r, t = cv2.calibrateHandEye(
        rotations,
        [a[:3, 3] for a in hands],
        [a[:3, :3] for a in board],
        [a[:3, 3] for a in board],
        method=cv2.CALIB_HAND_EYE_PARK,
    )
    mount = transform(r, t)
    return mount, [a @ mount @ b for a, b in zip(hands, board)], excitation.tolist()


def mean_pose(poses):
    r = Rotation.from_matrix([a[:3, :3] for a in poses]).mean().as_matrix()
    return transform(r, np.median([a[:3, 3] for a in poses], axis=0))


def fit(views, cams):
    """Fit against two stationary placements. Never optimize against hold/check."""
    wrists = sorted(set(cams) - {"head"})
    names = wrists + ["head"]
    if not wrists or "head" not in cams:
        raise ValueError("require head and one or more wrists")
    train = [v for v in views if v.split == "fit"]
    xs, boards, axes = [], [], {}
    for w in wrists:
        group = [v for v in train if v.name == w]
        if len(group) < 8:
            raise ValueError("need 8 or more fitting poses for " + w)
        x, bs, axes[w] = initialise(group, cams[w])
        xs.append(x)
        boards.extend(bs)
    b = mean_pose(boards)
    heads = [
        b @ np.linalg.inv(estimate_board(v, cams["head"]))
        for v in train
        if v.name == "head"
    ]
    if not heads:
        raise ValueError("missing fixed head image")
    aux = [v for v in views if v.split == "tilt"]
    mount0 = dict(zip(wrists, xs))
    tilted = [
        v.flange @ mount0[v.name] @ estimate_board(v, cams[v.name])
        for v in aux
        if v.name != "head"
    ]
    if len(tilted) < 3 or not any(v.name == "head" for v in aux):
        raise ValueError("tilt requires 3 wrist views and a fixed head capture")
    xs.extend([mean_pose(heads), b, mean_pose(tilted)])

    def decode(q):
        *mounts, board, tilt = [unpack(x) for x in q.reshape(-1, 6)]
        return dict(zip(names, mounts)), board, tilt

    def residual(q):
        mounts, board, tilt = decode(q)
        return np.concatenate(
            [
                (
                    project(
                        cams[v.name],
                        np.linalg.inv(v.flange @ mounts[v.name])
                        @ (tilt if v.split == "tilt" else board),
                        v.obj,
                    )
                    - v.uv
                ).ravel()
                for v in train + aux
            ]
        )

    opt = least_squares(
        residual,
        np.concatenate([pack(x) for x in xs]),
        loss="soft_l1",
        f_scale=0.75,
        x_scale="jac",
        max_nfev=100,
    )
    if (
        not opt.success
        or not np.isfinite(opt.x).all()
        or np.linalg.matrix_rank(opt.jac) < len(opt.x)
    ):
        raise ValueError("calibration failed or underdetermined")
    mounts, board, tilt = decode(opt.x)
    return mounts, board, tilt, axes


def plane_points(v, c, t, h):
    k, d = lens(c)
    px = cv2.undistortPoints(v.uv.reshape(-1, 1, 2), k, d).reshape(-1, 2)
    rays = np.c_[px, np.ones(len(px))] @ t[:3, :3].T
    if np.any(rays[:, 2] >= -1e-4) or t[2, 3] <= h:
        raise ValueError("not a view of a horizontal board")
    return t[:3, 3] + rays * ((h - t[2, 3]) / rays[:, 2:3])


def stats(e):
    values = np.array(e, dtype=float)
    return {
        k: float(v)
        for k, v in zip(("median", "p95", "max"), np.percentile(values, [50, 95, 100]))
    }


def distinct(a, b):
    angle = Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).magnitude()
    return np.linalg.norm(a[:3, 3] - b[:3, 3]) >= 10 or angle >= np.deg2rad(4)


def support(group, c):
    k, d = lens(c)
    uv = np.concatenate([v.uv for v in group]).astype(np.float64)
    undist = cv2.undistortPoints(uv.reshape(-1, 1, 2), k, d, P=k)
    return cv2.convexHull(undist.astype(np.float32)).reshape(-1, 2).tolist()


def evaluate(spec, views):
    cams = spec["cameras"]
    if not spec["rig_id"] or type(spec["synthetic"]) is not bool:
        raise ValueError("specify rig_id and synthetic flag")
    table = float(spec["table_z_base_mm"])
    plane = table + float(spec["board_surface_above_table_mm"])
    if not np.isfinite(plane):
        raise ValueError("invalid table or board height")
    placements = sorted(
        {"check"}
        | {v.split for v in views if re.fullmatch(r"check_[1-9][0-9]*", v.split)}
    )
    for v in views:
        if v.name not in cams or v.split not in ("fit", "tilt", "hold", *placements):
            raise ValueError("unknown camera or split")
        rigid(v.flange)
        if v.name == "head" and not np.allclose(v.flange, np.eye(4)):
            raise ValueError("fixed head only")
        if (
            len(v.obj) < 8
            or not np.isfinite(v.uv).all()
            or not np.isfinite(v.obj).all()
        ):
            raise ValueError("invalid view: " + v.tag)
        if (
            v.uv.shape != (len(v.obj), 2)
            or v.obj.shape[1:] != (3,)
            or np.any(v.uv < 0)
            or np.any(v.uv >= cams[v.name]["resolution"])
            or np.linalg.matrix_rank(v.obj[:, :2] - v.obj[0, :2]) < 2
            or np.min(np.ptp(v.obj[:, :2], axis=0)) < 50
        ):
            raise ValueError("insufficient corner spread or bad coordinates " + v.tag)
    mounts, board, tilt, axes = fit(views, cams)
    for name in set(cams) - {"head"}:
        for keys, n in [(("fit",), 8), (("tilt",), 3)] + [
            ((tag,), 3) for tag in placements
        ]:
            unique = []
            for v in views:
                if (
                    v.name == name
                    and v.split in keys
                    and all(distinct(v.flange, u) for u in unique)
                ):
                    unique.append(v.flange)
            if len(unique) < n:
                raise ValueError(
                    "not enough distinct " + keys[0] + " poses for " + name
                )
    reasons = []
    quality = {"excitation_deg": axes}

    def gate(key, value, limit):
        if not np.isfinite(value) or value > limit:
            reasons.append(f"{key} {value:.3f} > {limit}")

    angle = np.degrees(np.arccos(np.clip(tilt[:3, 2] @ board[:3, 2], -1, 1)))
    quality["tilt_deg"] = float(angle)
    if not 12 < angle < 80:
        reasons.append(
            "tilted placement not sufficiently different from table or nearly vertical"
        )
    for name in cams:
        errors = [
            np.linalg.norm(
                project(
                    cams[name], np.linalg.inv(v.flange @ mounts[name]) @ tilt, v.obj
                )
                - v.uv,
                axis=1,
            )
            for v in views
            if v.split == "tilt" and v.name == name
        ]
        if errors:
            gate(
                name + " worst tilt frame p95 px",
                max(stats(a)["p95"] for a in errors),
                2.0,
            )
            q = stats(np.concatenate(errors))
            quality[name + "_tilt"] = {"n": len(errors), "pixel": q}
            gate(name + " tilt p95 px", q["p95"], 2.0)
    corners = np.concatenate([v.obj for v in views if v.split == "fit"])
    quality["table_error_mm"] = float(
        np.max(np.abs(apply(board, corners)[:, 2] - plane))
    )
    gate("board surface height mm", quality["table_error_mm"], 3.0)

    def world(v):
        return v.flange @ mounts[v.name]

    def measure(group, target):
        px = []
        mm = []
        for v in group:
            t = world(v)
            reproj = project(cams[v.name], np.linalg.inv(t) @ target, v.obj)
            px.extend(np.linalg.norm(reproj - v.uv, axis=1))
            mm.extend(
                np.linalg.norm(
                    plane_points(v, cams[v.name], t, plane) - apply(target, v.obj),
                    axis=1,
                )
            )
            gate(v.tag + " p95 px", stats(px[-len(v.obj) :])["p95"], 2.0)
            gate(v.tag + " p95 mm", stats(mm[-len(v.obj) :])["p95"], 4.0)
        return {"n": len(group), "pixel": stats(px), "plane_mm": stats(mm)}

    for name in cams:
        for split in ("fit", "hold"):
            if name == "head" and split == "hold":
                continue
            group = [v for v in views if v.name == name and v.split == split]
            if split == "hold":
                train = [v for v in views if v.name == name and v.split == "fit"]
                if len(group) < 3:
                    raise ValueError("need >=3 withheld poses for " + name)
                for v in group:
                    if any(not distinct(v.flange, t.flange) for t in train):
                        raise ValueError("duplicate held out pose for " + name)
                    train.append(v)
            label = f"{name}_{split}"
            s = quality[label] = measure(group, board)
            gate(label + " p95 px", s["pixel"]["p95"], 2.0)
            gate(label + " p95 mm", s["plane_mm"]["p95"], 4.0)

    # A moved board is reserved exclusively for a cross-camera check.
    # Recover its position using wrists only. The fixed head is never used as reference.
    def verify(placement):
        checks = [v for v in views if v.split == placement]
        estimates = []
        for name in cams:
            group = [v for v in checks if v.name == name]
            if len(group) < (1 if name == "head" else 3):
                raise ValueError("missing second board placement for " + name)
            if name != "head":
                estimates.extend(
                    [world(v) @ estimate_board(v, cams[name]) for v in group]
                )
        other = mean_pose(estimates)

        def err(x):
            t = unpack(x)
            return np.concatenate(
                [
                    (
                        project(cams[v.name], np.linalg.inv(world(v)) @ t, v.obj) - v.uv
                    ).ravel()
                    for v in checks
                    if v.name != "head"
                ]
            )

        res = least_squares(err, pack(other), x_scale="jac", loss="soft_l1")
        if not res.success:
            raise ValueError("invalid validation placement")
        other = unpack(res.x)
        from rua_board import points

        center = np.r_[points(spec.get("board_id", "standard")).mean(axis=0), 1.0]
        quality[placement + "_move_mm"] = float(
            np.linalg.norm(((other - board) @ center)[:2])
        )
        if quality[placement + "_move_mm"] < 50:
            reasons.append("second placement needs at least 50 mm displacement")
        for name in cams:
            label = name + "_" + placement
            s = quality[label] = measure([v for v in checks if v.name == name], other)
            gate(label + " p95 px", s["pixel"]["p95"], 2.0)
            gate(label + " p95 mm", s["plane_mm"]["p95"], 4.0)

    for placement in placements:
        verify(placement)
    coverage = {
        name: support(
            [v for v in views if v.name == name and v.split in ("hold", *placements)],
            cams[name],
        )
        for name in cams
    }
    result = {}
    for name, t in mounts.items():
        key = "T_base_camera_mm" if name == "head" else "T_flange_camera_mm"
        result[name] = {
            k: cams[name][k] for k in ("K", "dist", "resolution") if k in cams[name]
        }
        result[name][key] = t.tolist()
    return {
        "schema": "rua-rig-1",
        "board_id": spec.get("board_id", "standard"),
        "coverage": coverage,
        "base_id": spec.get("base_id"),
        "rig_id": spec["rig_id"],
        "synthetic": spec["synthetic"],
        "table_z_base_mm": table,
        "passed": not reasons,
        "failures": reasons,
        "quality": quality,
        "cameras": result,
    }


def read_capture(path):
    from rua_board import detect

    path = Path(path)
    spec = json.loads(path.read_text())
    checked = spec.get("schema") == "rua-capture-1"
    if spec.get("synthetic") is not True and not checked:
        raise ValueError("use a capture session with timestamped measured FK")
    if checked and (
        not spec.get("base_id")
        or not spec.get("clock_id")
        or not 0 <= spec["max_sync_ms"] < float("inf")
    ):
        raise ValueError("malformed capture header")
    views = []
    images = set()
    hashes = set()
    for frame in spec["frames"]:
        name, split = frame["camera"], frame["split"]
        src = (path.parent / frame["image"]).resolve()
        if src in images:
            raise ValueError("duplicate capture")
        images.add(src)
        if checked:
            if (
                frame["base_id"] != spec["base_id"]
                or frame["clock_id"] != spec["clock_id"]
            ):
                raise ValueError("inconsistent base or clock ID")
            if (
                src.parent != (path.parent / "frames").resolve()
                or hashlib.sha256(src.read_bytes()).hexdigest() != frame["sha256"]
            ):
                raise ValueError("image identity changed")
            if name != "head" and (
                frame["fk_source"] != "measured"
                or not abs(frame["fk_time_ns"] - frame["image_time_ns"])
                <= spec["max_sync_ms"] * 1e6
            ):
                raise ValueError("missing or stale wrist FK")
        c = spec["cameras"][name]
        k, d = lens(c)
        img = cv2.imread(str(src), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if img is None or tuple(c["resolution"]) != img.shape[1::-1]:
            raise ValueError("missing or resized capture: " + src.name)
        digest = hashlib.sha256(img.tobytes()).hexdigest()
        if digest in hashes:
            raise ValueError("duplicate decoded frame " + src.name)
        hashes.add(digest)
        if frame.get("stationary") is not True:
            raise ValueError("wait for a stationary exposure: " + src.name)
        t = np.eye(4) if name == "head" else rigid(frame["T_base_flange_mm"])
        ids, obj, uv = detect(img, k, d, spec.get("board_id", "standard"))
        if len(ids) < 8:
            raise ValueError("few corners, recapture " + src.name)
        views.append(View(name, split, t, obj, uv, src.name))
    return spec, views


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    spec, views = read_capture(a.capture)
    out = evaluate(spec, views)
    with a.output.open("x", encoding="utf8") as file:
        json.dump(out, file, ensure_ascii=False, indent=2, allow_nan=False)
    print(
        json.dumps(
            {
                "passed": out["passed"],
                "synthetic": out["synthetic"],
                "failures": out["failures"],
            }
        )
    )
    if not out["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
