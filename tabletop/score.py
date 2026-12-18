"""Offline-only audits after the two simulation processes exit. Never imported by the policy."""

import json
from pathlib import Path

import numpy as np

from .tasks import ROOT


def report(folder):
    a = np.load(folder / "audit.npz")
    out = {
        "renderer": (folder / "renderer.txt").read_text(),
        "seconds": float(np.ptp(a["t"])),
        "arm_contact_samples": int(np.count_nonzero(a["between"]))
        if "between" in a
        else None,
    }
    if "xyz" not in a:
        meta = json.loads((folder / "asset.json").read_text())
        hits = (a["hits"] > 0.05).all(1)
        scale, unit, travel = (
            (180 / np.pi, "deg", meta["travel_rad"])
            if "travel_rad" in meta
            else (1000, "mm", meta["travel_m"])
        )
        out.update(
            {
                f"travel_{unit}": float(scale * travel),
                f"initial_{unit}": float(scale * a["q"][0, 16]),
                f"final_{unit}": float(scale * a["q"][-1, 16]),
            }
        )
        out.update(
            fraction=a["q"][-1, 16] / travel,
            four_pads_samples=int(hits.sum()),
            per_hand_samples=(a["hits"].reshape(-1, 2, 2) > 0.05)
            .all(2)
            .sum(0)
            .tolist(),
            released=bool((a["hits"][-1] == 0).all() and (a["grip"][-1] > 40).all()),
        )
    else:
        from acceptance import final_fold
        from mesh_audit import intersections

        v = a["xyz"]
        meshes = ROOT / "shirts/mesh"
        import trimesh

        layout = json.loads((folder / "episode.json").read_text())["layout"]
        mesh = dict(
            np.load(meshes / ("independent-cut" if layout == 1 else "") / "shirt.npz")
        )
        if mesh["vertices"].shape != v[0].shape:
            mesh["vertices"], mesh["faces"] = trimesh.remesh.subdivide(
                mesh["vertices"], mesh["faces"]
            )
        assert mesh["vertices"].shape == v[0].shape

        if len(v) < 11:
            raise ValueError("incomplete fold")
        # Four distinct readings at 120 ms intervals after backing away.
        i = np.unique(a["t"], return_index=True)[1][-10::3]
        pts = a["pad_pos"][i] - [0, 0, 0.765]
        local = np.einsum(
            "tnpj,tpjk->tnpk",
            v[i, :, None] - pts[:, None],
            a["pad_rot"][i].reshape(4, 4, 3, 3),
        )
        counts = (
            (np.abs(local + [0.0115, 0, 0]) <= [0.021, 0.0095, 0.012]).all(-1).sum(1)
        )
        closed = (a["grip"] < 8).all(1)
        changes = np.diff(closed.astype(int), prepend=0, append=0)
        spans = list(zip(np.flatnonzero(changes > 0), np.flatnonzero(changes < 0)))
        if len(spans) < 3:
            raise ValueError("incomplete fold")
        # Use the open, stationary strip after the second release, before the final grasp.
        before = spans[-1][0] - 25
        checks = final_fold(
            mesh, v[before], v[i], counts, table_z_m=0, hem_to_neck=True
        )
        out.update(
            final_fold=checks,
            pre_fold_frame=int(before),
            cloth_extent_mm=(np.ptp(v[[0, before, -1]], axis=1) * 1000).tolist(),
            final_crossing_pairs=len(
                intersections(v[-1], mesh["faces"], epsilon=0.00005)["pairs"]
            ),
        )
        # Geometric grip evidence, not a force signal. Count the fixed nodes which stay
        # between each pair of jaws from test lift to the end of the closed transfer.
        out["transfers"] = []
        for start, end in spans:
            raised = np.min(a["tcp"][start:end, :, 2], axis=1) > 28
            if not raised.any():
                continue
            lo, hi = start + np.flatnonzero(raised)[0], end - 1
            target = lo + np.argmax(a["tcp"][lo : hi + 1, :, 2].mean(1))
            both = []
            for j in range(2):
                p = a["pad_pos"][lo : hi + 1, 2 * j : 2 * j + 2].mean(1) - [0, 0, 0.765]
                rot = a["pad_rot"][lo : hi + 1, 2 * j].reshape(-1, 3, 3)
                xyz = 1000 * ((v[lo : hi + 1] - p[:, None]) @ rot)
                near = (
                    (abs(xyz[:, :, 1]) < (a["grip"][lo : hi + 1, j, None] / 2 + 1.7))
                    & (abs(xyz[:, :, 2]) < 10)
                    & (xyz[:, :, 0] < 8)
                    & (xyz[:, :, 0] > -31)
                )
                keep = near.all(0)
                both.append(
                    {
                        "min_nodes": int(near.sum(1).min()),
                        "retained_nodes": int(keep.sum()),
                        "median_rise_mm": float(
                            1000 * np.median(v[target, keep, 2] - v[start, keep, 2])
                        )
                        if keep.any()
                        else None,
                    }
                )
            out["transfers"].append(
                {"first_frame": int(lo), "last_frame": int(hi), "hands": both}
            )
    (folder / "assessment.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=lambda k: k.item())
    )


def furniture(folder):
    s = json.loads((folder / "assessment.json").read_text())
    asset = json.loads((folder / "asset.json").read_text())
    episode = json.loads((folder / "episode.json").read_text())
    door = "final_deg" in s
    unit = "deg" if door else "mm"
    passed = bool(
        s["released"]
        and not s["arm_contact_samples"]
        and max(s["per_hand_samples"]) >= 3
        and (s["final_deg"] >= 30 if door else s["fraction"] >= 0.9)
    )
    return {
        "run": folder.name,
        "asset": asset["asset_id"],
        "task": episode["task"],
        "layout": episode["layout"],
        "seed": episode["seed"],
        "yaw_deg": round(asset["yaw_deg"], 2),
        "seconds": round(s["seconds"], 3),
        "unit": unit,
        "travel": round(s["travel_" + unit], 2),
        "after_release": round(s["final_" + unit], 2),
        "fraction": round(s["fraction"], 5),
        "contact_samples_left": s["per_hand_samples"][0],
        "contact_samples_right": s["per_hand_samples"][1],
        "simultaneous": s["four_pads_samples"],
        "released": s["released"],
        "arm_contact_samples": s["arm_contact_samples"],
        "pass": passed,
    }


def clothing(folder):
    s = json.loads((folder / "assessment.json").read_text())
    episode = json.loads((folder / "episode.json").read_text())
    row = {
        "run": folder.name,
        "layout": episode["layout"],
        "seed": episode["seed"],
        "pass": False,
    }
    if "incomplete" in s:
        row.update(reason=s["incomplete"])
        return row
    f = s["final_fold"]
    a = np.load(folder / "audit.npz")
    g = s["transfers"]
    dim = np.array(s["cloth_extent_mm"][-1])
    # A spread has opposite Y motion. The two side folds move both wrists
    # together. Only a later forward carry can count as the final fold.
    left = right = None
    forward = []

    def carried(t):
        return all(
            h["retained_nodes"] >= 1 and h["median_rise_mm"] >= 25 for h in t["hands"]
        )

    for t in g:
        move = a["tcp"][t["last_frame"]] - a["tcp"][t["first_frame"]]
        if left is None and (move[:, 1] < -25).all():
            left = t
        elif left is not None and right is None and (move[:, 1] > 25).all():
            right = t
        elif right is not None and (move[:, 0] > 100).all():
            forward.append(t)
    ordered = bool(forward)
    held = ordered and carried(left) and carried(right) and any(map(carried, forward))
    complete = not (folder / "agent_failed").exists()
    retracted = bool(np.all(a["grip"][-1] > 40) and np.all(a["tcp"][-1, :, 2] > 100))
    # The rest dimensions are for offline scoring only.
    from .patterns import cut

    rest = cut(ROOT, episode["layout"])[0]
    span = np.ptp(rest, axis=0) * 1000
    compact = (
        dim[0] <= 0.75 * span[0]
        and dim[1] <= 0.65 * span[1]
        and dim[0] * dim[1] <= 0.42 * span[0] * span[1]
        and dim[2] <= 90
    )
    tests = {
        "completed": complete,
        "retracted": retracted,
        "ordered": ordered,
        "held": held,
        "compact": compact,
        "released": f["checks"]["four_frames_unloaded"],
        "settled": f["checks"]["settled"],
        "above": f["checks"]["above_table"],
        "no_crossings": s["final_crossing_pairs"] == 0,
        "arms_clear": s["arm_contact_samples"] == 0,
    }
    row.update(
        seconds=round(s["seconds"], 3),
        grips=len(s["transfers"]),
        nodes=" / ".join(
            ",".join(str(h["retained_nodes"]) for h in u["hands"]) for u in g
        ),
        extent_mm="x".join(map(str, dim.round().astype(int))),
        **tests,
        front_mm=round(f["worst_xyz_mm"]["front"], 1),
        back_mm=round(f["worst_xyz_mm"]["back"], 1),
        strict=f["passed"],
        reason=" ".join(k for k, v in tests.items() if not v),
    )
    row["pass"] = all(tests.values())
    return row


def score(folder):
    try:
        report(folder)
    except ValueError as error:
        if str(error) not in (
            "incomplete fold",
            "Expected the open longitudinal strip before the collar fold.",
        ):
            raise
        (folder / "assessment.json").write_text(json.dumps({"incomplete": str(error)}))
    episode = json.loads((folder / "episode.json").read_text())
    result = clothing(folder) if episode["task"] == "x5_shirt" else furniture(folder)
    if (folder / "agent_failed").exists():
        result.update({"pass": False, "reason": "agent failed"})
    s = json.dumps(result, indent=2, default=lambda v: v.item())
    (folder / "verdict.json").write_text(s + "\n")
    print(s)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    score(parser.parse_args().folder)
