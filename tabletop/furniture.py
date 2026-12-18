"""Operator-side furniture scene construction. The policy never imports this module."""

import json
import xml.etree.ElementTree as ET

import numpy as np

from x5_scene import Z0, vec


def turn(deg):
    u = np.radians(deg) * 0.5
    return vec([np.cos(u), 0, 0, np.sin(u)])


def swing(index):
    # Width, catch height, grip length, pull radius, opening side, material.
    w, h, length, r, sign, rgba = [
        (0.47, 0.156, 0.225, 0.007, 1, ".73 .49 .29 1"),
        (0.51, 0.176, 0.215, 0.009, -1, ".65 .73 .75 1"),
        (0.43, 0.13, 0.186, 0.008, 1, ".75 .66 .49 1"),
        (0.55, 0.193, 0.241, 0.010, -1, ".41 .57 .69 1"),
    ][index]
    base = ET.Element("body", name="cabinet")

    def box(node, name, p, size, color=rgba):
        ET.SubElement(
            node,
            "geom",
            name=name,
            type="box",
            pos=vec(p),
            size=vec(size),
            rgba=color,
            density="390",
        )

    box(base, "back", [0, 0.244, 0.29], [w / 2, 0.009, 0.29])
    for i, d in enumerate([-1, 1]):
        box(base, f"wall{i}", [d * (w / 2 - 0.01), 0.13, 0.29], [0.01, 0.105, 0.29])
        box(base, f"shelf{i}", [0, 0.13, 0.29 + d * 0.276], [w / 2, 0.105, 0.014])
    part = ET.SubElement(base, "body", name="door", pos=vec([-sign * w / 2, 0, 0]))
    angle = np.radians(52)
    ET.SubElement(
        part,
        "joint",
        name="swing",
        type="hinge",
        axis=vec([0, 0, -sign]),
        range=vec([0, angle]),
        damping=".35",
        frictionloss=".06",
        armature=".018",
    )
    box(part, "panel", [sign * w / 2, 0, 0.29], [w / 2, 0.01, 0.288])
    black = ".1 .12 .14 1"
    center = sign * (w - 0.045 - length / 2)
    for i, d in enumerate([-1, 1]):
        ET.SubElement(
            part,
            "geom",
            name=f"hinge{i}",
            type="cylinder",
            size=".012 .042",
            pos=vec([0, -0.007, 0.29 + d * 0.18]),
            rgba=black,
        )
        box(
            part,
            f"handle_post{i}",
            [center + d * (length / 2 - 0.014), -0.026, 0.32 + h],
            [0.005, 0.016, 0.005],
            black,
        )
    ET.SubElement(
        part,
        "geom",
        name="handle_bar",
        type="cylinder",
        size=vec([r, length / 2]),
        pos=vec([center, -0.042, 0.32 + h]),
        quat=".70710678 0 .70710678 0",
        rgba=black,
    )
    return base, {"asset_id": f"Swing{index}", "travel_rad": float(angle)}


def install(root, world, choice):
    for g in world.findall("geom")[:2]:
        g.set("pos", vec([0, -0.55, Z0 - 0.025]))
        g.set("size", ".7 .06 .025")
    n = choice.number
    rng = np.random.default_rng(9421 + 401 * choice.seed + n)
    yaw = 0.0
    if choice.seed:
        yaw = float(rng.uniform(6, 16)) * (1 if choice.seed % 2 else -1)
    if choice.task == "x5_door":
        cabinet, meta = swing(n)
        # The fixed body is near the work surface with the hinge inside the camera view.
        cabinet.set("pos", vec([rng.uniform(-0.02, 0.02), 0.156, Z0 - 0.32]))
        cabinet.set("quat", turn(yaw))
    else:
        files = sorted(
            (root / "drawer_mjcf").glob("*/*/cabinet.xml"),
            key=lambda f: (f.parent.name != "Fixture006", str(f)),
        )
        if len(files) != 64:
            raise ValueError(
                "Expected 64 drawers. Run python -m tabletop.prepare drawers first."
            )
        path = files[n]
        meta = json.loads((path.parent / "metadata.json").read_text())
        cabinet = ET.parse(path).find("worldbody/body")
        cabinet.set("quat", turn(yaw - 90))
        if choice.seed:
            # Set cabinet stand height and position once during scene creation.
            u = np.deg2rad(yaw)
            a, b, c = meta["handle_center_closed_world"]
            x, y = rng.uniform(-0.062, 0.062), rng.uniform(0.094, 0.134)
            cabinet.set(
                "pos",
                vec(
                    [
                        x - b * np.cos(u) - a * np.sin(u),
                        y - b * np.sin(u) + a * np.cos(u),
                        Z0 + rng.uniform(0.116, 0.182) - c,
                    ]
                ),
            )
        else:
            cabinet.set("pos", vec([0, 0.408, Z0 - 0.32]))
    for g in cabinet.iter("geom"):
        g.set("friction", ".65 .01 .001")
        g.set("solimp", ".95 .99 .001")
        g.set("solref", ".008 1")
    world.append(cabinet)
    meta["yaw_deg"] = yaw
    floor = float(cabinet.get("pos").split()[2])
    ET.SubElement(
        world,
        "geom",
        type="box",
        size="1 1 .02",
        pos=vec([0, 0, floor - 0.02]),
        rgba=".46 .48 .51 1",
    )
    return meta
