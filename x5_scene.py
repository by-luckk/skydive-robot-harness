"""Robot-only X5 kinematics. The visual meshes are not needed for Jacobian IK."""

import xml.etree.ElementTree as ET
from functools import lru_cache

import mujoco as mj
import numpy as np

from native_assets import ASSETS

Z0 = 0.765
CAMS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
WIDTH, HEIGHT = 640, 480
DT = 0.004
add = ET.SubElement


def vec(values):
    return " ".join(f"{v:.8g}" for v in values)


def make_arm(xml, urdf, meshes, i):
    side = "LR"[i]
    act = xml.find("actuator")
    bodies = {}
    for name in meshes:
        base = name == "base_link"
        link = urdf.find(f"link[@name='{name}']")
        if base:
            part = add(
                xml.find("worldbody"),
                "body",
                name=side + name,
                pos=vec([(-0.3, 0.3)[i], -0.45, Z0]),
                quat="1 0 0 1",
            )
        else:
            joint = next(
                j for j in urdf.findall("joint") if j.find("child").get("link") == name
            )
            parent = bodies[joint.find("parent").get("link")]
            origin = joint.find("origin")
            q = np.empty(4)
            mj.mju_euler2Quat(q, np.fromstring(origin.get("rpy"), sep=" "), "XYZ")
            part = add(
                parent,
                "body",
                name=side + name,
                pos=origin.get("xyz"),
                quat=vec(q),
                gravcomp="1",
            )
            if joint.get("type") != "fixed":
                slide = joint.get("type") == "prismatic"
                key = side + joint.get("name")
                lim = joint.find("limit")
                add(
                    part,
                    "joint",
                    type="slide" if slide else "hinge",
                    name=key,
                    axis=joint.find("axis").get("xyz"),
                    range=lim.get("lower") + " " + lim.get("upper"),
                    armature="0" if slide else ".01",
                )
                inert = link.find("inertial")
                tensor = inert.find("inertia")
                add(
                    part,
                    "inertial",
                    mass=inert.find("mass").get("value"),
                    pos=inert.find("origin").get("xyz"),
                    fullinertia=" ".join(
                        tensor.get(k)
                        for k in ["ixx", "iyy", "izz", "ixy", "ixz", "iyz"]
                    ),
                )
                add(
                    act,
                    "position",
                    joint=key,
                    forcerange="-100 100",
                    kp="2300" if slide else "4400",
                    kv="100" if slide else "40",
                )
        bodies[name] = part


@lru_cache(maxsize=1)
def template():
    xml = ET.fromstring(
        '<mujoco><compiler angle="radian" eulerseq="xyz" balanceinertia="true"/><actuator/><worldbody/></mujoco>'
    )
    urdf = ET.parse(ASSETS / "Robots/x5/X5A.urdf").getroot()
    links = [
        "base_link",
        "link1",
        "link2",
        "link3",
        "link4",
        "link5",
        "link6",
        "camera_base",
        "camera",
        "link7",
        "link8",
    ]
    for i in range(2):
        make_arm(xml, urdf, links, i)
    return ET.tostring(xml)
