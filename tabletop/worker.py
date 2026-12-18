"""MuJoCo worker. No task metadata on the policy stream."""

import argparse
import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np

from policy_io import joint_target, pack, serve
from x5_scene import Z0, vec

from .rig import Cameras, Rig
from .scene import template
from .tasks import ROOT, SPECIAL, get_choice


class Bench(Rig):
    def __init__(self, choice, log=None, *, replay_nodes=None, asset_root=ROOT):
        if replay_nodes is not None and log is not None:
            raise ValueError("A replay must not write simulation evidence")
        self.choice = choice
        self.cloth = None
        self.log = log
        self.trace = []
        xml = ET.fromstring(template())
        world = xml.find("worldbody")
        for g in world.findall("geom")[:2]:
            pos = np.fromstring(g.get("pos"), sep=" ")
            pos[2] += Z0
            g.set("pos", vec(pos))
        if choice.task in ("x5_drawer", "x5_door"):
            from .furniture import install

            self.meta = install(asset_root, world, choice)
        else:
            from .solver import Garment

            self.cloth = Garment(
                asset_root, choice.number, xml, choice.seed, replay_nodes=replay_nodes
            )
        self.m = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
        self.d = mj.MjData(self.m)
        self.ik = mj.MjData(self.m)
        self.sites = [self.m.site(s + "tcp").id for s in "LR"]
        self.links = [self.m.body(s + "link6").id for s in "LR"]
        self.reset()
        self.pads = np.array(
            [
                i
                for i, b in enumerate(self.m.geom_bodyid)
                if self.m.body(b).name[1:] in ("link7", "link8")
                and self.m.geom_group[i] == 3
                and self.m.geom_type[i] == mj.mjtGeom.mjGEOM_BOX
            ]
        )
        self.tick_no = 0
        if self.cloth and replay_nodes is None:
            self.cloth.init(self)
            self.advance(self.cloth.warmup)
        self.trace.clear()
        self.record()

    def physics(self):
        super().physics()
        self.tick_no += 1
        if self.cloth:
            self.cloth.step(self)
        if self.log and self.tick_no % 10 == 0:
            self.record()

    def record(self):
        if not self.log:
            return
        mj.mj_forward(self.m, self.d)
        hits = np.zeros(4)
        for k, c in enumerate(self.d.contact):
            for i, p in enumerate(self.pads):
                if p in c.geom and "handle" in str(
                    self.m.geom(int(sum(c.geom) - p)).name
                ):
                    force = np.empty(6)
                    mj.mj_contactForce(self.m, self.d, k, force)
                    hits[i] += force[0]
        pair = [
            tuple(self.m.body(self.m.geom_bodyid[g]).name[:1] for g in c.geom)
            for c in self.d.contact
        ]
        self.trace.append(
            dict(
                between=sum(set(k) == {"L", "R"} for k in pair),
                pad_pos=self.d.geom_xpos[self.pads].copy(),
                pad_rot=self.d.geom_xmat[self.pads].copy(),
                t=self.d.time,
                q=self.d.qpos.copy(),
                tcp=self.tcp(),
                grip=self.gaps(),
                ctrl=self.d.ctrl.copy(),
                hits=hits,
                **(self.cloth.trace() if self.cloth else {}),
            )
        )

    def save(self):
        if self.log:
            self.record()
            (self.log / "episode.json").write_text(
                json.dumps(
                    {
                        "task": self.choice.task,
                        "seed": self.choice.seed,
                        "layout": self.choice.number,
                    }
                )
            )
            np.savez_compressed(
                self.log / "audit.npz",
                **{k: np.stack([a[k] for a in self.trace]) for k in self.trace[0]},
            )
            if not self.cloth:
                (self.log / "asset.json").write_text(json.dumps(self.meta))


class Lens(Cameras):
    def observe(self):
        if self.sim.cloth:
            self.sim.cloth.draw(self.sim, self.renderer)
        return super().observe()


class Port:
    """The RGB policy can read, wait, or submit a bounded joint path."""

    def __init__(self, choice, log):
        self.sim = Bench(choice, log)
        self.cameras = Lens(self.sim)
        self._cached = None
        if log:
            from OpenGL import GL

            renderer = GL.glGetString(GL.GL_RENDERER)
            (log / "renderer.txt").write_text(
                renderer.decode() if renderer else "unknown"
            )

    def request(self, msg):
        if type(msg) is not dict:
            raise ValueError
        s = self.sim
        if set(msg) == {"path"}:
            seq = msg["path"]
            if type(seq) != list or not 1 <= len(seq) <= 10:
                raise ValueError
            # Validate the entire batch before modifying the simulation.
            batch = [joint_target(row, s.m) for row in seq]
            for a in batch:
                prev = s.d.ctrl.reshape(2, 8).copy()
                goal = prev.copy()
                goal[:, :6] += np.clip(a[:, :6] - prev[:, :6], -0.2, 0.2)
                goal[:, 6:] = a[:, 6, None] * 0.054 - 0.01
                for k in range(1, 11):
                    s.d.ctrl[:] = (prev + (goal - prev) * k / 10).ravel()
                    s.advance(1)
        elif (
            set(msg) == {"wait"}
            and type(msg["wait"]) is int
            and 1 <= msg["wait"] <= 250
        ):
            s.advance(10 * msg["wait"])
        elif msg:
            raise ValueError
        if msg or self._cached is None:
            self._cached = pack(self.cameras.observe())
        return self._cached

    def close(self):
        self.cameras.close()
        self.sim.save()


if __name__ == "__main__":
    output = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=SPECIAL)
    p.add_argument("seed", type=int)
    p.add_argument("layout", type=int)
    p.add_argument("--audit", type=Path)
    a = p.parse_args()
    if a.audit:
        a.audit.mkdir(parents=True, exist_ok=False)
    choice = get_choice(a.task, a.seed, a.layout)
    serve(choice, port=Port(choice, a.audit), output=output)
