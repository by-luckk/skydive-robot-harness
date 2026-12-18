"""NeDO cloth. All simulation coordinates here use metres with Y up."""

import xml.etree.ElementTree as ET
from dataclasses import replace

import mujoco as mj
import numpy as np
import trimesh

from x5_scene import Z0


def gpu(x, dtype=None):
    import torch

    return torch.tensor(
        np.ascontiguousarray(x), device="cuda", dtype=dtype or torch.float32
    )


def yup(v):
    return v[..., [0, 2, 1]] * [1, 1, -1]


class Garment:
    def __init__(self, root, num, xml, seed=0, *, replay_nodes=None):
        self.root = root
        from .patterns import cut, release

        self.v, self.f, rgba = cut(root, num)
        # Conforming half-edge spacing. A pad misses triangles on the coarser
        # originals. Only the offline player needs the old vertex count.
        if replay_nodes != len(self.v):
            self.v, self.f = trimesh.remesh.subdivide(self.v, self.f)
        if replay_nodes is not None and len(self.v) != replay_nodes:
            raise ValueError("cloth topology mismatch")
        self.initial, self.warmup = release(self.v, seed, num)
        ET.SubElement(
            xml.find("asset"),
            "mesh",
            name="fabric",
            vertex=" ".join(map(str, self.v.ravel())),
            face=" ".join(map(str, self.f.ravel())),
            inertia="shell",
            maxhullvert="32",
        )
        ET.SubElement(
            xml.find("worldbody"),
            "geom",
            name="fabric",
            type="mesh",
            mesh="fabric",
            pos=f"0 0 {Z0}",
            rgba=rgba,
            contype="0",
            conaffinity="0",
            group="2",
        )

    def init(self, s):
        # Replay consumes saved vertex positions. Keep the CUDA runtime and
        # learned optimizer exclusive to physical rollouts.
        import torch
        from nedo.config import inference_weights, load_checkpoint, load_config
        from nedo.model import ModelBuilder
        from nedo.nn.network import LearnedOptimizer
        from nedo.solver.solver import Solver
        from nedo.state import Control, State

        self._control = Control
        w = inference_weights(
            load_checkpoint(self.root / "nedo/checkpoints/2026-12-08.pt")
        )
        net = LearnedOptimizer(**w["config"]["network"]).cuda().eval()
        net.load_state_dict(w["network"])
        cfg = load_config(self.root / "nedo/config.yaml")
        mat = replace(
            cfg.material,
            density=0.19,
            tri_ke=44.0,
            tri_ka=55.0,
            edge_ke=0.000007,
            friction=0.68,
            cloth_friction=0.33,
        )
        phy = replace(
            cfg.physics,
            dt=0.004,
            cloth_contact_radius=0.00093,
            body_contact_radius=0.0016,
            body_contact_stiffness=680.0,
            damping_rate=3.0,
        )
        solver = replace(cfg.solver, iterations=13, filter_rings=1, query_radius=0.008)
        x = gpu(yup(self.v))
        model = ModelBuilder(x, gpu(self.f, torch.long)).build(mat, phy, filter_rings=1)
        self.state = State(gpu(yup(self.initial)), torch.zeros_like(x))
        self.boxes = [
            trimesh.creation.box(extents=2 * s.m.geom_size[s.m.geom("table").id])
        ]
        for j in range(4):
            # A bevel at the tip and side edges reduces snagging on release.
            pad = trimesh.convex.convex_hull(
                np.array(
                    [
                        (x, y * sy, z * sz)
                        for x, w, h in [
                            (-19, 4.5, 8),
                            (16, 4.5, 8),
                            (18, 3.8, 7),
                            (19, 2.7, 6),
                        ]
                        for y, z in [(w, h), (w - 1, h + 1)]
                        for sy in [-1, 1]
                        for sz in [-1, 1]
                    ]
                )
                * 0.001
            )
            pad.apply_translation([-0.0115, 0.003 * (-1) ** j, 0])
            self.boxes.append(pad)
        self.ids = [s.m.geom("table").id, *s.pads]
        offsets = np.cumsum([0] + [len(b.vertices) for b in self.boxes])
        faces = np.concatenate(
            [box.faces + offsets[i] for i, box in enumerate(self.boxes)]
        )
        self.solver = Solver(model, net, gpu(faces, torch.long), config=solver)
        self.prev = self.body(s)

    def body(self, s):
        v = np.concatenate(
            [
                b.vertices @ s.d.geom_xmat[i].reshape(3, 3).T + s.d.geom_xpos[i]
                for b, i in zip(self.boxes, self.ids)
            ]
        )
        return gpu(yup(v - [0, 0, Z0]))

    def step(self, s):
        new = self.body(s)
        self.solver.step(
            self.state, self._control(self.prev, new), compute_energy=False
        )
        self.prev = new

    def xyz(self):
        return self.state.positions.cpu().numpy()[:, [0, 2, 1]] * [1, -1, 1]

    def trace(self):
        return {"xyz": self.xyz().astype("f")}

    def draw(self, s, r):
        m = s.m
        mid = m.mesh("fabric").id
        g = m.geom("fabric").id
        mj.mj_forward(m, s.d)
        v = (self.xyz() + [0, 0, Z0] - s.d.geom_xpos[g]) @ s.d.geom_xmat[g].reshape(
            3, 3
        )
        start = m.mesh_vertadr[mid]
        m.mesh_vert[start : start + len(v)] = v
        f = m.mesh_face[m.mesh_faceadr[mid] : m.mesh_faceadr[mid] + len(self.f)]
        u = v[f]
        n = np.cross(u[:, 1] - u[:, 0], u[:, 2] - u[:, 0])
        normals = np.zeros_like(v)
        for k in range(3):
            np.add.at(normals, f[:, k], n)
        normals /= np.maximum(1e-12, np.linalg.norm(normals, axis=1, keepdims=True))
        j = m.mesh_normaladr[mid]
        m.mesh_normal[j : j + len(v)] = normals
        r._gl_context.make_current()
        mj.mjr_uploadMesh(m, r._mjr_context, mid)
