"""Simulation-side X5 state, stepping and synchronized cameras."""

import mujoco as mj
import numpy as np

from x5 import X5
from x5_scene import CAMS, HEIGHT, WIDTH, Z0

from .scene import SUBSTEPS


class Rig(X5):
    def reset(self):
        mj.mj_resetData(self.m, self.d)
        mj.mj_resetData(self.m, self.ik)
        self.current = None
        self.d.qpos[:16] = self.d.ctrl[:] = ([0.0] * 6 + [0.044, 0.044]) * 2
        mj.mj_step(self.m, self.d, nstep=SUBSTEPS * 50)
        mj.mj_forward(self.m, self.d)

    def tcp(self):
        return (self.d.site_xpos[self.sites] - [0, 0, Z0]) * 1000

    def gaps(self):
        return self.d.qpos[:16].reshape(2, 8)[:, 6:].sum(1) * 1000

    def state(self):
        # Construct new data, never expose a view of the simulator's full arrays.
        result = {}
        for i, side in enumerate(("left", "right")):
            bid = self.links[i]
            result[side + "_arm_joint_state"] = self.d.qpos[8 * i : 8 * i + 6].tolist()
            result[side + "_ee_pose"] = np.r_[
                self.d.xpos[bid], self.d.xquat[bid]
            ].tolist()
            result[side + "_ee_joint_state"] = [
                float(np.clip((self.d.ctrl[i * 8 + 6] + 0.01) / 0.054, 0.0, 1.0))
            ]
            result[side + "_gripper_width_m"] = float(self.gaps()[i] * 0.001)
        return result

    def advance(self, steps):
        for _ in range(steps):
            self.physics()

    def physics(self):
        mj.mj_step(self.m, self.d, nstep=SUBSTEPS)


class Cameras:
    """The policy cannot request a viewpoint. One timestamp for all three RGB arrays."""

    def __init__(self, sim):
        self.sim = sim
        assert tuple(sim.m.camera(i).name for i in range(sim.m.ncam)) == CAMS
        self.opt = mj.MjvOption()
        self.opt.geomgroup[3] = 0
        self.renderer = mj.Renderer(sim.m, width=WIDTH, height=HEIGHT)

    def observe(self):
        sim = self.sim
        mj.mj_forward(sim.m, sim.d)
        vision = {}
        for i, name in enumerate(CAMS):
            sim.m.vis.map.znear = 0.005 if i == 0 else 0.0001
            self.renderer.update_scene(sim.d, camera=name, scene_option=self.opt)
            self.renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
            vision[name] = self.renderer.render().copy()
        return {"vision": vision, "state": sim.state()}

    def close(self):
        self.renderer.close()
