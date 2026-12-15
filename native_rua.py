"""RUA adapter for RoboDojo's single-environment ARX X5 Isaac Sim evaluator."""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

from native_assets import DOJO

SIDES = ("left", "right")


class PipeClient:
    """RUA handles policy I/O on the SSH pipe instead of an external WS server."""

    def __init__(self, *args, **kwargs):
        pass

    def call(self, func_name, **kwargs):
        if func_name != "reset":
            raise RuntimeError("unexpected policy call")

    def close(self):
        pass


def launch(choice):
    from env.camera_manager.capture.render_sync import add_zero_delay_kit_args
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(parser)
    kit = "--enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera --/renderer/multiGpu/enabled=false --/renderer/activeGpu=0 --/physics/cudaDevice=0"
    args = parser.parse_args(["--headless", "--enable_cameras", "--kit_args", kit])
    args.video = False
    add_zero_delay_kit_args(args)
    launcher = AppLauncher(args)

    # The upstream S3 routing file advertises an HTTP CDN. Use the same
    # distribution over TLS for the X5's built-in NVIDIA materials.
    import omni.client

    omni.client.set_s3_configuration(
        "https://omniverse-content-production.s3.us-west-2.amazonaws.com",
        bucket="omniverse-content-production",
        region="us-west-2",
        cloudfrontUrl="https://dcb18d6mfegct.cloudfront.net/",
        writeConfig=False,
    )
    from omegaconf import OmegaConf
    from src.eval_client import eval_env
    from task.RoboDojo import task_registry
    from utils.load_file import load_yaml
    from utils.pipeline_utils import process_config, process_randomization

    eval_env.WsModelClient = PipeClient
    cfg = DOJO / "env_cfg"
    ev = load_yaml(str(cfg / "arx_x5.yml"))
    ev.update(
        task_name=choice.task,
        num_envs=1,
        device_id=0,
        eval_batch=False,
        policy_name="RUA",
        seed=choice.seed,
        physx_monitor_enabled=False,
        eval_num=1,
    )
    config = {
        k: load_yaml(str(cfg / k / (ev["config"][k] + ".yml")))
        for k in ("sim", "scene", "camera", "robot")
    }
    config["sim"]["scene"]["num_envs"] = 1
    config["task_env"] = load_yaml(
        task_registry.task_config_path(str(DOJO / "task/RoboDojo/config"), choice.task)
    )
    config["eval_cfg"] = ev
    config["deploy_cfg"] = {
        "policy_name": "RUA",
        "port": 1,
        "host": "localhost",
        "protocol": "ws",
    }
    env_cfg, _ = process_config(
        process_randomization(OmegaConf.create(config)), task_name=choice.task
    )
    env_cfg.camera.default_frequency = ev["observation"]["collect_freq"]
    env_cfg.sim.seed = [0]
    # All RUA control goes through RoboDojo's joint action path. Skip warming
    # CuRobo's single- and multi-robot planners for unused EEF requests.
    for robot in env_cfg.robot.robots:
        robot.need_planner = False
    env = eval_env.create_eval_env(env_cfg, launcher.app)
    # Video files and episode reports are not streamed to operators.
    env._stream_vision = lambda *a, **kw: None
    idx = next(
        i
        for i, info in env.seed_manager.seed_info.items()
        if Path(info["scene_layout"]).name == Path(choice.path).name
    )
    return launcher, env, idx


class RobotPlan:
    """Reuse the X5 joint path generator. No object meshes or local physics steps."""

    def __init__(self, state):
        import mujoco as mj

        from x5 import X5
        from x5_scene import Z0, template

        class Kinematics(X5):
            def __init__(self):
                self.m = mj.MjModel.from_xml_string(template().decode())
                self.d = mj.MjData(self.m)
                self.ik = mj.MjData(self.m)
                self.links = [self.m.body(side + "link6").id for side in "LR"]
                self.current = None
                self.pose = np.zeros((2, 6))
                for i, side in enumerate(SIDES):
                    pos = state[side + "_ee_pose"]
                    delta = np.empty(3)
                    mj.mju_rotVecQuat(delta, np.array([0.145, 0, 0]), np.array(pos[3:]))
                    self.pose[i, :3] = np.round(
                        (delta + pos[:3] - [0, 0, Z0]) * 1000, 1
                    )
                    row = self.d.ctrl.reshape(2, 8)[i]
                    row[:6] = state[side + "_arm_joint_state"]
                    row[6:] = state[side + "_ee_joint_state"][0] * 0.054 - 0.01

        self.ik = Kinematics()
        self.mode = None

    def target(self):
        ctrl = self.ik.d.ctrl.reshape(2, 8)
        return np.column_stack(
            (ctrl[:, :6], np.clip((ctrl[:, 6] + 0.01) / 0.054, 0, 1))
        )

    def motions(self, actions):
        ik = self.ik
        saved = ik.pose.copy(), ik.d.ctrl.copy()
        targets = []
        try:
            for action in actions:
                ik.start(action)
                joints, path, n, total = ik.motion
                for step in range(10, total + 10, 10):
                    if n:
                        x = min(step / n, 1.0)
                        u = x * x * (3 - 2 * x) * (len(path) - 1)
                        h = min(len(path) - 2, int(u))
                        ik.d.ctrl[joints] = path[h] + (u - h) * (path[h + 1] - path[h])
                    targets.append(self.target())
                ik.current = None
        except (ValueError, np.linalg.LinAlgError) as exc:
            ik.pose[:], ik.d.ctrl[:] = saved
            ik.current = None
            raise ValueError from exc
        return targets

    def plan(self, msg):
        from policy_io import joint_target
        from x5 import commands

        if type(msg) is not dict:
            raise ValueError
        if not msg:
            return []
        if set(msg) == {"action"} and self.mode != "joint":
            path = self.motions(commands(msg["action"]))
            self.mode = "motion"
            return path
        if set(msg) == {"joint"} and self.mode != "motion":
            target = joint_target(msg["joint"], self.ik.m)
            ctrl = self.ik.d.ctrl.reshape(2, 8)
            ctrl[:, :6] += np.clip(target[:, :6] - ctrl[:, :6], -0.2, 0.2)
            ctrl[:, 6:] = target[:, 6, None] * 0.054 - 0.01
            self.mode = "joint"
            return [self.target()]
        if (
            set(msg) == {"wait"}
            and type(msg["wait"]) is int
            and 1 <= msg["wait"] <= 250
        ):
            return [self.target()] * msg["wait"]
        raise ValueError


def camera_state(env):
    from x5_scene import CAMS

    data = env.get_obs()
    vision = {k: np.ascontiguousarray(data["vision"][k]["color"]) for k in CAMS}
    state = {}
    for side in SIDES:
        for suffix in ("arm_joint_state", "ee_pose", "ee_joint_state"):
            key = f"{side}_{suffix}"
            state[key] = np.asarray(data["state"][key], dtype=float).tolist()
        robot = next(
            r for r in env.robot_manager.robot_list if r.arm_name == side + "_arm"
        )
        opening = env.robot_manager.get_end_effector_real_val(robot, env_idx_list=[0])[
            0
        ]
        state[side + "_gripper_width_m"] = float(np.sum(opening))
    return {"state": state, "vision": vision}


class NativePort:
    def __init__(self, choice, panel):
        import torch

        from catalog import SUITE
        from native_assets import ensure

        ensure()
        self.panel = panel
        self.instruction = SUITE[choice.task]["goal"] if panel else ""
        self.launcher, self.env, self.layout_idx = launch(choice)
        self.renderer = "Isaac Sim / " + torch.cuda.get_device_name(0)
        self.initialize_control()
        print("RUA_NATIVE_READY", self.renderer, flush=True)

    def initialize_control(self):
        from policy_io import pack

        env = self.env
        env.reset(seed=[self.layout_idx])
        # Match EvalEnv.run_eval up to its call to the external policy. An empty
        # set of checks would terminate an episode after its first 40 ms.
        env.run_reward()
        if hasattr(env, "get_score"):
            env.get_score()
        if env.end_flag[0]:
            raise RuntimeError("RoboDojo could not initialize this layout")
        if getattr(env, "interact", False) and hasattr(env, "query_support_arm_traj"):
            env.query_support_arm_traj(env_idx=0)
        self.seconds = 0.0
        obs = camera_state(env)
        self.cached = pack(obs, jpeg=self.panel)
        self.plan = RobotPlan(obs["state"])

    def request(self, msg):
        from policy_io import pack

        start = time.perf_counter()
        if self.panel and msg == {"operator": "restart"}:
            try:
                self.initialize_control()
            except Exception as exc:
                raise RuntimeError("native reset failed") from exc
            msg = {}
        if self.env.end_flag[0] and msg:
            raise ValueError
        targets = self.plan.plan(msg)
        # Only preflight validation errors are recoverable. Never continue after
        # a partially applied physics step or substitute a previous observation.
        if targets:
            try:
                for t in targets:
                    action = {}
                    for side, row in zip(SIDES, t, strict=True):
                        action[side + "_arm_joint_state"] = row[:6].tolist()
                        action[side + "_ee_joint_state"] = [float(row[6])]
                    self.env.take_action(action)
                    self.seconds += 0.04
                    if self.env.end_flag[0]:
                        break
                self.cached = pack(camera_state(self.env), jpeg=self.panel)
            except Exception as exc:
                raise RuntimeError("native action failed") from exc
        if not self.panel:
            return self.cached
        return {
            "observation": self.cached,
            "seconds": self.seconds,
            "compute_ms": (time.perf_counter() - start) * 1000,
            "instruction": self.instruction,
            "renderer": self.renderer,
        }

    def close(self):
        self.env.close()
        self.launcher.app.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task")
    parser.add_argument("seed", type=int)
    parser.add_argument("layout", type=int)
    parser.add_argument("--panel", action="store_true")
    args = parser.parse_args()
    sys.argv = sys.argv[:1]
    os.chdir(DOJO)
    from policy_io import serve
    from x5 import get_choice

    choice = get_choice(args.task, args.seed, args.layout)
    with os.fdopen(3, "w") as output:
        os.set_inheritable(3, False)
        serve(choice, port=NativePort(choice, args.panel), output=output)


if __name__ == "__main__":
    main()
