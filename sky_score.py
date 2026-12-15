"""Private single-episode RoboDojo score journal. Start with run_sky_score.sh."""

import json
import os
import re
import select
import subprocess
import sys
import time
from pathlib import Path


def finalize(env):
    """Match the terminal checks and score of EvalEnv.run_eval for slot zero."""
    if 0 in env.unstable_envs:
        return {"valid": False, "success": None, "score": None, "reason": "unstable"}
    if not env.end_flag[0]:
        # An active slot's success=True is an initial sentinel, not a result.
        rewards = env.reward_manager.get_reward(final_check=True, env_idx_list=[0])
        env.end_flag[0] = True
        env.success[0] = rewards[0] > 1 - 1e-3
        reason = "policy_eof"
    elif env.success[0]:
        reason = "success"
    elif env.take_action_cnt[0] >= env.step_lim:
        reason = "step_limit"
    else:
        reason = "failure"
    success = bool(env.success[0])
    score = 1.0 if success else 0.0
    if hasattr(env.reward_manager, "get_score"):
        scores = env.reward_manager.get_score(reward_lst=[float(success)])
        if not success and scores is not None:
            score = float(scores[0]) / 100.0
    return {"valid": True, "success": success, "score": score, "reason": reason}


def episode(run_id, task, seed, layout):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,100}", run_id):
        raise ValueError("invalid run id")
    import native_rua

    if os.getenv("SKY_MOTION") == "1":
        import sky_motion

        native_rua.RobotPlan = sky_motion.SkyPlan

    path = Path(__file__).resolve().parent / "native/logs/sky" / (run_id + ".jsonl")
    with path.open("x", buffering=1) as journal:

        def log(event, **kw):
            row = dict(event=event, run_id=run_id, utc_ms=time.time_ns() // 10**6, **kw)
            print(json.dumps(row, allow_nan=False), file=journal, flush=True)

        class ScoredPort(native_rua.NativePort):
            def __init__(self, choice, panel):
                if panel:
                    raise ValueError("policy mode only")
                super().__init__(choice, False)
                self.record("ready", renderer=self.renderer)

            def record(self, event, **kw):
                env = self.env
                log(
                    event,
                    steps=int(env.take_action_cnt[0]),
                    step_limit=int(env.step_lim),
                    end_flag=bool(env.end_flag[0]),
                    **kw,
                )

            def request(self, msg):
                try:
                    result = super().request(msg)
                except ValueError:
                    self.record("rejected")
                    raise
                self.record("request")
                return result

            def close(self):
                try:
                    if sys.exc_info()[0] is None:
                        self.record("final", **finalize(self.env))
                    else:
                        self.record("abort", valid=False)
                finally:
                    super().close()

        log(
            "start",
            task=task,
            seed=int(seed),
            layout=int(layout),
            motion=native_rua.RobotPlan.__name__,
        )
        native_rua.NativePort = ScoredPort
        sys.argv = [sys.argv[0], task, seed, layout]
        native_rua.main()


def watch(args):
    """As in watch_isaac.py, reap only this session if SSH drops during startup."""
    pipe = select.poll()
    pipe.register(3, select.POLLERR | select.POLLHUP)
    with subprocess.Popen(
        [sys.executable, "-u", __file__, "--episode", *args], pass_fds=(3,)
    ) as sim:
        while sim.poll() is None:
            if pipe.poll(500):
                try:
                    return sim.wait(timeout=6)
                except subprocess.TimeoutExpired:
                    sim.kill()
                    return sim.wait()
        return sim.returncode


if __name__ == "__main__":
    if sys.argv[1] == "--episode":
        episode(*sys.argv[2:])
    else:
        sys.exit(watch(sys.argv[1:]))
