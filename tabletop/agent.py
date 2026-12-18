"""Reference X5 client. Only a language instruction and validated RGB/proprio cross the pipe."""

import base64
import io
import json
import sys
from contextlib import redirect_stdout

import numpy as np
from PIL import Image

from policy_io import safe_observation

from . import policy as textile_policy


def main():
    pipe = sys.stdout

    def request(msg):
        print(
            json.dumps(msg, separators=(",", ":"), allow_nan=False),
            file=pipe,
            flush=True,
        )
        obs = json.loads(sys.stdin.readline())
        for key, png in obs["vision"].items():
            with Image.open(
                io.BytesIO(base64.b64decode(png, validate=True)), formats=["PNG"]
            ) as img:
                obs["vision"][key] = np.asarray(img)
        return safe_observation(obs)

    with redirect_stdout(sys.stderr):
        goal = sys.stdin.readline().strip()
        if "下摆" in goal and "领口" in goal:
            policy = textile_policy.shirt
        elif "柜门" in goal:
            policy = textile_policy.door
        elif "拉开抽屉" in goal:
            policy = textile_policy.drawer
        else:
            raise ValueError("unsupported instruction")
        policy(textile_policy.Arms(request))


if __name__ == "__main__":
    main()
