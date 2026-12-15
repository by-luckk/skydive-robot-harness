"""Replay Skydive's recorded Isaac observations on their real wall-clock timeline.

Usage: ./reproduce movie RUN_ID
Each argument names a run in results/sky-isaac, or is a path to a run directory.
Only the clock advances between saved screenshots. There is no motion synthesis.
"""

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import av
from PIL import Image, ImageDraw, ImageFont, ImageOps

HERE = Path(__file__).resolve().parent
BASE = HERE / "results/sky-isaac"


MS = Fraction(1, 1000)
BEIJING = timezone(timedelta(hours=8))
WIDTH, HEIGHT, PANEL = 1920, 1080, 962
MINT, SKY, AMBER, WHITE = "#76efc6", "#85d9ff", "#ffcb80", "#e8f2ff"


def timeline(root):
    events = [
        json.loads(row)
        for row in (root / "events.jsonl").read_text().splitlines()
        if row.strip()
    ]
    present = next((e for e in events if e["event"] == "present"), None)
    end = next((e for e in events if e["event"] in ("end", "interrupted")), None)
    if not present or not end:
        raise ValueError("缺少任务呈现或结束事件")
    request = root / "request.json"
    req = (
        json.loads(request.read_text()).get("request_ms") if request.exists() else None
    )
    start, stop = int(req if req is not None else present["ms"]), end["ms"]
    if stop <= start:
        raise ValueError("结束时间须晚于计时起点")
    # Screenshot names use the UI submission count, not the worker message index.
    # Invalid submissions can advance the former without advancing the latter.
    states = {}
    cmd, picture, missing = "", None, False
    for event in events:
        kind = event["event"]
        if kind not in ("ready", "submit") or event["ms"] >= stop:
            continue
        n = event["count"]
        if kind == "submit":
            cmd = event["cmd"]
            status = "提交结束指令" if cmd in ("DONE", "STOP") else "动作已提交"
            tag = "busy"
        else:
            detail = event.get("detail", "")
            status = "未执行" if "无效" in detail or "未执行" in detail else "等待输入"
            tag = "ready"
        path = root / f"{n:02}-{tag}.jpg"
        missing = not path.is_file()
        if missing:
            print(f"{path} 缺帧，保持上一帧", file=sys.stderr)
        else:
            picture = path
        states[max(start, event["ms"])] = picture, n, status, cmd, missing
    if picture is None:
        raise ValueError("没有可用的界面观测帧")
    # The first ready shot represents the scene just drawn by the present event.
    first = root / "00-ready.jpg"
    if first.exists():
        states.setdefault(max(start, present["ms"]), (first, 0, "等待输入", "", False))
    states.setdefault(start, (None, 0, "等待首帧", "", False))
    return start, stop, states, "请求" if req is not None else "呈现"


@lru_cache(None)
def font(size, mono):
    name = "Menlo" if mono else "Hiragino Sans GB"
    if sys.platform == "darwin":
        return ImageFont.truetype(
            f"/System/Library/Fonts/{name}.ttc", size, index=int(mono)
        )
    return ImageFont.truetype(
        "DejaVuSansMono.ttf" if mono else "NotoSansCJK-Regular.ttc", size
    )


def background(path):
    image = Image.new("RGB", (WIDTH, HEIGHT), "#081421")
    if path:
        with Image.open(path) as raw:
            shot = ImageOps.contain(
                raw.convert("RGB"), (WIDTH, PANEL), Image.Resampling.LANCZOS
            )
        image.paste(shot, ((WIDTH - shot.width) // 2, (PANEL - shot.height) // 2))
    return image


def annotate(bg, state, t, start, stop, origin):
    _, n, status, cmd, missing = state
    image = bg.copy()
    draw = ImageDraw.Draw(image)

    def text(x, y, label, size, color, mono=False):
        draw.text((x, y), label, font=font(size, mono), fill=color, anchor="lm")

    draw.rectangle((0, PANEL, WIDTH, PANEL + 3), fill="#2e455e")
    draw.rectangle(
        (0, PANEL, WIDTH * (t - start) // (stop - start), PANEL + 3), fill=MINT
    )
    text(36, 998, "SKYDIVE / X5", 23, MINT, True)
    text(36, 1043, "观测帧回放", 24, WHITE)
    text(310, 998, f"自{origin}起  /  总时长", 21, SKY)
    text(
        310,
        1043,
        f"{(t - start) / 1000:.3f} / {(stop - start) / 1000:.3f} s",
        25,
        WHITE,
        True,
    )
    text(741, 998, "北京时间", 21, SKY)
    text(
        741,
        1043,
        datetime.fromtimestamp(t / 1000, BEIJING).strftime("%H:%M:%S.%f")[:-3],
        25,
        WHITE,
        True,
    )
    text(1040, 998, f"第 {n} 次提交" if n else "开始", 21, SKY)
    text(1040, 1043, status, 24, MINT if status == "等待输入" else AMBER)
    text(
        1260,
        998,
        "最近指令" + ("    ·    缺帧，沿用上一画面" if missing else ""),
        21,
        SKY,
    )
    text(
        1260,
        1043,
        cmd if len(cmd) <= 35 else cmd[:32] + "...",
        29,
        WHITE,
        cmd.isascii(),
    )
    return image


def encode(root):
    start, stop, states, origin = timeline(root)
    ticks = sorted(set(range(start, stop, 100)) | states.keys())
    durations = {a - start: b - a for a, b in zip(ticks, ticks[1:] + [stop])}
    partial, output = root / "replay.partial.mp4", root / "replay.mp4"
    options = {
        "movflags": "+faststart",
        "video_track_timescale": "1000",
        "movie_timescale": "1000",
    }
    with av.open(str(partial), "w", options=options) as mux:
        mux.metadata["title"] = f"Skydive × X5  ·  {root.name}  ·  观测帧回放"
        stream = mux.add_stream("libx264", rate=10)
        codec = stream.codec_context
        codec.width, codec.height, codec.pix_fmt = WIDTH, HEIGHT, "yuv420p"
        stream.time_base = codec.time_base = MS
        codec.max_b_frames = 0
        codec.thread_count = 4
        codec.options = {
            "crf": "17",
            "preset": "veryfast",
            "forced-idr": "1",
            "g": "30",
        }

        def write(packets):
            for packet in packets:
                packet.duration = durations[packet.pts]
                mux.mux(packet)

        for t in ticks:
            if t in states:
                state = states[t]
                bg = background(state[0])
            frame = av.VideoFrame.from_image(
                annotate(bg, state, t, start, stop, origin)
            )
            frame.pts, frame.time_base = t - start, MS
            if t in states:
                frame.pict_type = av.video.frame.PictureType.I
            write(stream.encode(frame))
        write(stream.encode())
    with av.open(str(partial)) as check:
        st = check.streams.video[0]
        if st.time_base != MS or st.duration != stop - start or st.frames != len(ticks):
            raise RuntimeError("回放时间与事件日志不符")
        if not {t - start for t in states} <= {
            p.pts for p in check.demux(st) if p.is_keyframe
        }:
            raise RuntimeError("动作或观测缺少关键帧")
    partial.replace(output)
    print(f"{output}  {(stop - start) / 1000:.3f} s  {len(ticks)} frames", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    failed = False
    for run in parser.parse_args().runs:
        try:
            encode(run if run.is_dir() else BASE / run)
        except (OSError, ValueError, RuntimeError) as error:
            print(f"{run}  {error}", file=sys.stderr)
            failed = True
    sys.exit(int(failed))
