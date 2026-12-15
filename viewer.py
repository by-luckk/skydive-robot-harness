"""Offline viewer for a new native replay. Show only actual returned frames."""

import json
from html import escape
from pathlib import Path


def render(folder, final):
    frames = []
    sent = {}
    for line in (folder / "events.jsonl").read_text().splitlines():
        e = json.loads(line)
        if e["event"] == "send":
            sent[e["n"]] = e["msg"]
        if e["event"] == "recv":
            n = e["n"]
            frames.append(
                [
                    f"{n:02d}",
                    json.dumps(sent[n], ensure_ascii=False)
                    if n
                    else "Initial observation",
                ]
            )
    if not frames:
        raise ValueError("No observations")
    state = "passed" if final["success"] else "failed"
    report = f"""{escape(folder.name)} · {state} · {final["score"] * 100:g}/100 · {final["steps"]} steps"""
    html = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Native replay | skydive-robot-harness</title>
<style>
body{font:16px system-ui;color:#e4edf6;background:#101923;margin:4vw auto;padding:0 3vw;max-width:1080px}
p,small{color:#9eafc4}h1{font-size:clamp(1.2rem,3vw,2rem);overflow-wrap:anywhere}
section{display:grid;grid-template-columns:2fr 1fr;gap:6px}
#head{grid-row:span 2}img{width:100%;background:#182537}
input{width:100%;accent-color:#6fe9cb;margin:1.4em 0}output{display:block;font:1.1rem monospace;color:#6fe9cb}
</style><main><small>SKYDIVE ROBOT HARNESS / NATIVE REPLAY</small><h1>REPORT</h1>
<p>New Isaac Sim observations after recorded requests. Use the slider or arrow keys. Empty and rejected commands have no new frame.</p>
<section><img id="head" alt="Head"><img id="left_wrist" alt="Left wrist"><img id="right_wrist" alt="Right wrist"></section>
<input type="range" min="0" step="1" value="0" aria-label="Observation">
<output></output></main><script>
const frames=FRAMES, slider=document.querySelector('input');
slider.max=frames.length-1;
slider.oninput=()=>{
 const [id,cmd]=frames[slider.value];
 document.querySelector('output').textContent=(Number(slider.value)+1)+' / '+frames.length+'    '+cmd;
 document.querySelectorAll('img').forEach(img=>img.src=id+'-cam_'+img.id+'.png');
};
slider.oninput(); slider.focus();
</script></html>"""
    (folder / "index.html").write_text(
        html.replace("REPORT", report).replace(
            "FRAMES", json.dumps(frames).replace("<", r"\u003c")
        )
    )
    print("Open", folder / "index.html")


if __name__ == "__main__":
    import sys

    folder = Path(sys.argv[1])
    render(
        folder, json.loads((folder / "evaluation.jsonl").read_text().splitlines()[-1])
    )
