"""Stage independently obtained assets outside source control. No network access."""

import argparse
import importlib.util
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from .tasks import ROOT


def drawers(source, dest):
    """Run a trusted local fixture builder. Ordering matches the archived experiments."""
    import mujoco as mj

    src = source / "generalization"
    spec = importlib.util.spec_from_file_location("fixtures", src / "fixtures.py")
    fixtures = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixtures)
    sel = json.loads((src / "geometry_selection.json").read_text())
    selected = {r["asset"] for group in [sel["singles"], *sel["twins"]] for r in group}
    for twin, count in [(False, 48), (True, 8)]:
        for i in range(count):
            for target in range(1 + int(twin)):
                name = f"Twin{i:03d}{'AB'[target]}" if twin else f"Fixture{i:03d}"
                xml, meta = fixtures.build(fixtures.design(i, twin), name, target)
                model = mj.MjModel.from_xml_string(xml.decode())
                if model.njnt != 1 or model.jnt_type[0] != mj.mjtJoint.mjJNT_SLIDE:
                    raise ValueError(f"Invalid drawer {name}")
                folder = (
                    dest / ("selected" if name in selected else "unselected") / name
                )
                folder.mkdir(parents=True)
                (folder / "cabinet.xml").write_bytes(xml)
                (folder / "metadata.json").write_text(json.dumps(meta, indent=2))


def shirts(source, dest):
    for name in ("shirt.npz", "independent-cut/shirt.npz"):
        output = dest / "mesh" / name
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / "real2sim-yellow-tee/mesh" / name, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("drawers", "shirts"))
    parser.add_argument("source", type=Path, help="Trusted local upstream checkout")
    args = parser.parse_args()
    folder, build = (
        ("drawer_mjcf", drawers) if args.kind == "drawers" else ("shirts", shirts)
    )
    target = ROOT / folder
    if target.exists():
        raise FileExistsError(target)
    ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as work:
        staged = Path(work) / folder
        build(args.source.resolve(), staged)
        staged.rename(target)
    print(target)
