"""Build the reusable, offline photo-input application."""
import argparse
import json
import webbrowser
from pathlib import Path

import trimesh

from .render import CACHE, HERE, THREE_SHA, VIEWER, download, packed


def build(output):
    library = CACHE / "three-128.js"
    download("https://cdn.jsdelivr.net/npm/three@0.128.0/build/three.min.js", library, THREE_SHA)
    model = trimesh.load(VIEWER / "creta_2022_white.ply", process=False)
    viewer = (HERE / "orbit.html").read_text()
    viewer = viewer.replace("/* THREE */", library.read_text()).replace("/* STEREO */", (HERE / "stereo.js").read_text())
    bundle = dict(viewer=viewer, worker=(HERE / "input.js").read_text(),
                  sample=json.loads((HERE / "sample.json").read_text()),
                  car=dict(positions=packed(model.vertices, "<f4"), indices=packed(model.faces, "<u4"),
                           colors=packed(model.visual.vertex_colors[:, :3], "u1")))
    source = (HERE / "photo-app.html").read_text().replace("__BUNDLE__", json.dumps(bundle).replace("<", "\\u003c"))
    notices = "\n".join((HERE / name).read_text() for name in ["SAMPLE-LICENSE", "THREE-LICENSE"])
    output.write_text(source + "\n<!--\n" + notices + "\n-->", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("CLEAR360-Studio.html"))
    parser.add_argument("--no-open", action="store_true")
    args = parser.parse_args()
    build(args.output)
    if not args.no_open:
        webbrowser.open(args.output.resolve().as_uri())
