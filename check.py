"""Run with the Python environment used by ComfyUI. No GPU or network needed."""
import argparse
import ast
import json
from pathlib import Path
import sys

import numpy as np

from planche import decouper

ROOT = Path(__file__).resolve().parent


def check_graph():
    graph = json.loads((ROOT / "Atelier-SixView.json").read_text(encoding="utf-8"))
    nodes = {node["id"]: node for node in graph["nodes"]}
    links = {link[0]: link for link in graph["links"]}
    assert len(links) == len(graph["links"])
    assert len(nodes) == len(graph["nodes"])
    for key, src, index, dst, slot, kind in links.values():
        assert key in nodes[src]["outputs"][index]["links"], key
        assert nodes[dst]["inputs"][slot]["link"] == key, key
    for node in nodes.values():
        for socket in node.get("inputs", []):
            assert socket.get("link") is None or socket["link"] in links
        for socket in node.get("outputs", []):
            assert all(key in links for key in socket.get("links") or [])
    def source_for(node_id, socket):
        link = next(port["link"] for port in nodes[node_id]["inputs"] if port["name"] == socket)
        return links[link][1]

    # Flipping the view direction must swap the original and mirrored profiles.
    mirror = 7013
    assert nodes[mirror]["type"] == "ImageFlip"
    assert nodes[mirror]["widgets_values"] == ["y-axis: horizontally"]
    assert source_for(mirror, "image") == 7207
    left = source_for(5021, "profil_vers_gauche")
    right = source_for(5021, "profil_vers_droite")
    for side in (left, right):
        assert nodes[side]["type"] == "ComfySwitchNode"
        assert source_for(side, "switch") == 7001
    assert (source_for(left, "on_false"), source_for(right, "on_false")) == (mirror, 7207)
    assert (source_for(left, "on_true"), source_for(right, "on_true")) == (7207, mirror)

    source = ast.parse((ROOT / "__init__.py").read_text(encoding="utf-8"))
    defined = {n.name for n in source.body if isinstance(n, ast.ClassDef)}
    reg = next(n.value for n in source.body if isinstance(n, ast.Assign)
               and getattr(n.targets[0], "id", None) == "NODE_CLASS_MAPPINGS")
    registered = {k.value for k in reg.keys}
    assert all(cls.id in defined for cls in reg.values)
    used = {n["type"] for n in nodes.values() if n["type"].startswith("Atelier")
            or n["type"] == "Pixal3DPreparerVues"}
    assert used == registered, used ^ registered
    exports = [n for n in nodes.values() if n["type"] == "SaveGLB"]
    assert len(exports) == 2
    print(f"{len(nodes)} nodes, {len(links)} links, {len(used)} local node classes, two GLB outputs")
    return [v for node in nodes.values() for v in node.get("widgets_values", [])
            if isinstance(v, str) and v.endswith(".safetensors")]


def test_split():
    # Rectangles of different widths and shades give each slot a known signature.
    image = np.ones((320, 420, 3), dtype=np.float32)
    expected = []
    for row in range(2):
        for col, width in enumerate((60, 29, 65)):
            color = [.24 + .12 * col] * 3 if not row else [.65, .12 + .1 * col, .19]
            expected.append(color)
            x, y = 70 + 140 * col - width // 2, 20 + 160 * row
            image[y:y+120, x:x+width] = color
    crops = decouper(image)
    assert len(crops) == 6 and len({crop.shape for crop in crops}) == 1
    for crop, color in zip(crops, expected):
        np.testing.assert_allclose(crop[crop.shape[0]//2, crop.shape[1]//2], color, atol=.001)
    for bad in [image[:160], image.mean(axis=2, keepdims=True).repeat(3, axis=2)]:
        try:
            decouper(bad)
        except ValueError:
            continue
        raise AssertionError("Expected incomplete or grayscale-only input to be rejected")
    print("Six view order, crop sizes and rejection of invalid sheets passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, help="Optional path to ComfyUI/models")
    args = parser.parse_args()
    weights = check_graph()
    test_split()
    if args.models:
        if not args.models.is_dir():
            sys.exit("Model folder not found")
        found = {f.name for f in args.models.rglob("*.safetensors") if f.is_file() and f.stat().st_size}
        missing = sorted(set(weights) - found)
        if missing:
            sys.exit("Missing or empty model files\n" + "\n".join(missing))
        print(f"Found all {len(weights)} weight filenames. Contents and loader paths were not tested.")

