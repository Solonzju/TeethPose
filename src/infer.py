"""Correct an input OBJ/STL, or export test meshes and a visual comparison."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiment import load_checkpoint
from geometry import normalize, read_mesh, read_obj, rotate, sample_surface, write_mesh, write_obj
from prepare import DEFAULT_CACHE, ROOT, SEED, load_manifest


@torch.inference_mode()
def predict(vertices, faces, model, checkpoint, device, seed):
    points, center, radius = normalize(
        sample_surface(vertices, faces, checkpoint["sample_count"], np.random.default_rng(seed)))
    cloud = torch.as_tensor(points, device=device).unsqueeze(0)
    indices = torch.arange(checkpoint["points"], device=device)
    rotation = model(cloud, indices)[0].cpu().numpy()
    return rotation, center, points * radius + center


def render_gallery(folder, examples):
    template = (ROOT / "src" / "viewer.html").read_text(encoding="utf-8")
    payload = json.dumps(examples, separators=(",", ":")).replace("<", "\\u003c")
    (folder / "index.html").write_text(template.replace("__EXAMPLES__", payload), encoding="utf-8")


def correct(args, model, checkpoint, device):
    if args.input.resolve() == args.output.resolve():
        raise ValueError("Input and output must be different paths")
    vertices, faces = read_mesh(args.input)
    rotation, center, _ = predict(vertices, faces, model, checkpoint, device, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_mesh(args.output, rotate(vertices, rotation, center), faces)
    print(f"Wrote {args.output}")
    print("Correction rotation (column-vector convention):")
    print(rotation)


def demo(args, model, checkpoint, device):
    from scipy.spatial.transform import Rotation

    args.output.mkdir(parents=True, exist_ok=False)
    rows = {row["scan_id"]: row for row in load_manifest() if row["split"] == "test"}
    cases = [case for case in json.loads((args.cache / "cases.json").read_text(encoding="utf-8"))
             if case["split"] == "test" and case["trial"] == args.trial]
    by_id = {case["scan_id"]: case for case in cases}
    if args.scan:
        chosen = args.scan
    else:
        chosen = [next(scan for scan, row in rows.items() if row["jaw"] == jaw)
                  for jaw in ("upper", "lower")]

    examples = []
    details = []
    for scan_id in chosen:
        row = rows[scan_id]
        folder = args.output / scan_id
        folder.mkdir()
        vertices, faces = read_obj(args.dataset / row["obj_relative"])
        with np.load(args.cache / (scan_id + ".npz")) as data:
            pivot = data["center"]
        applied = np.asarray(by_id[scan_id]["rotation"])
        posed = rotate(vertices, applied, pivot)
        prediction, predicted_center, observed = predict(posed, faces, model, checkpoint, device, args.seed)
        # Restore orientation about the sampled input center. The synthetic pivot is
        # only available for evaluating the ground-truth preview.
        corrected = rotate(posed, prediction, predicted_center)
        radians = Rotation.from_matrix(prediction @ applied).magnitude()
        degrees = float(np.rad2deg(radians))
        initial = float(np.rad2deg(Rotation.from_matrix(applied).magnitude()))
        meshes = {"01_input": posed, "02_corrected": corrected, "03_reference": vertices}
        for name, mesh in meshes.items():
            write_obj(folder / f"{name}.obj", mesh, faces)
        clouds = [observed, rotate(observed, prediction, predicted_center),
                  rotate(observed, applied.T, pivot)]
        clouds = [np.round(cloud - cloud.mean(axis=0), 3).tolist() for cloud in clouds]
        examples.append({"scan": scan_id, "jaw": row["jaw"], "trial": args.trial,
                         "before": round(initial, 2), "after": round(degrees, 2), "clouds": clouds})
        edge = vertices[faces[:, 1]] - vertices[faces[:, 0]]
        after_edge = corrected[faces[:, 1]] - corrected[faces[:, 0]]
        details.append({"scan_id": scan_id, "trial": args.trial, "before_deg": initial, "after_deg": degrees,
                        "vertex_count": len(vertices), "triangle_count": len(faces),
                        "max_edge_length_change": float(np.max(np.abs(
                            np.linalg.norm(edge, axis=1) - np.linalg.norm(after_edge, axis=1)))),
                        "applied_rotation": applied.tolist(), "predicted_rotation": prediction.tolist()})
    render_gallery(args.output, examples)
    (args.output / "mesh_checks.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    for item in details:
        print(f"{item['scan_id']}: {item['before_deg']:.2f} -> {item['after_deg']:.2f} deg")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("correct")
    one.add_argument("input", type=Path)
    one.add_argument("output", type=Path)
    examples = commands.add_parser("demo")
    examples.add_argument("--output", type=Path, required=True)
    examples.add_argument("--dataset", type=Path, default=ROOT.parent / "dataset")
    examples.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    examples.add_argument("--scan", action="append", help="Test scan ID; repeat to select several")
    examples.add_argument("--trial", type=int, default=0)
    for command in (one, examples):
        command.add_argument("--checkpoint", type=Path, required=True)
        command.add_argument("--seed", type=int, default=SEED)
        command.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    (correct if args.command == "correct" else demo)(args, model, checkpoint, device)


if __name__ == "__main__":
    main()
