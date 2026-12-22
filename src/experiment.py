"""Train on patient-separated scans and evaluate pre-generated rotations."""
import argparse
import csv
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from model import PoseNet, error_degrees, random_rotations
from prepare import DEFAULT_CACHE, ROOT, SEED, load_manifest


def load_clouds(cache, rows, device):
    clouds = []
    for row in rows:
        with np.load(cache / (row["scan_id"] + ".npz")) as data:
            clouds.append(data["points"])
    return torch.as_tensor(np.stack(clouds), device=device)


def load_fixed(cache, split, rows, device, trial_limit=None):
    row_index = {row["scan_id"]: index for index, row in enumerate(rows)}
    cases = [case for case in json.loads((cache / "cases.json").read_text(encoding="utf-8"))
             if case["split"] == split and (trial_limit is None or case["trial"] < trial_limit)]
    if not cases or {case["scan_id"] for case in cases} != set(row_index):
        raise ValueError(f"Fixed cases must cover the full {split} split")
    index = torch.tensor([row_index[case["scan_id"]] for case in cases], device=device)
    matrices = torch.tensor([case["rotation"] for case in cases], dtype=torch.float32, device=device)
    return cases, index, matrices


@torch.inference_mode()
def assess(model, clouds, fixed, count, batch_size):
    _, indices, matrices = fixed
    points = torch.arange(count, device=clouds.device)
    model.eval()
    errors = []
    for items, rotation in zip(indices.split(batch_size), matrices.split(batch_size)):
        target = rotation.transpose(1, 2)
        posed = clouds[items] @ target
        errors.append(error_degrees(model(posed, points), target))
    return torch.cat(errors).cpu().numpy()


def stats(errors):
    return {"count": len(errors), "mean_deg": float(np.mean(errors)),
            "median_deg": float(np.median(errors)), "p95_deg": float(np.percentile(errors, 95)),
            "within_5_pct": float(np.mean(errors <= 5) * 100),
            "within_10_pct": float(np.mean(errors <= 10) * 100),
            "over_90_pct": float(np.mean(errors > 90) * 100)}


def load_checkpoint(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = PoseNet(checkpoint["frame"]).to(device)
    model.load_state_dict(checkpoint["weights"])
    return model.eval(), checkpoint


def train(args, device):
    rows = load_manifest()
    train_rows = [row for row in rows if row["split"] == "train"]
    val_rows = [row for row in rows if row["split"] == "val"]
    train_clouds = load_clouds(args.cache, train_rows, device)
    val_clouds = load_clouds(args.cache, val_rows, device)
    fixed = load_fixed(args.cache, "val", val_rows, device, trial_limit=2)
    if not 1 <= args.points <= train_clouds.shape[1]:
        raise ValueError("Requested point count exceeds cache or is less than one")
    if not 0 <= args.mirror <= 1:
        raise ValueError("Mirror probability must be within [0, 1]")
    args.output.mkdir(parents=True, exist_ok=False)
    generator = torch.Generator(device=device).manual_seed(SEED)
    torch.manual_seed(SEED)
    model = PoseNet(args.frame).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=args.lr * .03)
    best = float("inf")
    start = time.monotonic()
    with (args.output / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        history = csv.writer(stream)
        history.writerow(["epoch", "train_loss", "val_mean_deg", "val_median_deg", "val_within_10_pct"])
        for epoch in range(1, args.epochs + 1):
            model.train()
            losses = []
            order = torch.randperm(len(train_rows), device=device, generator=generator)
            for batch in order.split(args.batch):
                if len(batch) < 2:
                    continue
                cloud = train_clouds[batch]
                if args.mirror:
                    reflected = torch.rand(len(batch), device=device, generator=generator) < args.mirror
                    cloud[:, :, 0] *= torch.where(reflected, -1, 1).unsqueeze(1)
                target = random_rotations(len(batch), generator, device).transpose(1, 2)
                posed = cloud @ target
                points = torch.randperm(cloud.shape[1], device=device, generator=generator)[:args.points]
                optimizer.zero_grad(set_to_none=True)
                prediction = model(posed, points)
                loss = (prediction - target).square().sum(dim=(1, 2)).mean()
                loss.backward()
                optimizer.step()
                losses.append(loss.detach())
            schedule.step()
            average = torch.stack(losses).mean().item()
            validation = stats(assess(model, val_clouds, fixed, args.points, args.batch))
            history.writerow([epoch, average, validation["mean_deg"], validation["median_deg"],
                              validation["within_10_pct"]])
            stream.flush()
            if validation["mean_deg"] < best:
                best = validation["mean_deg"]
                state = {"weights": model.state_dict(), "frame": args.frame, "points": args.points,
                         "sample_count": train_clouds.shape[1], "epoch": epoch, "validation": validation,
                         "seed": SEED, "mirror": args.mirror, "epochs": args.epochs,
                         "batch": args.batch, "lr": args.lr}
                temporary = args.output / "best.tmp"
                torch.save(state, temporary)
                os.replace(temporary, args.output / "best.pt")
            print(f"epoch {epoch:3d}/{args.epochs}  loss {average:.4f}  "
                  f"val mean {validation['mean_deg']:.2f}  median {validation['median_deg']:.2f}  "
                  f"<=10deg {validation['within_10_pct']:.1f}%  {time.monotonic()-start:.0f}s", flush=True)


def evaluate(args, device):
    rows = [row for row in load_manifest() if row["split"] == args.split]
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    clouds = load_clouds(args.cache, rows, device)
    fixed = load_fixed(args.cache, args.split, rows, device)
    errors = assess(model, clouds, fixed, checkpoint["points"], args.batch)
    cases, _, rotations = fixed
    baseline = error_degrees(torch.eye(3, device=device), rotations.transpose(1, 2)).cpu().numpy()
    jaws = {row["scan_id"]: row["jaw"] for row in rows}
    labels = np.array([jaws[case["scan_id"]] for case in cases])
    result = {"split": args.split, "scans": len(rows), "checkpoint_epoch": checkpoint["epoch"],
              "overall": stats(errors), "input_without_correction": stats(baseline),
              **{jaw: stats(errors[labels == jaw]) for jaw in ("upper", "lower")}}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (args.output / "per_trial.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["scan_id", "jaw", "trial", "input_error_deg", "corrected_error_deg"])
        for case, jaw, initial, corrected in zip(cases, labels, baseline, errors):
            writer.writerow([case["scan_id"], jaw, case["trial"], float(initial), float(corrected)])
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--epochs", type=int, default=75)
    training.add_argument("--points", type=int, default=512)
    training.add_argument("--lr", type=float, default=0.001)
    training.add_argument("--frame", choices=("pca", "raw"), default="pca")
    training.add_argument("--mirror", type=float, default=0)
    testing = commands.add_parser("evaluate")
    testing.add_argument("--checkpoint", type=Path, required=True)
    testing.add_argument("--split", choices=("val", "test"), default="test")
    for command in (training, testing):
        command.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--batch", type=int, default=64)
        command.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(2)
    print(f"{args.command} on {device}, PyTorch {torch.__version__}", flush=True)
    (train if args.command == "train" else evaluate)(args, device)


if __name__ == "__main__":
    main()
