"""Build resumable unit-sphere caches and fixed, uniformly random SO(3) tests."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation

from geometry import normalize, read_obj, sample_surface

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "config" / "scans.jsonl"
DEFAULT_CACHE = ROOT / "work" / "cache" / "raw_truth_v1_full"
SEED = 20261109
CACHE_VERSION = 1


def load_manifest():
    rows = [json.loads(line) for line in MANIFEST.read_text(encoding="utf-8-sig").splitlines()]
    patients = {}
    for row in rows:
        split = row["split"]
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unknown split {split}")
        if patients.setdefault(row["patient_id"], split) != split:
            raise ValueError(f"Patient leakage: {row['patient_id']}")
    if len({row["scan_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate scan IDs")
    return rows


def save_npz(path, **arrays):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez(stream, **arrays)
    os.replace(temporary, path)


def prepare_scan(job):
    row, dataset, cache, count = job
    source = dataset / row["obj_relative"]
    target = cache / (row["scan_id"] + ".npz")
    try:
        stat = source.stat()
        stamp = np.array([CACHE_VERSION, stat.st_size, stat.st_mtime_ns, count, SEED])
        if target.exists():
            try:
                with np.load(target) as previous:
                    if np.array_equal(previous["stamp"], stamp) and previous["points"].shape == (count, 3):
                        return row["scan_id"], False, None
            except (ValueError, OSError, KeyError, EOFError):
                pass
        seed_bytes = hashlib.blake2b(row["scan_id"].encode(), digest_size=8).digest()
        rng = np.random.default_rng(SEED ^ int.from_bytes(seed_bytes, "little"))
        vertices, faces = read_obj(source)
        points, center, radius = normalize(sample_surface(vertices, faces, count, rng))
        save_npz(target, points=points, center=center, radius=radius, stamp=stamp)
        return row["scan_id"], True, None
    except (OSError, ValueError) as error:
        return row["scan_id"], False, str(error)


def fixed_cases(rows, repetitions):
    rng = np.random.default_rng(SEED)
    cases = []
    for row in rows:
        if row["split"] == "train":
            continue
        rotations = Rotation.random(repetitions, random_state=rng).as_matrix()
        for index, rotation in enumerate(rotations):
            cases.append({"scan_id": row["scan_id"], "split": row["split"],
                          "trial": index, "rotation": rotation.tolist()})
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT.parent / "dataset")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--points", type=int, default=4096)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--repetitions", type=int, default=8)
    parser.add_argument("--limit", type=int, help="Optional smoke test, per split")
    args = parser.parse_args()
    rows = load_manifest()
    if args.limit:
        rows = [row for split in ("train", "val", "test")
                for row in [item for item in rows if item["split"] == split][:args.limit]]
    args.cache.mkdir(parents=True, exist_ok=True)
    jobs = [(row, args.dataset, args.cache, args.points) for row in rows]
    start = time.monotonic()
    errors = {}
    written = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for done, (scan_id, created, error) in enumerate(pool.map(prepare_scan, jobs), 1):
            written += created
            if error:
                errors[scan_id] = error
                print(f"{scan_id}: {error}", flush=True)
            if done % 100 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)}, new={written}, errors={len(errors)}, "
                      f"{time.monotonic()-start:.1f}s", flush=True)
    if errors:
        raise SystemExit(f"{len(errors)} meshes could not be prepared")
    output = args.cache / "cases.json"
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(fixed_cases(rows, args.repetitions)), encoding="utf-8")
    os.replace(temporary, output)


if __name__ == "__main__":
    main()
