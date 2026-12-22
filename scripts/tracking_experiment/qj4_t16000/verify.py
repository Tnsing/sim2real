"""Verify the QJ4-T MotionDecode score table, optionally against a new upstream run."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
COUNTS = {"locomotion": 80, "manipulation": 48, "ground": 60, "dance": 40}
METRICS = (
    "progress",
    "local_body_tracking_error",
    "local_body_orientation_error",
    "root_final_error_norm",
    "wrist_tracking_error",
    "wrist_orientation_error",
    "normalized_tracking_return",
)


def require(ok, context):
    if not ok:
        raise ValueError(context)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def check_run(root, split, rows, name, tolerance):
    fresh = csv_rows(root / split / "tracking_metrics.csv")
    require(len(fresh) == len(rows), f"{split} run length")
    for item, reference in zip(fresh, rows, strict=True):
        label = f"{split}/{reference['motion_index']}"
        require(item["policy"] == name, f"policy for {label}")
        for key in (
            "motion_index",
            "seed",
            "frames",
            "motion_length",
            "terminated",
            "termination_motion_t",
            "termination_reason",
        ):
            require(item[key] == reference[key], f"{label} {key}")
        for key in METRICS:
            delta = abs(float(item[key]) - float(reference[key]))
            require(delta <= tolerance, f"{label} {key} absolute difference {delta}")
    print(f"{split} per-motion rerun matches within {tolerance:g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets-root", type=Path, help="Check the ordered motion file hashes"
    )
    parser.add_argument(
        "--bundle", type=Path, help="Check the deployment YAML and ONNX hashes"
    )
    parser.add_argument(
        "--results", type=Path, help="Compare all rows from run_motiondecode_eval.py"
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=1e-8,
        help="Absolute tolerance for rerun metrics only",
    )
    args = parser.parse_args()
    require(0 <= args.atol and math.isfinite(args.atol), "invalid tolerance")
    info = json.loads((HERE / "submission.json").read_text())
    table = HERE / "per_motion.csv"
    require(digest(table) == info["sha256"][table.name], "unexpected table hash")
    if args.bundle:
        for filename in ("policy.onnx", "policy.yaml"):
            require(
                digest(args.bundle / filename) == info["sha256"][filename], filename
            )
    spec = json.loads((HERE.parent / "manifests/motiondecode.json").read_text())
    require(spec == info["benchmark"], "MotionDecode revision mismatch")
    compute = info["compute"]
    hours = sum(compute["active_job_seconds"]) * compute["count"] / 3600.0
    require(round(hours, 6) == compute["gpu_hours"], "training time")
    raw = csv_rows(table)
    require(len(raw) == sum(COUNTS.values()), "expected 228 rows")
    means = {}
    for split, count in COUNTS.items():
        rows = [row for row in raw if row["split"] == split]
        expected = info["summary"][split]
        require(len(rows) == count == expected["count"] == spec[split]["count"], split)
        require(
            [int(r["motion_index"]) for r in rows] == list(range(count)),
            f"{split} order",
        )
        if args.datasets_root:
            folder = args.datasets_root / split
            ordered = (folder / "motion-list.txt").read_text().splitlines()
            require(len(ordered) == len(set(ordered)) == count, f"{split} motion list")
            for file, row in zip(ordered, rows, strict=True):
                require(
                    digest(folder / file) == row["motion_sha256"], f"{split} {file}"
                )
        for row in rows:
            require(row["seed"] == "0" and row["terminated"] in ("0", "1"), split)
            require(
                (row["termination_reason"] == "motion_end")
                == (row["terminated"] == "0"),
                split,
            )
            last = int(row["motion_length"]) - 1
            stop = int(row["termination_motion_t"])
            require(0 <= stop <= last and last > 0, f"{split} stop frame")
            require(
                math.isclose(float(row["progress"]), stop / last), f"{split} progress"
            )
        completed = sum(r["terminated"] == "0" for r in rows)
        require(completed == expected["completed"], f"{split} completion")
        for key in METRICS:
            avg = sum(float(r[key]) for r in rows) / count
            require(
                math.isfinite(avg)
                and math.isclose(
                    avg, expected[key + "_mean"], abs_tol=1e-12, rel_tol=0
                ),
                f"{split} {key}",
            )
            if key == "local_body_tracking_error":
                means[split] = 1000 * avg
        print(f"{split:<13} {means[split]:.6f} mm   {completed}/{count} completed")
        if args.results:
            check_run(args.results, split, rows, info["policy"], args.atol)
    primary = (means["locomotion"] + means["manipulation"]) / 2
    require(
        math.isclose(primary, info["primary_mm"], abs_tol=1e-10, rel_tol=0),
        "primary score",
    )
    print(
        f"Primary Body Pos {primary:.6f} mm, four-split mean {sum(means.values()) / 4:.6f} mm"
    )
    print(f"Training time {hours:.6f} GPU hours")


if __name__ == "__main__":
    main()
