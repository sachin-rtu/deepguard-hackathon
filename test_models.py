"""Summarize a saved comparison or evaluate both hackathon checkpoints locally."""

import argparse
import csv
import random
from collections import Counter
from pathlib import Path


def select_videos(dataset, per_class, seed):
    """Use a repeatable sample without relying on the filesystem traversal order."""
    if per_class < 1:
        raise ValueError("--per-class must be positive.")
    rng = random.Random(seed)
    selected = []
    for label, folder in [("Real", "original_sequences"), ("Fake", "manipulated_sequences")]:
        root = dataset / folder
        videos = sorted(path for path in root.rglob("*.mp4") if path.is_file())
        if len(videos) < per_class:
            raise ValueError(f"Found {len(videos)} MP4 files under {root}, need {per_class}.")
        for video in rng.sample(videos, per_class):
            if label == "Real":
                method = "N/A"
            else:
                # FF++ stores the method above the compression and videos directories.
                parts = video.relative_to(root).parts
                method = (
                    parts[0]
                    if len(parts) > 1 and parts[0] not in {"c0", "c23", "c40", "raw", "videos"}
                    else "Unknown"
                )
            selected.append((video, label, method))
    return selected


def summarize(rows):
    if not rows:
        raise ValueError("No prediction rows to summarize.")
    for name in ("baseline", "temporal"):
        pairs = Counter((row["actual"], row[f"{name}_pred"]) for row in rows)
        if any(label not in {"Real", "Fake"} for pair in pairs for label in pair):
            raise ValueError("Labels must be Real or Fake.")
        correct = pairs["Real", "Real"] + pairs["Fake", "Fake"]
        print(
            f"{name.title()}: {correct}/{len(rows)} correct ({correct / len(rows):.1%}), "
            f"{pairs['Real', 'Fake']} false positives, {pairs['Fake', 'Real']} false negatives"
        )


def compare(args):
    videos = select_videos(args.dataset, args.per_class, args.seed)
    if args.output.exists():
        raise FileExistsError(f"Choose a new output path. {args.output} already exists.")

    # Reading the archived results requires only the Python standard library.
    from detectors import (
        BASELINE_WEIGHTS,
        TEMPORAL_WEIGHTS,
        extract_frames,
        fake_scores,
        load_detector,
    )

    baseline = load_detector(args.baseline or BASELINE_WEIGHTS)
    temporal = load_detector(args.temporal or TEMPORAL_WEIGHTS, temporal=True)
    rows = []
    for path, label, method in videos:
        _, frames = extract_frames(path)
        # Preserve the historical comparison rule: sample 5 vs. the full sequence.
        center = len(frames) // 2
        scores = {
            "baseline": fake_scores(baseline, frames[center : center + 1])[0],
            "temporal": fake_scores(temporal, frames.unsqueeze(0))[0],
        }
        row = {"video_name": path.name, "actual": label, "fake_type": method}
        for name, score in scores.items():
            prediction = "Fake" if score > 0.5 else "Real"
            row[f"{name}_pred"] = prediction
            row[f"{name}_conf"] = max(score, 1 - score)
        for name in scores:
            row[f"{name}_correct"] = row[f"{name}_pred"] == label
        rows.append(row)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {args.output}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--summary", type=Path, help="Existing predictions CSV to check")
    source.add_argument(
        "--dataset", type=Path, help="Root containing both FF++ sequence folders"
    )
    parser.add_argument("--baseline", type=Path, help="ResNet18 state dictionary")
    parser.add_argument("--temporal", type=Path, help="Temporal state dictionary")
    parser.add_argument("--per-class", type=int, default=25)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("runs/model_comparison.csv"))
    args = parser.parse_args()
    try:
        if args.summary:
            with args.summary.open(newline="", encoding="utf-8-sig") as stream:
                rows = list(csv.DictReader(stream))
        else:
            rows = compare(args)
        summarize(rows)
    except (OSError, KeyError, ValueError, TypeError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
