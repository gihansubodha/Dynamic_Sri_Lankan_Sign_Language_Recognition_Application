from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}
FILENAME_RE = re.compile(
    r"^(?P<sign>.+)__S(?P<signer>\d+)__(?P<split>TRAIN|VALIDATION|TEST)__(?P<number>\d{3})$",
    re.IGNORECASE,
)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def safe_float(value, default=0.0):
    try:
        v = float(value)
        if math.isfinite(v):
            return v
    except Exception:
        pass
    return default


def sample_video(path: Path, sample_frames: int = 12) -> dict:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {
            "readable": False,
            "fps": 0.0,
            "frame_count": 0,
            "width": 0,
            "height": 0,
            "duration_sec": 0.0,
            "brightness_mean": 0.0,
            "sharpness_median": 0.0,
            "motion_score": 0.0,
            "sampled_frames": 0,
            "read_failures": sample_frames,
        }

    fps = safe_float(cap.get(cv2.CAP_PROP_FPS))
    frame_count = int(safe_float(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    width = int(safe_float(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
    height = int(safe_float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    duration = frame_count / fps if fps > 0 else 0.0

    if frame_count <= 0:
        cap.release()
        return {
            "readable": False,
            "fps": fps,
            "frame_count": frame_count,
            "width": width,
            "height": height,
            "duration_sec": duration,
            "brightness_mean": 0.0,
            "sharpness_median": 0.0,
            "motion_score": 0.0,
            "sampled_frames": 0,
            "read_failures": sample_frames,
        }

    indices = np.linspace(0, max(0, frame_count - 1), num=min(sample_frames, frame_count))
    indices = sorted(set(int(round(x)) for x in indices))

    brightness = []
    sharpness = []
    small_gray_frames = []
    failures = 0

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            failures += 1
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        brightness.append(float(np.mean(gray)))
        sharpness.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))

        # Low-resolution copy is enough for a motion-energy check and keeps audit fast.
        small = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA)
        small_gray_frames.append(small)

    cap.release()

    motion_values = []
    for a, b in zip(small_gray_frames, small_gray_frames[1:]):
        motion_values.append(float(np.mean(cv2.absdiff(a, b))))

    readable = len(small_gray_frames) >= 2

    return {
        "readable": readable,
        "fps": fps,
        "frame_count": frame_count,
        "width": width,
        "height": height,
        "duration_sec": duration,
        "brightness_mean": float(np.mean(brightness)) if brightness else 0.0,
        "sharpness_median": float(np.median(sharpness)) if sharpness else 0.0,
        "motion_score": float(np.mean(motion_values)) if motion_values else 0.0,
        "sampled_frames": len(small_gray_frames),
        "read_failures": failures,
    }


def resolve_train_root(root: Path) -> Path:
    root = root.expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Folder does not exist: {root}")

    # Allow either ".../dataset/train" or ".../dataset".
    if root.name.lower() != "train" and (root / "train").is_dir():
        return (root / "train").resolve()
    return root


def list_videos(root: Path) -> list[Path]:
    return sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )


def robust_low_motion_threshold(values: list[float]) -> float:
    vals = [v for v in values if v > 0]
    if not vals:
        return 0.0
    med = statistics.median(vals)
    # Conservative: only flag unusually static clips.
    return max(1.5, med * 0.28)


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Audit a dynamic Sinhala Sign Language VALIDATION video dataset."
    )
    parser.add_argument(
        "root",
        help="Path to the train folder, or the dataset folder that contains train/."
    )
    parser.add_argument("--expected-per-class", type=int, default=10)
    parser.add_argument("--expected-fps", type=float, default=30.0)
    parser.add_argument("--fps-tolerance", type=float, default=1.0)
    parser.add_argument("--expected-width", type=int, default=1280)
    parser.add_argument("--expected-height", type=int, default=720)
    parser.add_argument("--min-duration", type=float, default=1.5)
    parser.add_argument("--max-duration", type=float, default=3.5)
    parser.add_argument("--sample-frames", type=int, default=12)
    parser.add_argument(
        "--output",
        default=None,
        help="Optional output directory. Default: beside train folder."
    )
    args = parser.parse_args()

    train_root = resolve_train_root(Path(args.root))
    videos = list_videos(train_root)

    if not videos:
        print(f"No video files found under: {train_root}")
        sys.exit(2)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = (
        Path(args.output).expanduser().resolve()
        if args.output
        else train_root.parent / f"validation_audit_{stamp}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("Sinhala Sign Language - VALIDATION Dataset Audit")
    print("=" * 72)
    print(f"Train root : {train_root}")
    print(f"Videos     : {len(videos)}")
    print(f"Output     : {output_dir}")
    print()

    rows = []
    hash_groups = defaultdict(list)
    class_numbers = defaultdict(list)
    class_files = defaultdict(list)
    parse_failures = []

    start = time.time()

    for i, path in enumerate(videos, 1):
        rel = path.relative_to(train_root)
        stem = path.stem
        match = FILENAME_RE.match(stem)

        if match:
            sign = match.group("sign")
            signer = f"S{int(match.group('signer')):02d}"
            split = match.group("split").upper()
            number = int(match.group("number"))
        else:
            sign = path.parent.name if path.parent != train_root else ""
            signer = ""
            split = ""
            number = None
            parse_failures.append(str(rel))

        meta = sample_video(path, sample_frames=args.sample_frames)
        digest = sha256_file(path)
        hash_groups[digest].append(str(rel))

        if sign:
            class_files[sign].append(str(rel))
        if sign and number is not None:
            class_numbers[sign].append(number)

        folder_sign = path.parent.name if path.parent != train_root else ""
        issues = []

        if not match:
            issues.append("BAD_FILENAME")
        else:
            if split != "VALIDATION":
                issues.append("WRONG_SPLIT_LABEL")
            if folder_sign and folder_sign.lower() != sign.lower():
                issues.append("FOLDER_SIGN_MISMATCH")

        if not meta["readable"]:
            issues.append("UNREADABLE_OR_CORRUPT")
        else:
            if abs(meta["fps"] - args.expected_fps) > args.fps_tolerance:
                issues.append("FPS_OUTLIER")
            if meta["width"] != args.expected_width or meta["height"] != args.expected_height:
                issues.append("RESOLUTION_MISMATCH")
            if meta["duration_sec"] < args.min_duration:
                issues.append("TOO_SHORT")
            if meta["duration_sec"] > args.max_duration:
                issues.append("TOO_LONG")
            if meta["brightness_mean"] < 45:
                issues.append("VERY_DARK")
            if meta["brightness_mean"] > 220:
                issues.append("VERY_BRIGHT")
            if meta["sharpness_median"] < 35:
                issues.append("POSSIBLE_BLUR")
            if meta["read_failures"] > 0:
                issues.append("FRAME_READ_FAILURE")

        rows.append({
            "relative_path": str(rel),
            "file_name": path.name,
            "sign": sign,
            "signer": signer,
            "split": split,
            "number": "" if number is None else number,
            "size_mb": round(path.stat().st_size / (1024 * 1024), 3),
            "sha256": digest,
            "readable": meta["readable"],
            "fps": round(meta["fps"], 3),
            "frame_count": meta["frame_count"],
            "width": meta["width"],
            "height": meta["height"],
            "duration_sec": round(meta["duration_sec"], 3),
            "brightness_mean": round(meta["brightness_mean"], 3),
            "sharpness_median": round(meta["sharpness_median"], 3),
            "motion_score": round(meta["motion_score"], 4),
            "sampled_frames": meta["sampled_frames"],
            "issues": ";".join(issues),
        })

        if i % 25 == 0 or i == len(videos):
            elapsed = time.time() - start
            print(f"[{i:>4}/{len(videos)}] audited | elapsed {elapsed:,.1f}s")

    # Exact duplicates.
    duplicate_groups = {
        h: files for h, files in hash_groups.items() if len(files) > 1
    }
    duplicate_paths = {p for files in duplicate_groups.values() for p in files}
    for row in rows:
        if row["relative_path"] in duplicate_paths:
            current = [x for x in row["issues"].split(";") if x]
            current.append("EXACT_DUPLICATE")
            row["issues"] = ";".join(sorted(set(current)))

    # Dataset-relative static/motion anomaly threshold.
    motion_values = [
        float(r["motion_score"]) for r in rows
        if r["readable"] and float(r["motion_score"]) > 0
    ]
    motion_threshold = robust_low_motion_threshold(motion_values)
    for row in rows:
        if (
            row["readable"]
            and float(row["motion_score"]) > 0
            and float(row["motion_score"]) < motion_threshold
        ):
            current = [x for x in row["issues"].split(";") if x]
            current.append("LOW_MOTION_REVIEW")
            row["issues"] = ";".join(sorted(set(current)))

    # Class-level count and sequence audit.
    class_summary = []
    all_signs = sorted(class_files, key=str.lower)
    for sign in all_signs:
        nums = sorted(class_numbers.get(sign, []))
        expected_set = set(range(1, args.expected_per_class + 1))
        actual_set = set(nums)

        missing = sorted(expected_set - actual_set)
        unexpected = sorted(actual_set - expected_set)
        repeated_nums = sorted(n for n, count in Counter(nums).items() if count > 1)

        sign_rows = [r for r in rows if r["sign"].lower() == sign.lower()]
        flagged = sum(bool(r["issues"]) for r in sign_rows)

        durations = [float(r["duration_sec"]) for r in sign_rows if r["readable"]]
        motions = [float(r["motion_score"]) for r in sign_rows if r["readable"]]
        brightness = [float(r["brightness_mean"]) for r in sign_rows if r["readable"]]

        class_issues = []
        if len(sign_rows) != args.expected_per_class:
            class_issues.append("COUNT_MISMATCH")
        if missing:
            class_issues.append("MISSING_NUMBERS")
        if unexpected:
            class_issues.append("UNEXPECTED_NUMBERS")
        if repeated_nums:
            class_issues.append("REPEATED_NUMBERS")

        class_summary.append({
            "sign": sign,
            "video_count": len(sign_rows),
            "expected_count": args.expected_per_class,
            "missing_numbers": ",".join(f"{n:03d}" for n in missing),
            "unexpected_numbers": ",".join(f"{n:03d}" for n in unexpected),
            "repeated_numbers": ",".join(f"{n:03d}" for n in repeated_nums),
            "flagged_videos": flagged,
            "duration_mean": round(float(np.mean(durations)), 3) if durations else "",
            "duration_min": round(min(durations), 3) if durations else "",
            "duration_max": round(max(durations), 3) if durations else "",
            "motion_mean": round(float(np.mean(motions)), 4) if motions else "",
            "brightness_mean": round(float(np.mean(brightness)), 3) if brightness else "",
            "class_issues": ";".join(class_issues),
        })

    # Add class-level sequence/count problems to relevant video rows only as informational
    # output in class_summary, not as per-video faults.

    flagged_rows = [r for r in rows if r["issues"]]
    issue_counts = Counter()
    for r in flagged_rows:
        issue_counts.update(x for x in r["issues"].split(";") if x)

    duplicate_rows = []
    for h, files in duplicate_groups.items():
        for p in files:
            duplicate_rows.append({"sha256": h, "relative_path": p})

    video_fields = [
        "relative_path", "file_name", "sign", "signer", "split", "number",
        "size_mb", "sha256", "readable", "fps", "frame_count", "width", "height",
        "duration_sec", "brightness_mean", "sharpness_median", "motion_score",
        "sampled_frames", "issues",
    ]
    class_fields = [
        "sign", "video_count", "expected_count", "missing_numbers",
        "unexpected_numbers", "repeated_numbers", "flagged_videos",
        "duration_mean", "duration_min", "duration_max", "motion_mean",
        "brightness_mean", "class_issues",
    ]

    write_csv(output_dir / "all_videos_audit.csv", rows, video_fields)
    write_csv(output_dir / "flagged_videos.csv", flagged_rows, video_fields)
    write_csv(output_dir / "class_summary.csv", class_summary, class_fields)
    write_csv(
        output_dir / "exact_duplicates.csv",
        duplicate_rows,
        ["sha256", "relative_path"],
    )

    expected_total = len(all_signs) * args.expected_per_class
    class_count_mismatches = [
        c for c in class_summary if c["video_count"] != args.expected_per_class
    ]
    class_sequence_issues = [c for c in class_summary if c["class_issues"]]

    critical_issue_names = {
        "BAD_FILENAME",
        "WRONG_SPLIT_LABEL",
        "FOLDER_SIGN_MISMATCH",
        "UNREADABLE_OR_CORRUPT",
        "EXACT_DUPLICATE",
    }
    critical_video_count = sum(
        any(x in critical_issue_names for x in r["issues"].split(";"))
        for r in rows
    )

    dataset_pass = (
        len(videos) == expected_total
        and not class_count_mismatches
        and not class_sequence_issues
        and critical_video_count == 0
    )

    summary = {
        "audit_timestamp": datetime.now().isoformat(timespec="seconds"),
        "train_root": str(train_root),
        "total_videos": len(videos),
        "class_count": len(all_signs),
        "expected_per_class": args.expected_per_class,
        "expected_total_from_discovered_classes": expected_total,
        "dataset_structural_pass": dataset_pass,
        "critical_video_count": critical_video_count,
        "flagged_video_count_all_reasons": len(flagged_rows),
        "exact_duplicate_groups": len(duplicate_groups),
        "filename_parse_failures": len(parse_failures),
        "low_motion_review_threshold": round(motion_threshold, 4),
        "issue_counts": dict(sorted(issue_counts.items())),
        "classes_with_count_or_sequence_issues": [
            {
                "sign": c["sign"],
                "video_count": c["video_count"],
                "missing_numbers": c["missing_numbers"],
                "unexpected_numbers": c["unexpected_numbers"],
                "repeated_numbers": c["repeated_numbers"],
                "class_issues": c["class_issues"],
            }
            for c in class_sequence_issues
        ],
    }

    with (output_dir / "audit_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    txt = []
    txt.append("SINHALA SIGN LANGUAGE - VALIDATION DATASET AUDIT")
    txt.append("=" * 55)
    txt.append(f"Dataset: {train_root}")
    txt.append(f"Classes discovered: {len(all_signs)}")
    txt.append(f"Videos discovered: {len(videos)}")
    txt.append(f"Expected per class: {args.expected_per_class}")
    txt.append(f"Expected total: {expected_total}")
    txt.append("")
    txt.append(
        "STRUCTURAL RESULT: "
        + ("PASS" if dataset_pass else "REVIEW REQUIRED")
    )
    txt.append(f"Critical videos: {critical_video_count}")
    txt.append(f"Videos flagged for any reason: {len(flagged_rows)}")
    txt.append(f"Exact duplicate groups: {len(duplicate_groups)}")
    txt.append(f"Filename parse failures: {len(parse_failures)}")
    txt.append(f"Low-motion review threshold: {motion_threshold:.4f}")
    txt.append("")
    txt.append("ISSUE COUNTS")
    txt.append("-" * 25)
    if issue_counts:
        for issue, count in sorted(issue_counts.items()):
            txt.append(f"{issue}: {count}")
    else:
        txt.append("None")
    txt.append("")
    txt.append("CLASS SUMMARY")
    txt.append("-" * 25)
    for c in class_summary:
        status = "OK" if not c["class_issues"] else c["class_issues"]
        txt.append(
            f"{c['sign']}: {c['video_count']}/{c['expected_count']} | {status} | "
            f"flagged videos={c['flagged_videos']}"
        )
        if c["missing_numbers"]:
            txt.append(f"  missing: {c['missing_numbers']}")
        if c["unexpected_numbers"]:
            txt.append(f"  unexpected: {c['unexpected_numbers']}")
        if c["repeated_numbers"]:
            txt.append(f"  repeated: {c['repeated_numbers']}")
    txt.append("")
    txt.append("IMPORTANT")
    txt.append("-" * 25)
    txt.append(
        "LOW_MOTION_REVIEW is intentionally conservative. Some genuine signs "
        "naturally contain small movement, so these clips should be manually "
        "reviewed rather than automatically deleted."
    )
    txt.append(
        "This automated audit cannot certify that a performed gesture is the "
        "correct Sinhala Sign Language sign. Label correctness still requires "
        "human/authoritative verification."
    )
    txt.append(
        "It also cannot reliably judge hand cropping/occlusion in every frame "
        "without a dedicated landmark-quality stage; suspicious clips should "
        "be visually reviewed."
    )

    report_txt = "\n".join(txt)
    (output_dir / "audit_report.txt").write_text(report_txt, encoding="utf-8")

    # Bundle the small audit outputs so the user can upload one file to ChatGPT.
    zip_path = shutil.make_archive(
        str(output_dir),
        "zip",
        root_dir=output_dir,
    )

    print()
    print(report_txt)
    print()
    print("=" * 72)
    print(f"Audit files: {output_dir}")
    print(f"Upload this ZIP for review: {zip_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
