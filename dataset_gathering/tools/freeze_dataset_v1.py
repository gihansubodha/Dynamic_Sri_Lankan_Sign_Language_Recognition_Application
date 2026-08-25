from pathlib import Path
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone

# Sinhala Sign Language App
# Dataset v1 Freeze / Integrity Manifest
# IMPORTANT:
# - READS raw videos only
# - DOES NOT rename, move, modify, trim, or overwrite raw videos
# - Writes evidence only to dataset/05_metadata


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent

DATASET_DIR = PROJECT_DIR / "dataset"
RAW_DIR = DATASET_DIR / "01_raw_videos"
META_DIR = DATASET_DIR / "05_metadata"

MANIFEST_CSV = META_DIR / "dataset_v1_manifest.csv"
HASH_FILE = META_DIR / "dataset_v1_hashes.sha256"
SUMMARY_JSON = META_DIR / "dataset_v1_summary.json"

VIDEO_EXTENSIONS = {
    ".mp4",
    ".mov",
    ".avi",
    ".mkv",
    ".m4v",
    ".webm",
}

EXPECTED_SPLITS = {
    "train": 600,
    "validation": 200,
    "test": 200,
}

EXPECTED_PER_CLASS = {
    "train": 30,
    "validation": 10,
    "test": 10,
}

EXPECTED_CLASSES = 20
EXPECTED_TOTAL = 1000


def sha256_file(path: Path, chunk_size=1024 * 1024) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)

    return digest.hexdigest()


def identify_split_and_sign(relative_path: Path):
    """
    Supports either:
        train/SignName/video.mp4
    or:
        SignName/train/video.mp4

    so the script does not assume one specific folder ordering.
    """

    parts = list(relative_path.parts)
    lower_parts = [p.lower() for p in parts]

    split = None
    split_index = None

    for candidate in ("train", "validation", "test"):
        if candidate in lower_parts:
            split = candidate
            split_index = lower_parts.index(candidate)
            break

    if split is None:
        raise ValueError(
            f"Could not identify train/validation/test split: {relative_path}"
        )

    # Most likely hierarchy: split/sign/video
    if split_index + 1 < len(parts) - 1:
        sign = parts[split_index + 1]

    # Alternative hierarchy: sign/split/video
    elif split_index > 0:
        sign = parts[split_index - 1]

    else:
        raise ValueError(
            f"Could not identify sign class from path: {relative_path}"
        )

    return split, sign


def main():
    print("=" * 72)
    print("SINHALA SIGN LANGUAGE APP - DATASET V1 FREEZE")
    print("=" * 72)
    print()
    print(f"Raw dataset : {RAW_DIR}")
    print(f"Metadata    : {META_DIR}")
    print()

    if not RAW_DIR.exists():
        raise SystemExit(f"ERROR: Raw dataset not found:\n{RAW_DIR}")

    META_DIR.mkdir(parents=True, exist_ok=True)

    video_files = sorted(
        p for p in RAW_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )

    if not video_files:
        raise SystemExit("ERROR: No video files found.")

    print(f"Found {len(video_files)} video files.")
    print("Calculating SHA-256 hashes...")
    print()

    rows = []

    split_counts = Counter()
    class_counts = defaultdict(Counter)
    hashes_seen = {}

    duplicate_hashes = []

    for index, video_path in enumerate(video_files, start=1):

        relative_path = video_path.relative_to(RAW_DIR)

        try:
            split, sign = identify_split_and_sign(relative_path)
        except ValueError as exc:
            raise SystemExit(f"ERROR: {exc}")

        file_hash = sha256_file(video_path)
        size_bytes = video_path.stat().st_size

        if file_hash in hashes_seen:
            duplicate_hashes.append(
                {
                    "hash": file_hash,
                    "first": hashes_seen[file_hash],
                    "duplicate": str(relative_path),
                }
            )
        else:
            hashes_seen[file_hash] = str(relative_path)

        split_counts[split] += 1
        class_counts[split][sign] += 1

        rows.append(
            {
                "dataset_version": "v1",
                "split": split,
                "sign": sign,
                "filename": video_path.name,
                "relative_path": relative_path.as_posix(),
                "size_bytes": size_bytes,
                "sha256": file_hash,
            }
        )

        if index % 25 == 0 or index == len(video_files):
            print(
                f"\rHashed {index:4d}/{len(video_files)} videos",
                end="",
                flush=True,
            )

    print("\n")


    # Structural validation
    errors = []

    if len(video_files) != EXPECTED_TOTAL:
        errors.append(
            f"Expected {EXPECTED_TOTAL} videos, found {len(video_files)}."
        )

    for split, expected in EXPECTED_SPLITS.items():
        actual = split_counts[split]

        if actual != expected:
            errors.append(
                f"{split}: expected {expected} videos, found {actual}."
            )

    all_classes = sorted(
        set().union(
            *[
                set(class_counts[split].keys())
                for split in EXPECTED_SPLITS
            ]
        )
    )

    if len(all_classes) != EXPECTED_CLASSES:
        errors.append(
            f"Expected {EXPECTED_CLASSES} sign classes, found {len(all_classes)}."
        )

    for split, expected_per_class in EXPECTED_PER_CLASS.items():

        if len(class_counts[split]) != EXPECTED_CLASSES:
            errors.append(
                f"{split}: expected {EXPECTED_CLASSES} classes, "
                f"found {len(class_counts[split])}."
            )

        for sign in all_classes:
            actual = class_counts[split][sign]

            if actual != expected_per_class:
                errors.append(
                    f"{split}/{sign}: expected "
                    f"{expected_per_class}, found {actual}."
                )

    if duplicate_hashes:
        errors.append(
            f"Found {len(duplicate_hashes)} exact duplicate video hash(es)."
        )


    # Write deterministic CSV manifest
    rows.sort(
        key=lambda r: (
            r["split"],
            r["sign"].lower(),
            r["filename"].lower(),
        )
    )

    with MANIFEST_CSV.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "dataset_version",
                "split",
                "sign",
                "filename",
                "relative_path",
                "size_bytes",
                "sha256",
            ],
        )

        writer.writeheader()
        writer.writerows(rows)


      # Write standard SHA-256 file
    with HASH_FILE.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(
                f'{row["sha256"]}  {row["relative_path"]}\n'
            )

    # Hash the manifest itself
    manifest_sha256 = sha256_file(MANIFEST_CSV)

    summary = {
        "dataset_name": "Sinhala Sign Language Dataset",
        "dataset_version": "v1",
        "status": "PASS" if not errors else "FAIL",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "raw_dataset_path": str(RAW_DIR),
        "total_videos": len(video_files),
        "expected_total_videos": EXPECTED_TOTAL,
        "class_count": len(all_classes),
        "expected_class_count": EXPECTED_CLASSES,
        "split_counts": dict(split_counts),
        "expected_split_counts": EXPECTED_SPLITS,
        "expected_videos_per_class": EXPECTED_PER_CLASS,
        "classes": all_classes,
        "class_counts": {
            split: dict(sorted(class_counts[split].items()))
            for split in EXPECTED_SPLITS
        },
        "exact_duplicate_hash_count": len(duplicate_hashes),
        "exact_duplicates": duplicate_hashes,
        "manifest_csv": MANIFEST_CSV.name,
        "manifest_sha256": manifest_sha256,
        "hash_list_file": HASH_FILE.name,
        "validation_errors": errors,
        "raw_dataset_policy": (
            "Frozen Dataset v1. Do not rename, modify, delete, move, "
            "trim, resize, overwrite, or add raw recordings."
        ),
    }

    with SUMMARY_JSON.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            summary,
            f,
            indent=2,
            ensure_ascii=False,
        )

    # Console evidence
  
  
    print("DATASET V1 FREEZE RESULT")
    print(f"Total videos : {len(video_files)}")
    print(f"Classes      : {len(all_classes)}")
    print()

    print("Split counts:")
    for split in ("train", "validation", "test"):
        print(
            f"  {split:<10} "
            f"{split_counts[split]:>4}"
        )

    print()
    print(f"Exact duplicate hashes : {len(duplicate_hashes)}")
    print()

    print(f"Manifest CSV : {MANIFEST_CSV}")
    print(f"Hash list    : {HASH_FILE}")
    print(f"Summary JSON : {SUMMARY_JSON}")
    print()
    print(f"Manifest SHA-256:")
    print(manifest_sha256)
    print()

    if errors:
        print("FINAL RESULT: FAIL")
        print()

        for error in errors:
            print(f"[ERROR] {error}")

        raise SystemExit(1)

    else:
        print("FINAL RESULT: PASS")
        print()
        print("Dataset v1 is structurally verified and cryptographically frozen.")
        print("The 01_raw_videos directory must remain unchanged from this point.")


if __name__ == "__main__":
    main()