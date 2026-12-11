import argparse
import csv
import random
import shutil
from pathlib import Path
import cv2
import pandas as pd

DEFAULT_ROOT = Path(r"C:\my space\FYP\dataset\FaceForensics++_C23")
CATEGORIES = [
    "original",
    "DeepFakeDetection",
    "Deepfakes",
    "Face2Face",
    "FaceShifter",
    "FaceSwap",
    "NeuralTextures",
]
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


def format_size(num_bytes: int) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if num_bytes < 1024:
            return f"{num_bytes:.1f} {unit}"
        num_bytes /= 1024
    return f"{num_bytes:.1f} PB"


def check_video_readable(video_path: Path) -> tuple[bool, str]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return False, "cannot_open"
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    ok1, _ = cap.read()
    if not ok1 or total <= 0:
        cap.release()
        return False, "first_frame_failed"

    if total > 10:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, total - 5))
        ok2, _ = cap.read()
        if not ok2:
            cap.release()
            return False, "end_frame_truncated"

    cap.release()
    return True, f"{w}x{h}, {total} frames, {fps:.0f} fps"


def main():
    parser = argparse.ArgumentParser(description="Verify FaceForensics++ C23 dataset against CSV files.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Path to FaceForensics++_C23")
    parser.add_argument("--sample", type=int, default=5, help="Random videos per folder to decode-test")
    parser.add_argument("--full", action="store_true", help="Decode-test EVERY video on disk (slow)")
    args = parser.parse_args()

    root = args.root
    csv_dir = root / "csv"
    problems = []

    print("=" * 72)
    print(f"Verifying: {root}")
    print("=" * 72)

    if not root.is_dir():
        print(f"[FAIL] Root directory does not exist: {root}")
        return
    if not csv_dir.is_dir():
        print(f"[FAIL] csv directory does not exist: {csv_dir}")
        return

    summary = []
    total_disk_files = 0
    total_bytes = 0

    print("\n--- 1. Checking CSV entries vs files on disk ---")
    for cat in CATEGORIES:
        cat_dir = root / cat
        cat_csv = csv_dir / f"{cat}.csv"

        if not cat_dir.is_dir():
            print(f"[FAIL] Missing folder: {cat_dir}")
            problems.append({"category": cat, "file": str(cat_dir), "issue": "missing_folder"})
            continue
        if not cat_csv.is_file():
            print(f"[FAIL] Missing CSV: {cat_csv}")
            problems.append({"category": cat, "file": str(cat_csv), "issue": "missing_csv"})
            continue

        df = pd.read_csv(cat_csv)
        if not {"File Path", "Label"}.issubset(df.columns):
            print(f"[FAIL] {cat}.csv missing 'File Path' or 'Label' columns (found {list(df.columns)})")
            continue

        expected_names = set()
        missing_count = 0
        zero_byte_count = 0
        label_counts = {}

        for fp, lbl in zip(df["File Path"], df["Label"]):
            fname = Path(str(fp)).name
            lbl_str = str(lbl).strip().upper()
            label_counts[lbl_str] = label_counts.get(lbl_str, 0) + 1
            expected_names.add(fname)

            fpath = cat_dir / fname
            if not fpath.is_file():
                missing_count += 1
                problems.append({"category": cat, "file": fname, "issue": "missing_on_disk"})
            elif fpath.stat().st_size == 0:
                zero_byte_count += 1
                problems.append({"category": cat, "file": fname, "issue": "zero_byte_file"})

        disk_files = [p for p in cat_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS]
        extra_files = [p.name for p in disk_files if p.name not in expected_names]
        for ef in extra_files:
            problems.append({"category": cat, "file": ef, "issue": "extra_file_not_in_csv"})

        folder_bytes = sum(p.stat().st_size for p in disk_files)
        total_disk_files += len(disk_files)
        total_bytes += folder_bytes

        lbl_summary = ",".join(f"{k}={v}" for k, v in sorted(label_counts.items()))
        summary.append({
            "folder": cat,
            "on_disk": len(disk_files),
            "in_csv": len(df),
            "missing": missing_count,
            "0_byte": zero_byte_count,
            "extra": len(extra_files),
            "labels": lbl_summary,
            "size": format_size(folder_bytes),
        })

        if missing_count == 0 and zero_byte_count == 0:
            print(f"[OK]   {cat}: {len(disk_files)}/{len(df)} files verified ({format_size(folder_bytes)})")
        else:
            print(f"[FAIL] {cat}: {missing_count} missing, {zero_byte_count} zero-byte (on disk: {len(disk_files)}/{len(df)})")

    print("\n" + pd.DataFrame(summary).to_string(index=False))
    print(f"TOTAL VIDEOS ON DISK: {total_disk_files} ({format_size(total_bytes)})")

    print("\n--- 2. Video readability / truncation check ---")
    rng = random.Random(42)
    tested_total = 0
    bad_total = 0

    for cat in CATEGORIES:
        cat_dir = root / cat
        if not cat_dir.is_dir():
            continue
        disk_files = sorted(p for p in cat_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS)
        if not disk_files:
            continue

        to_test = disk_files if args.full else rng.sample(disk_files, min(args.sample, len(disk_files)))
        cat_bad = 0
        example_info = ""

        for vp in to_test:
            tested_total += 1
            ok, info = check_video_readable(vp)
            if ok:
                if not example_info:
                    example_info = f"{vp.name}: {info}"
            else:
                cat_bad += 1
                bad_total += 1
                problems.append({"category": cat, "file": vp.name, "issue": f"corrupt_or_truncated ({info})"})

        if cat_bad == 0:
            print(f"[OK]   {cat}: {len(to_test)} tested, all readable (e.g., {example_info})")
        else:
            print(f"[FAIL] {cat}: {cat_bad}/{len(to_test)} failed decode check")

    free_gb = shutil.disk_usage(root).free / (1024 ** 3)
    print(f"\nFree disk space on C:: {free_gb:.1f} GB")

    report_path = Path.cwd() / "verify_problems.csv"
    with open(report_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["category", "file", "issue"])
        writer.writeheader()
        writer.writerows(problems)

    print("=" * 72)
    if not problems:
        print("RESULT: ALL CHECKS PASSED! Every CSV entry exists and is valid.")
    else:
        print(f"RESULT: Found {len(problems)} issue(s). Details saved to: {report_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()