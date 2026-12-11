import csv
import json
import random
import shutil
import time
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
from facenet_pytorch import MTCNN
from tqdm import tqdm

# ==================== CONFIGURATION ====================
DATASET_ROOT = Path(r"C:\my space\FYP\dataset\FaceForensics++_C23")
OUTPUT_ROOT  = Path(r"C:\my space\FYP\dataset\faces")

FAKE_METHODS = ["Deepfakes", "Face2Face", "FaceShifter", "FaceSwap", "NeuralTextures"]
# DeepFakeDetection is excluded (separate actor pool)

TRAIN_PAIRS = 350   # 700 real + 700 fake (140 per method)
VAL_PAIRS   = 75    # 150 real + 150 fake (30 per method)
TEST_PAIRS  = 75    # 150 real + 150 fake (30 per method)

SEQ_LENGTH      = 20      # Consecutive strided frames per video for Bi-LSTM
FRAME_STRIDE    = 3       # Take every 3rd frame (~2.4s window at 25fps)
START_OFFSET    = 0.15    # Skip first 15% of video to avoid black frames/fades
IMAGE_SIZE      = (224, 224)
PADDING         = 0.20    # 20% margin around detected face box
CONF_THRESHOLD  = 0.90
DETECT_MAX_SIDE = 640
SEED            = 42
# =======================================================


def get_gpu_detector() -> MTCNN:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU not detected! Install PyTorch CUDA:\n"
            "pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121"
        )
    device = torch.device("cuda:0")
    print(f"[OK] Using GPU: {torch.cuda.get_device_name(0)}")
    return MTCNN(keep_all=True, device=device, post_process=False)


def build_pair_splits(dataset_root: Path, output_root: Path, seed: int) -> pd.DataFrame:
    """Group IDs into source pairs, catch missing files safely, and build 70/15/15 splits."""
    rng = random.Random(seed)
    csv_root = dataset_root / "csv"

    available = {}
    missing_records = []

    for cat in ["original"] + FAKE_METHODS:
        csv_file = csv_root / f"{cat}.csv"
        if not csv_file.is_file():
            raise FileNotFoundError(f"Required CSV file not found: {csv_file}")

        df = pd.read_csv(csv_file)
        files = {}
        for fp in df["File Path"]:
            name = Path(str(fp)).name
            full_path = dataset_root / cat / name
            try:
                if not full_path.is_file():
                    raise FileNotFoundError(f"Video missing on disk: {full_path}")
                if full_path.stat().st_size == 0:
                    raise ValueError(f"Video is 0 bytes: {full_path}")
                files[full_path.stem] = full_path
            except (FileNotFoundError, ValueError, OSError) as err:
                missing_records.append({"category": cat, "file": name, "error": str(err)})

        available[cat] = files

    missing_log_path = output_root / "missing_files_log.csv"
    with open(missing_log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["category", "file", "error"])
        writer.writeheader()
        writer.writerows(missing_records)

    if missing_records:
        print(f"[INFO] Skipped {len(missing_records)} missing/empty CSV entries (logged to {missing_log_path}).")

    pair_map = {}
    for stem in sorted(available["Deepfakes"].keys()):
        a, b = stem.split("_")
        pair_key = tuple(sorted((a, b)))
        pair_map[pair_key] = (a, b)

    paired_ids = {x for pair in pair_map for x in pair}
    unpaired = sorted(set(available["original"].keys()) - paired_ids)
    for i in range(0, len(unpaired), 2):
        pair_key = tuple(unpaired[i : i + 2])
        pair_map[pair_key] = pair_key

    all_pairs = sorted(pair_map.keys())
    rng.shuffle(all_pairs)

    if len(all_pairs) < (TRAIN_PAIRS + VAL_PAIRS + TEST_PAIRS):
        raise RuntimeError(f"Expected at least 500 pairs, found {len(all_pairs)}")

    split_assignments = {
        "train": all_pairs[:TRAIN_PAIRS],
        "val":   all_pairs[TRAIN_PAIRS : TRAIN_PAIRS + VAL_PAIRS],
        "test":  all_pairs[TRAIN_PAIRS + VAL_PAIRS : TRAIN_PAIRS + VAL_PAIRS + TEST_PAIRS],
    }

    records = []
    for split_name, pairs in split_assignments.items():
        for pair in pairs:
            for vid_id in pair:
                if vid_id in available["original"]:
                    records.append({
                        "split": split_name,
                        "label": "REAL",
                        "method": "original",
                        "video_id": vid_id,
                        "pair": f"{pair[0]}_{pair[1]}",
                        "path": str(available["original"][vid_id]),
                    })

        fake_quota = len(pairs) * 2 // len(FAKE_METHODS)
        for method in FAKE_METHODS:
            candidates = []
            for a, b in pairs:
                for stem in (f"{a}_{b}", f"{b}_{a}"):
                    if stem in available[method]:
                        candidates.append((stem, f"{a}_{b}", available[method][stem]))
            rng.shuffle(candidates)
            for stem, pair_str, fpath in candidates[:fake_quota]:
                records.append({
                    "split": split_name,
                    "label": "FAKE",
                    "method": method,
                    "video_id": stem,
                    "pair": pair_str,
                    "path": str(fpath),
                })

    return pd.DataFrame(records)


def detect_and_crop_gpu(mtcnn: MTCNN, frame_bgr: np.ndarray) -> np.ndarray | None:
    h, w = frame_bgr.shape[:2]
    scale = min(1.0, DETECT_MAX_SIDE / max(h, w))
    small_bgr = cv2.resize(frame_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1.0 else frame_bgr
    small_rgb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB)

    boxes, probs = mtcnn.detect(small_rgb)
    if boxes is None or probs is None:
        return None

    valid = [(box, prob) for box, prob in zip(boxes, probs) if prob is not None and prob >= CONF_THRESHOLD]
    if not valid:
        return None

    best_box, _ = max(valid, key=lambda item: (item[0][2] - item[0][0]) * (item[0][3] - item[0][1]))
    x1, y1, x2, y2 = [int(round(coord / scale)) for coord in best_box]

    fw, fh = x2 - x1, y2 - y1
    if fw <= 0 or fh <= 0:
        return None

    px, py = int(fw * PADDING), int(fh * PADDING)
    cx1, cy1 = max(0, x1 - px), max(0, y1 - py)
    cx2, cy2 = min(w, x2 + px), min(h, y2 + py)

    crop = frame_bgr[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return None

    return cv2.resize(crop, IMAGE_SIZE, interpolation=cv2.INTER_AREA)


def process_video(mtcnn: MTCNN, video_path: Path, out_dir: Path) -> dict:
    stats = {"checked": 0, "saved": 0, "no_face": 0, "error": ""}
    try:
        if not video_path.is_file():
            raise FileNotFoundError(f"Missing video: {video_path}")

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise IOError(f"Cannot open video: {video_path}")

        try:
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total_frames <= 0:
                stats["error"] = "zero_frames"
                return stats

            needed_span = SEQ_LENGTH * FRAME_STRIDE
            start_frame = min(int(total_frames * START_OFFSET), total_frames - needed_span) if total_frames > needed_span else 0

            out_dir.mkdir(parents=True, exist_ok=True)
            pos = 0
            while pos < start_frame:
                if not cap.grab():
                    break
                pos += 1

            saved_idx = 0
            while saved_idx < SEQ_LENGTH:
                ok, frame = cap.read()
                pos += 1
                if not ok or frame is None:
                    break

                stats["checked"] += 1
                face_crop = detect_and_crop_gpu(mtcnn, frame)

                if face_crop is None:
                    stats["no_face"] += 1
                else:
                    saved_idx += 1
                    out_file = out_dir / f"frame_{saved_idx:03d}.jpg"
                    cv2.imwrite(str(out_file), face_crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    stats["saved"] += 1

                for _ in range(FRAME_STRIDE - 1):
                    if not cap.grab():
                        break
                    pos += 1
        finally:
            cap.release()

        (out_dir / "done.json").write_text(json.dumps(stats))
        return stats
    except (FileNotFoundError, IOError, OSError) as exc:
        stats["error"] = f"{type(exc).__name__}: {exc}"
        return stats


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    mtcnn = get_gpu_detector()

    free_gb = shutil.disk_usage(OUTPUT_ROOT).free / (1024 ** 3)
    print(f"Free disk space on C:: {free_gb:.1f} GB")

    manifest_path = OUTPUT_ROOT / "manifest.csv"
    if manifest_path.is_file():
        manifest = pd.read_csv(manifest_path)
    else:
        print("Building leak-free pair splits (1000 REAL + 1000 FAKE)...")
        manifest = build_pair_splits(DATASET_ROOT, OUTPUT_ROOT, SEED)
        manifest.to_csv(manifest_path, index=False)

    print("\nDataset split summary:")
    print(manifest.groupby(["split", "label", "method"]).size().unstack(fill_value=0))
    print("-" * 65)

    todo = []
    for row in manifest.itertuples():
        out_dir = OUTPUT_ROOT / row.split / row.label / f"{row.method}__{row.video_id}"
        if not (out_dir / "done.json").is_file():
            todo.append((row, out_dir))

    print(f"Remaining videos: {len(todo)} / {len(manifest)}\n")
    t0 = time.time()
    for row, out_dir in tqdm(todo, desc="GPU Face Extraction", unit="vid"):
        process_video(mtcnn, Path(row.path), out_dir)

    print(f"\nCompleted in {(time.time() - t0) / 60:.1f} minutes.")

    summary_rows = []
    for split in ["train", "val", "test"]:
        for label in ["REAL", "FAKE"]:
            sub = manifest[(manifest.split == split) & (manifest.label == label)]
            checked_f = saved_f = no_face_f = short_vids = 0
            for r in sub.itertuples():
                dfile = OUTPUT_ROOT / r.split / r.label / f"{r.method}__{r.video_id}" / "done.json"
                if dfile.is_file():
                    st = json.loads(dfile.read_text())
                    checked_f += st["checked"]
                    saved_f += st["saved"]
                    no_face_f += st["no_face"]
                    if st["saved"] < SEQ_LENGTH:
                        short_vids += 1
            summary_rows.append({
                "split": split,
                "label": label,
                "videos": len(sub),
                "faces_saved": saved_f,
                "short_vids(<20)": short_vids,
                "no_face_%": round(100 * no_face_f / max(checked_f, 1), 1),
            })

    print("\nFinal Face Extraction Report:")
    print(pd.DataFrame(summary_rows).to_string(index=False))


if __name__ == "__main__":
    main()