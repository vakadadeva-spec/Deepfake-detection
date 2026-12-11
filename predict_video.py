import argparse
import sys
from pathlib import Path
import cv2
import numpy as np
import torch
from facenet_pytorch import MTCNN

PROJECT_ROOT = Path(r"C:\my space\FYP")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.deepfake_model import DualBranchBiLSTMDetector

# ==================== CONFIGURATION ====================
DEFAULT_MODEL_PATH = PROJECT_ROOT / "saved_models" / "best_deepfake_model.pth"
PREVIEW_OUT_PATH   = PROJECT_ROOT / "results" / "prediction_preview.jpg"

SEQ_LENGTH      = 20
FRAME_STRIDE    = 3
START_OFFSET    = 0.15
IMAGE_SIZE      = (224, 224)
PADDING         = 0.20
CONF_THRESHOLD  = 0.90
DETECT_MAX_SIDE = 640
DECISION_THRESH = 0.50  # Lower to ~0.42 if you want higher sensitivity to subtle fakes

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
# =======================================================


def detect_and_crop(mtcnn: MTCNN, frame_bgr: np.ndarray) -> np.ndarray | None:
    h, w = frame_bgr.shape[:2]
    scale = min(1.0, DETECT_MAX_SIDE / max(h, w))
    small_bgr = (
        cv2.resize(frame_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else frame_bgr
    )
    small_rgb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB)

    boxes, probs = mtcnn.detect(small_rgb)
    if boxes is None or probs is None:
        return None

    valid = [(b, p) for b, p in zip(boxes, probs) if p is not None and p >= CONF_THRESHOLD]
    if not valid:
        return None

    best_box, _ = max(valid, key=lambda item: (item[0][2] - item[0][0]) * (item[0][3] - item[0][1]))
    x1, y1, x2, y2 = [int(round(c / scale)) for c in best_box]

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


def extract_video_sequence(video_path: Path, device: torch.device) -> list[np.ndarray]:
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Could not open video file: {video_path}")

    mtcnn = MTCNN(keep_all=True, device=device, post_process=False)
    crops_bgr = []

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            raise ValueError("Video contains 0 readable frames.")

        needed_span = SEQ_LENGTH * FRAME_STRIDE
        start_frame = (
            min(int(total_frames * START_OFFSET), total_frames - needed_span)
            if total_frames > needed_span
            else 0
        )

        pos = 0
        while pos < start_frame:
            if not cap.grab():
                break
            pos += 1

        while len(crops_bgr) < SEQ_LENGTH:
            ok, frame = cap.read()
            pos += 1
            if not ok or frame is None:
                break

            face = detect_and_crop(mtcnn, frame)
            if face is not None:
                crops_bgr.append(face)

            for _ in range(FRAME_STRIDE - 1):
                if not cap.grab():
                    break
                pos += 1
    finally:
        cap.release()
        del mtcnn
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if len(crops_bgr) == 0:
        raise RuntimeError("No faces detected in the video. Cannot classify.")

    # Pad sequence to SEQ_LENGTH by repeating the last valid face crop if < 20 frames found
    while len(crops_bgr) < SEQ_LENGTH:
        crops_bgr.append(crops_bgr[-1].copy())

    return crops_bgr


def preprocess_crops(crops_bgr: list[np.ndarray]) -> torch.Tensor:
    frames = []
    for img_bgr in crops_bgr:
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img_norm = (img_rgb - IMAGENET_MEAN) / IMAGENET_STD
        frames.append(np.transpose(img_norm, (2, 0, 1)))  # (3, 224, 224)

    seq = np.stack(frames, axis=0)  # (20, 3, 224, 224)
    return torch.from_numpy(seq).unsqueeze(0)  # (1, 20, 3, 224, 224)


def save_preview_grid(crops_bgr: list[np.ndarray], label: str, fake_prob: float, out_path: Path):
    """Save a 1x5 strip of extracted face crops with the prediction banner."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sample_indices = np.linspace(0, len(crops_bgr) - 1, 5, dtype=int)
    strip = np.hstack([crops_bgr[i] for i in sample_indices])

    banner_h = 54
    banner = np.zeros((banner_h, strip.shape[1], 3), dtype=np.uint8)
    color = (40, 40, 220) if label == "FAKE" else (40, 180, 40)
    conf = fake_prob * 100 if label == "FAKE" else (1.0 - fake_prob) * 100
    text = f"PREDICTION: {label}   |   Confidence: {conf:.2f}%   |   Fake Score: {fake_prob:.4f}"

    cv2.putText(banner, text, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
    combined = np.vstack([banner, strip])
    cv2.imwrite(str(out_path), combined)


@torch.no_grad()
def predict_single_video(video_path: Path, model_path: Path, threshold: float = DECISION_THRESH):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if not model_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {model_path}")

    print(f"1. Extracting face sequence from: {video_path.name}")
    crops_bgr = extract_video_sequence(video_path, device)
    input_tensor = preprocess_crops(crops_bgr).to(device)

    print(f"2. Loading model weights: {model_path.name} ({device})")
    model = DualBranchBiLSTMDetector(lstm_hidden=256, dropout=0.4).to(device)
    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    state_dict = checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
    model.load_state_dict(state_dict)
    model.eval()

    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        logit = model(input_tensor)
        fake_prob = float(torch.sigmoid(logit).item())

    label = "FAKE" if fake_prob >= threshold else "REAL"
    confidence = fake_prob * 100 if label == "FAKE" else (1.0 - fake_prob) * 100

    save_preview_grid(crops_bgr, label, fake_prob, PREVIEW_OUT_PATH)

    print("\n" + "=" * 52)
    print(f"VIDEO      : {video_path.name}")
    print(f"PREDICTION : {label}")
    print(f"CONFIDENCE : {confidence:.2f}%  (Fake probability: {fake_prob:.4f})")
    print(f"PREVIEW    : {PREVIEW_OUT_PATH}")
    print("=" * 52)


def main():
    parser = argparse.ArgumentParser(description="Run Deepfake Detection on a single video.")
    parser.add_argument("video", type=Path, help="Path to the input .mp4/.avi/.mov video")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="Path to .pth checkpoint")
    parser.add_argument("--threshold", type=float, default=DECISION_THRESH, help="Classification threshold (default: 0.50)")
    args = parser.parse_args()

    predict_single_video(args.video, args.model, args.threshold)


if __name__ == "__main__":
    main()