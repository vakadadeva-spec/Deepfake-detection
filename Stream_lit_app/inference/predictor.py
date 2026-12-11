from __future__ import annotations

import inspect
import sys
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from facenet_pytorch import MTCNN

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from models.deepfake_model import DualBranchBiLSTMDetector

# ==================== PREPROCESSING CONSTANTS (MATCH TRAINING) ====================
SEQ_LENGTH = 20
FRAME_STRIDE = 3
START_OFFSET = 0.15
IMAGE_SIZE = (224, 224)
PADDING = 0.20
CONF_THRESHOLD = 0.90
DETECT_MAX_SIDE = 640
DEFAULT_THRESHOLD = 0.50

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

DEFAULT_MODEL_PATH = APP_ROOT / "saved_models" / "best_deepfake_model.pth"
# ==================================================================================


def load_detector_model(
    model_path: str | Path = DEFAULT_MODEL_PATH,
    lstm_hidden: int = 256,
    dropout: float = 0.4,
) -> tuple[DualBranchBiLSTMDetector, dict[str, Any]]:
    """Load DualBranchBiLSTMDetector weights safely onto CPU."""
    resolved_path = Path(model_path)
    if not resolved_path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {resolved_path}")

    device = torch.device("cpu")
    init_params = inspect.signature(DualBranchBiLSTMDetector.__init__).parameters
    kwargs: dict[str, Any] = {"lstm_hidden": lstm_hidden, "dropout": dropout}
    if "pretrained_backbone" in init_params:
        kwargs["pretrained_backbone"] = False

    model = DualBranchBiLSTMDetector(**kwargs).to(device)
    checkpoint = torch.load(resolved_path, map_location=device, weights_only=True)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        meta = {
            "epoch": checkpoint.get("epoch"),
            "val_auc": checkpoint.get("val_auc"),
            "val_acc": checkpoint.get("val_acc"),
        }
    else:
        state_dict = checkpoint
        meta = {}

    model.load_state_dict(state_dict)
    model.eval()
    return model, meta


def load_face_detector() -> MTCNN:
    """Initialize CPU-only MTCNN face detector matching training parameters."""
    return MTCNN(keep_all=True, device="cpu", post_process=False)


class DeepfakePredictor:
    """Decoupled CPU-only inference backend for the Dual-Branch Deepfake Video Detector."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        model: DualBranchBiLSTMDetector | None = None,
        mtcnn: MTCNN | None = None,
        checkpoint_meta: dict[str, Any] | None = None,
    ) -> None:
        self.device = torch.device("cpu")
        self.model_path = Path(model_path)
        self._hook_lock = threading.Lock()

        if model is None:
            self.model, self.checkpoint_meta = load_detector_model(self.model_path)
        else:
            self.model = model.to(self.device)
            self.model.eval()
            self.checkpoint_meta = checkpoint_meta or {}

        self.mtcnn = mtcnn if mtcnn is not None else load_face_detector()

    def _detect_and_crop_rgb(self, frame_bgr: np.ndarray) -> np.ndarray | None:
        """Detect the largest confident face and return a 224x224 RGB crop."""
        h, w = frame_bgr.shape[:2]
        scale = min(1.0, DETECT_MAX_SIDE / max(h, w))
        small_bgr = (
            cv2.resize(frame_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            if scale < 1.0
            else frame_bgr
        )
        small_rgb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB)

        boxes, probs = self.mtcnn.detect(small_rgb)
        if boxes is None or probs is None:
            return None

        valid = [
            (box, prob)
            for box, prob in zip(boxes, probs)
            if prob is not None and float(prob) >= CONF_THRESHOLD
        ]
        if not valid:
            return None

        best_box, _ = max(
            valid,
            key=lambda item: (item[0][2] - item[0][0]) * (item[0][3] - item[0][1]),
        )
        x1, y1, x2, y2 = [int(round(coord / scale)) for coord in best_box]

        fw, fh = x2 - x1, y2 - y1
        if fw <= 0 or fh <= 0:
            return None

        px, py = int(fw * PADDING), int(fh * PADDING)
        cx1, cy1 = max(0, x1 - px), max(0, y1 - py)
        cx2, cy2 = min(w, x2 + px), min(h, y2 + py)

        crop_bgr = frame_bgr[cy1:cy2, cx1:cx2]
        if crop_bgr.size == 0:
            return None

        resized_bgr = cv2.resize(crop_bgr, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)

    def extract_face_sequence(self, video_path: str | Path) -> tuple[list[np.ndarray], int]:
        """
        Sample up to 20 strided frames starting at 15% offset, extract largest face
        per frame, and pad by repeating the last valid crop if fewer than 20 are found.

        Returns:
            crops_rgb: List of 20 RGB uint8 numpy arrays of shape (224, 224, 3).
            frames_extracted: Number of unique face crops detected before padding.
        """
        path = Path(video_path)
        if not path.is_file():
            raise FileNotFoundError(f"Video file not found: {path}")

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise OSError(f"Could not open video file: {path.name}")

        crops_rgb: list[np.ndarray] = []
        try:
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            needed_span = SEQ_LENGTH * FRAME_STRIDE

            if total_frames > 0:
                start_frame = (
                    min(int(total_frames * START_OFFSET), total_frames - needed_span)
                    if total_frames > needed_span
                    else 0
                )
            else:
                start_frame = 0

            pos = 0
            while pos < start_frame:
                if not cap.grab():
                    break
                pos += 1

            while len(crops_rgb) < SEQ_LENGTH:
                ok, frame_bgr = cap.read()
                pos += 1
                if not ok or frame_bgr is None:
                    break

                face_rgb = self._detect_and_crop_rgb(frame_bgr)
                if face_rgb is not None:
                    crops_rgb.append(face_rgb)

                for _ in range(FRAME_STRIDE - 1):
                    if not cap.grab():
                        break
                    pos += 1
        finally:
            cap.release()

        frames_extracted = len(crops_rgb)
        if frames_extracted == 0:
            raise ValueError(
                "No faces were detected with sufficient confidence (>= 0.90). "
                "Please upload a video with a clearly visible face."
            )

        while len(crops_rgb) < SEQ_LENGTH:
            crops_rgb.append(crops_rgb[-1].copy())

        return crops_rgb, frames_extracted

    @staticmethod
    def preprocess_crops(crops_rgb: list[np.ndarray]) -> torch.Tensor:
        """Normalize RGB face crops with ImageNet stats into shape (1, 20, 3, 224, 224)."""
        frames = []
        for img_rgb in crops_rgb:
            arr = img_rgb.astype(np.float32) / 255.0
            arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
            frames.append(np.transpose(arr, (2, 0, 1)))

        seq = np.stack(frames, axis=0)
        return torch.from_numpy(seq).unsqueeze(0)

    def _run_model(self, input_tensor: torch.Tensor) -> tuple[float, list[float]]:
        """Execute CPU forward pass inside torch.inference_mode() and capture attention weights."""
        input_tensor = input_tensor.to(self.device)

        with torch.inference_mode():
            if hasattr(self.model, "forward_with_attention"):
                logit, attn_weights = self.model.forward_with_attention(input_tensor)
            else:
                captured: list[torch.Tensor] = []

                def _attn_hook(_module: torch.nn.Module, _inputs: tuple[Any, ...], output: torch.Tensor) -> None:
                    captured.append(output.detach())

                with self._hook_lock:
                    handle = self.model.attn.register_forward_hook(_attn_hook)
                    try:
                        logit = self.model(input_tensor)
                    finally:
                        handle.remove()

                if not captured:
                    raise RuntimeError("Failed to capture temporal attention weights from model.attn.")
                attn_weights = torch.softmax(captured[0], dim=1).squeeze(-1)

            fake_prob = float(torch.sigmoid(logit).item())
            weights_list = [float(w) for w in attn_weights.squeeze(0).cpu().tolist()]

        return fake_prob, weights_list

    def predict(self, video_path: str | Path, threshold: float = DEFAULT_THRESHOLD) -> dict[str, Any]:
        """
        Run end-to-end CPU deepfake detection on a video file.

        Args:
            video_path: Path to the video file.
            threshold: Decision boundary on fake_probability (default 0.50).

        Returns:
            Dictionary with keys:
              - label: 'REAL' or 'FAKE'
              - fake_probability: float in [0.0, 1.0]
              - confidence: float percentage in [0.0, 100.0]
              - frames_extracted: int (unique faces detected before padding)
              - face_crops_rgb: list of 20 uint8 RGB numpy arrays (224, 224, 3)
              - frame_attention_weights: list of 20 normalized floats summing to 1.0
              - inference_time_sec: float end-to-end duration in seconds
        """
        t_start = time.perf_counter()

        crops_rgb, frames_extracted = self.extract_face_sequence(video_path)
        input_tensor = self.preprocess_crops(crops_rgb)
        fake_probability, frame_attention_weights = self._run_model(input_tensor)

        label = "FAKE" if fake_probability >= threshold else "REAL"
        confidence = (
            fake_probability * 100.0
            if label == "FAKE"
            else (1.0 - fake_probability) * 100.0
        )

        inference_time_sec = round(time.perf_counter() - t_start, 3)

        return {
            "label": label,
            "fake_probability": fake_probability,
            "confidence": confidence,
            "frames_extracted": frames_extracted,
            "face_crops_rgb": crops_rgb,
            "frame_attention_weights": frame_attention_weights,
            "inference_time_sec": inference_time_sec,
        }

