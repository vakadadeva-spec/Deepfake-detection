from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

PROJECT_ROOT = Path(r"C:\my space\FYP")
FACES_ROOT   = PROJECT_ROOT / "dataset" / "faces"
MANIFEST_CSV = FACES_ROOT / "manifest.csv"

SEQ_LENGTH = 20
IMG_SIZE   = 224

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class DeepfakeVideoDataset(Dataset):
    """Loads 20-frame face crop sequences per video from manifest.csv."""

    def __init__(self, df: pd.DataFrame, faces_root: Path, seq_length: int = SEQ_LENGTH, training: bool = False):
        self.faces_root = faces_root
        self.seq_length = seq_length
        self.training = training

        valid_rows = []
        for row in df.itertuples():
            folder = faces_root / row.split / row.label / f"{row.method}__{row.video_id}"
            imgs = sorted(folder.glob("frame_*.jpg"))
            if len(imgs) > 0:
                valid_rows.append({
                    "video_id": row.video_id,
                    "label": 1.0 if str(row.label).upper() == "FAKE" else 0.0,
                    "method": row.method,
                    "split": row.split,
                    "image_paths": [str(p) for p in imgs],
                })
        self.samples = valid_rows

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        item = self.samples[idx]
        paths = item["image_paths"]

        # Ensure exact sequence length of SEQ_LENGTH (pad by repeating last valid frame if < 20)
        if len(paths) >= self.seq_length:
            selected = paths[: self.seq_length]
        else:
            selected = paths + [paths[-1]] * (self.seq_length - len(paths))

        # Consistent horizontal flip across all frames of the video during training
        do_flip = self.training and (np.random.rand() < 0.5)

        frames = []
        for p in selected:
            img = cv2.imread(p)
            if img is None:
                raise RuntimeError(f"Corrupt frame image: {p}")
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            if img.shape[0] != IMG_SIZE or img.shape[1] != IMG_SIZE:
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            if do_flip:
                img = np.ascontiguousarray(img[:, ::-1, :])

            arr = img.astype(np.float32) / 255.0
            arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
            arr = np.transpose(arr, (2, 0, 1))  # (3, H, W)
            frames.append(arr)

        seq_tensor = torch.from_numpy(np.stack(frames, axis=0))  # (20, 3, 224, 224)
        label_tensor = torch.tensor(item["label"], dtype=torch.float32)
        return seq_tensor, label_tensor, item["method"]


def get_dataloaders(batch_size: int = 4, num_workers: int = 2):
    if not MANIFEST_CSV.is_file():
        raise FileNotFoundError(f"Manifest not found at {MANIFEST_CSV}. Finish preprocessing first.")

    manifest = pd.read_csv(MANIFEST_CSV)
    train_df = manifest[manifest["split"] == "train"].reset_index(drop=True)
    val_df   = manifest[manifest["split"] == "val"].reset_index(drop=True)
    test_df  = manifest[manifest["split"] == "test"].reset_index(drop=True)

    train_ds = DeepfakeVideoDataset(train_df, FACES_ROOT, training=True)
    val_ds   = DeepfakeVideoDataset(val_df, FACES_ROOT, training=False)
    test_ds  = DeepfakeVideoDataset(test_df, FACES_ROOT, training=False)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )

    return train_loader, val_loader, test_loader