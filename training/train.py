import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, roc_auc_score
from tqdm import tqdm

PROJECT_ROOT = Path(r"C:\my space\FYP")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.deepfake_model import DualBranchBiLSTMDetector
from training.data_loader import get_dataloaders

# ==================== HYPERPARAMETERS ====================
SAVED_MODELS_DIR = PROJECT_ROOT / "saved_models"
RESULTS_DIR      = PROJECT_ROOT / "results"

BATCH_SIZE    = 4       # 4 videos x 20 frames = 80 frames per step (safe for 4GB VRAM)
ACCUM_STEPS   = 4       # Effective batch size = 16 videos
EPOCHS        = 20
FREEZE_EPOCHS = 3       # Warm up SRM + Fusion + Bi-LSTM before unfreezing EfficientNet
LR_HEAD       = 3e-4
LR_BACKBONE   = 5e-5
WEIGHT_DECAY  = 1e-4
PATIENCE      = 5       # Early stopping patience on val_auc
SEED          = 42
# =========================================================


def seed_everything(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def validate(model: nn.Module, loader, criterion, device: torch.device):
    model.eval()
    total_loss = 0.0
    all_probs, all_targets = [], []

    for videos, labels, _ in tqdm(loader, desc="Validation", leave=False):
        videos = videos.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast("cuda"):
            logits = model(videos)
            loss = criterion(logits, labels)

        total_loss += loss.item() * videos.size(0)
        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.extend(probs.tolist())
        all_targets.extend(labels.cpu().numpy().tolist())

    avg_loss = total_loss / len(loader.dataset)
    preds = [1 if p >= 0.5 else 0 for p in all_probs]
    acc = accuracy_score(all_targets, preds)
    auc = roc_auc_score(all_targets, all_probs)
    return avg_loss, acc, auc


def main():
    seed_everything(SEED)
    SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available. Check PyTorch GPU installation.")
    device = torch.device("cuda:0")
    print(f"[OK] Training on GPU: {torch.cuda.get_device_name(0)}")

    train_loader, val_loader, _ = get_dataloaders(batch_size=BATCH_SIZE, num_workers=2)
    print(f"Train videos: {len(train_loader.dataset)} | Val videos: {len(val_loader.dataset)}")

    model = DualBranchBiLSTMDetector(lstm_hidden=256, dropout=0.4).to(device)

    # Stage 1: Freeze EfficientNet backbone initially so Bi-LSTM & SRM stabilize first
    model.set_backbone_trainable(False)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR_HEAD,
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda")

    best_val_auc = 0.0
    epochs_no_improve = 0
    history = []

    best_model_path  = SAVED_MODELS_DIR / "best_deepfake_model.pth"
    final_model_path = SAVED_MODELS_DIR / "final_deepfake_model.pth"
    history_csv_path = RESULTS_DIR / "training_history.csv"

    for epoch in range(1, EPOCHS + 1):
        # Stage 2: Unfreeze full model after FREEZE_EPOCHS
        if epoch == FREEZE_EPOCHS + 1:
            print("\n[INFO] Unfreezing EfficientNet-B0 backbone for end-to-end fine-tuning...")
            model.set_backbone_trainable(True)
            optimizer = torch.optim.AdamW(
                [
                    {"params": model.spatial_features.parameters(), "lr": LR_BACKBONE},
                    {"params": model.noise_branch.parameters(), "lr": LR_HEAD * 0.5},
                    {"params": model.fusion.parameters(), "lr": LR_HEAD * 0.5},
                    {"params": model.bilstm.parameters(), "lr": LR_HEAD * 0.5},
                    {"params": model.attn.parameters(), "lr": LR_HEAD * 0.5},
                    {"params": model.classifier.parameters(), "lr": LR_HEAD * 0.5},
                ],
                weight_decay=WEIGHT_DECAY,
            )
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

        model.train()
        running_loss = 0.0
        train_probs, train_targets = [], []
        optimizer.zero_grad(set_to_none=True)

        pbar = tqdm(train_loader, desc=f"Epoch {epoch:02d}/{EPOCHS:02d} [Train]")
        for step, (videos, labels, _) in enumerate(pbar, start=1):
            videos = videos.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.amp.autocast("cuda"):
                logits = model(videos)
                loss = criterion(logits, labels) / ACCUM_STEPS

            scaler.scale(loss).backward()

            if step % ACCUM_STEPS == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            running_loss += (loss.item() * ACCUM_STEPS) * videos.size(0)
            probs = torch.sigmoid(logits.detach()).cpu().numpy()
            train_probs.extend(probs.tolist())
            train_targets.extend(labels.cpu().numpy().tolist())
            pbar.set_postfix(loss=f"{loss.item() * ACCUM_STEPS:.4f}")

        train_loss = running_loss / len(train_loader.dataset)
        train_acc = accuracy_score(train_targets, [1 if p >= 0.5 else 0 for p in train_probs])
        train_auc = roc_auc_score(train_targets, train_probs)

        val_loss, val_acc, val_auc = validate(model, val_loader, criterion, device)
        scheduler.step(val_auc)

        print(
            f"Epoch {epoch:02d} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} AUC: {train_auc:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} AUC: {val_auc:.4f}"
        )

        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "train_acc": round(train_acc, 5),
            "train_auc": round(train_auc, 5),
            "val_loss": round(val_loss, 5),
            "val_acc": round(val_acc, 5),
            "val_auc": round(val_auc, 5),
        })
        pd.DataFrame(history).to_csv(history_csv_path, index=False)

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            epochs_no_improve = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_auc": val_auc,
                "val_acc": val_acc,
            }, best_model_path)
            print(f"  --> Saved new best model ({best_model_path.name}, Val AUC: {val_auc:.4f})")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= PATIENCE:
                print(f"\n[EARLY STOPPING] No validation AUC improvement for {PATIENCE} epochs.")
                break

    torch.save(model.state_dict(), final_model_path)
    print("\nTraining finished!")
    print(f"Best Model : {best_model_path} (Best Val AUC: {best_val_auc:.4f})")
    print(f"Final Model: {final_model_path}")


if __name__ == "__main__":
    main()