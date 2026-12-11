import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from tqdm import tqdm

PROJECT_ROOT = Path(r"C:\my space\FYP")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.deepfake_model import DualBranchBiLSTMDetector
from training.data_loader import get_dataloaders

MODEL_PATH  = PROJECT_ROOT / "saved_models" / "best_deepfake_model.pth"
RESULTS_DIR = PROJECT_ROOT / "results"


@torch.no_grad()
def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Trained checkpoint not found: {MODEL_PATH}")

    _, _, test_loader = get_dataloaders(batch_size=4, num_workers=2)
    print(f"Evaluating on {len(test_loader.dataset)} test videos using {device}...")

    model = DualBranchBiLSTMDetector(lstm_hidden=256, dropout=0.4).to(device)
    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    all_probs, all_targets, all_methods = [], [], []

    for videos, labels, methods in tqdm(test_loader, desc="Testing"):
        videos = videos.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits = model(videos)
        probs = torch.sigmoid(logits).cpu().numpy()

        all_probs.extend(probs.tolist())
        all_targets.extend(labels.numpy().tolist())
        all_methods.extend(list(methods))

    y_true = np.array(all_targets, dtype=int)
    y_prob = np.array(all_probs)
    y_pred = (y_prob >= 0.5).astype(int)

    overall_acc = accuracy_score(y_true, y_pred)
    overall_auc = roc_auc_score(y_true, y_prob)
    cm = confusion_matrix(y_true, y_pred)
    cls_report = classification_report(y_true, y_pred, target_names=["REAL", "FAKE"], digits=4)

    # Per-method accuracy breakdown for project report
    df_res = pd.DataFrame({"method": all_methods, "true": y_true, "pred": y_pred, "prob": y_prob})
    method_rows = []
    for method, grp in df_res.groupby("method"):
        m_acc = accuracy_score(grp["true"], grp["pred"])
        method_rows.append({"Method": method, "Videos": len(grp), "Accuracy (%)": round(m_acc * 100, 2)})
    method_df = pd.DataFrame(method_rows)

    report_text = (
        f"====================================================\n"
        f"TEST SET EVALUATION REPORT\n"
        f"Checkpoint: {MODEL_PATH.name} (Epoch {checkpoint.get('epoch', 'N/A')})\n"
        f"====================================================\n"
        f"Overall Accuracy : {overall_acc * 100:.2f}%\n"
        f"Overall ROC-AUC  : {overall_auc:.4f}\n\n"
        f"Classification Report:\n{cls_report}\n"
        f"Per-Method Accuracy Breakdown:\n{method_df.to_string(index=False)}\n"
    )

    print("\n" + report_text)
    (RESULTS_DIR / "test_report.txt").write_text(report_text, encoding="utf-8")

    # Plot and save Confusion Matrix
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Predicted REAL", "Predicted FAKE"],
        yticklabels=["Actual REAL", "Actual FAKE"],
    )
    plt.title(f"Confusion Matrix (Acc: {overall_acc * 100:.2f}%, AUC: {overall_auc:.4f})")
    plt.tight_layout()
    cm_path = RESULTS_DIR / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=200)
    plt.close()
    print(f"Confusion matrix saved to: {cm_path}")
    print(f"Full test report saved to: {RESULTS_DIR / 'test_report.txt'}")


if __name__ == "__main__":
    main()