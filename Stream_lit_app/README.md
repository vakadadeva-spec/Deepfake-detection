---
title: Dual-Branch Deepfake Video Detector
emoji: 🛡️
colorFrom: blue
colorTo: red
sdk: streamlit
sdk_version: 1.41.1
python_version: "3.11"
app_file: app.py
pinned: false
---

# Dual-Branch Deepfake Video Detection

A production-ready **Streamlit** web application and **CPU-only PyTorch** inference backend for Final Year Project deepfake video detection.

## Architecture & Evaluation Metrics

- **Spatial Branch:** `EfficientNet-B0` (`1280`-dim per frame)
- **Noise Branch:** Fixed 3-kernel 5×5 SRM high-pass residual layer (`preprocessing/srm_filter.py`) + 4-block CNN (`256`-dim per frame)
- **Feature Fusion:** Concatenation (`1536` → `512` via `Linear` + `LayerNorm` + `GELU` + `Dropout`)
- **Temporal Classifier:** 2-layer Bidirectional LSTM (`hidden=256`) + Temporal Attention Pooling → binary logit (`REAL = 0`, `FAKE = 1`)
- **Test Performance (FaceForensics++ C23, Epoch 14):**
  - **Test Accuracy:** `86.33%`
  - **Test ROC-AUC:** `0.930` (`0.9299`)

## Project Structure

```text
Stream_lit_app/
├── app.py                              # Streamlit UI
├── inference/
│   ├── __init__.py
│   └── predictor.py                    # Decoupled CPU inference backend (DeepfakePredictor)
├── models/
│   ├── __init__.py
│   └── deepfake_model.py               # DualBranchBiLSTMDetector & SRMNoiseBranch
├── preprocessing/
│   ├── __init__.py
│   └── srm_filter.py                   # Fixed 3-kernel 5x5 SRM high-pass filter layer
├── saved_models/
│   └── best_deepfake_model.pth         # Trained checkpoint (tracked via Git LFS)
├── .streamlit/
│   └── config.toml                     # Streamlit server settings (200 MB upload limit)
├── .gitattributes                      # Git LFS rule for *.pth checkpoints
├── requirements.txt                    # CPU-only PyTorch + headless OpenCV pins
└── README.md
```

---

## 1. Run Locally

### Prerequisites
- Python **3.10** or **3.11** (recommended for pinned `torch==2.2.2+cpu` wheels)

### Setup & Launch

```bash
# 1. Navigate to the Streamlit app directory
cd Stream_lit_app

# 2. Create and activate a virtual environment
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
# .\.venv\Scripts\Activate.ps1

# 3. Install CPU-only dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 4. Run the Streamlit app
streamlit run app.py
```

Open the URL printed in your terminal (typically `http://localhost:8501`).

---

## 2. Deploy for Free on Hugging Face Spaces

Hugging Face Spaces provides free CPU containers (`2 vCPU`, `16 GB RAM`) that run Streamlit apps natively.

### Step 1: Create a New Space
1. Sign in to [Hugging Face](https://huggingface.co/) and click **New Space**.
2. Enter a Space name (e.g., `dual-branch-deepfake-detector`).
3. Select **Streamlit** as the Space SDK and **CPU basic (2 vCPU · 16 GB RAM · Free)** as the hardware.
4. Create the Space and copy its Git remote URL (e.g., `https://huggingface.co/spaces/<your-username>/<your-space>`).

### Step 2: Configure Git LFS for `best_deepfake_model.pth`
The model checkpoint (`saved_models/best_deepfake_model.pth`, ~32 MB) is a binary weight file and must be tracked with Git LFS before pushing to Hugging Face.

```bash
# Install Git LFS once on your machine (if not already installed)
git lfs install

# Clone your empty Hugging Face Space repo
git clone https://huggingface.co/spaces/<your-username>/<your-space>
cd <your-space>

# Copy all files from Stream_lit_app/ into the cloned Space directory, then verify LFS tracking
git lfs track "*.pth"
git add .gitattributes
```

### Step 3: Commit & Push to Hugging Face Spaces

```bash
# Stage all application files and the LFS-tracked checkpoint
git add .

# Confirm best_deepfake_model.pth is tracked by LFS
git lfs ls-files

# Commit and push (use your Hugging Face Access Token when prompted for password)
git commit -m "Deploy Dual-Branch Deepfake Video Detector"
git push origin main
```

Hugging Face Spaces will automatically install `requirements.txt` (using CPU-only PyTorch wheels and `opencv-python-headless`) and launch `app.py`.

---

## Preprocessing & Inference Guarantees

- Samples `20` frames at `FRAME_STRIDE = 3`, starting at `START_OFFSET = 0.15` of total video frames.
- Runs `MTCNN(keep_all=True, device="cpu", post_process=False)` on frames downscaled to max side `640px` with confidence threshold `0.90`.
- Crops the largest face bounding box expanded by `20%` margin (`PADDING = 0.20`) from the full-resolution frame and resizes to `224×224` RGB.
- Pads sequences shorter than `20` detected faces by repeating the final valid crop, then normalizes with ImageNet mean/std into shape `(1, 20, 3, 224, 224)`.
- Loads weights with `map_location=torch.device("cpu")` and runs inference inside `torch.inference_mode()`.
- Deletes temporary uploaded video files immediately after inference completes.

