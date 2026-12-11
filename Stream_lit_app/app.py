from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from inference.predictor import (
    DEFAULT_MODEL_PATH,
    DEFAULT_THRESHOLD,
    SEQ_LENGTH,
    DeepfakePredictor,
    load_detector_model,
    load_face_detector,
)

# ==================== PAGE CONFIGURATION ====================
st.set_page_config(
    page_title="Dual-Branch Deepfake Video Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .verdict-banner {
        padding: 1.25rem 1.5rem;
        border-radius: 0.75rem;
        margin: 0.75rem 0 1.25rem 0;
        border: 1.5px solid;
    }
    .verdict-real {
        background-color: rgba(22, 163, 74, 0.12);
        border-color: #16a34a;
    }
    .verdict-fake {
        background-color: rgba(220, 38, 38, 0.12);
        border-color: #dc2626;
    }
    .verdict-title {
        font-size: 1.65rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: 0.01em;
    }
    .verdict-real .verdict-title {
        color: #16a34a;
    }
    .verdict-fake .verdict-title {
        color: #dc2626;
    }
    .verdict-subtitle {
        font-size: 0.98rem;
        margin-top: 0.35rem;
        opacity: 0.9;
    }
    .prob-bar-container {
        width: 100%;
        height: 14px;
        background-color: rgba(148, 163, 184, 0.25);
        border-radius: 999px;
        overflow: hidden;
        position: relative;
        margin: 0.35rem 0 0.75rem 0;
    }
    .prob-bar-fill-real {
        height: 100%;
        background: linear-gradient(90deg, #22c55e, #16a34a);
        border-radius: 999px;
    }
    .prob-bar-fill-fake {
        height: 100%;
        background: linear-gradient(90deg, #f97316, #dc2626);
        border-radius: 999px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==================== CACHED MODEL LOADING ====================
@st.cache_resource(show_spinner="Loading Dual-Branch Bi-LSTM model on CPU...")
def get_cached_detector():
    return load_detector_model(DEFAULT_MODEL_PATH)


@st.cache_resource(show_spinner="Initializing MTCNN face detector on CPU...")
def get_cached_mtcnn():
    return load_face_detector()


@st.cache_resource(show_spinner=False)
def get_predictor() -> DeepfakePredictor:
    model, meta = get_cached_detector()
    mtcnn = get_cached_mtcnn()
    return DeepfakePredictor(model=model, mtcnn=mtcnn, checkpoint_meta=meta)


# ==================== SIDEBAR ====================
def render_sidebar() -> float:
    with st.sidebar:
        st.header("🛡️ Model Information")
        st.markdown(
            """
            **Architecture:** `EfficientNet-B0 + SRM + Bi-LSTM`
            - **Spatial Branch:** EfficientNet-B0 (`1280-d`)
            - **Noise Branch:** 3-Kernel 5×5 SRM + 4-Block CNN (`256-d`)
            - **Fusion:** Linear + LayerNorm + GELU (`512-d`)
            - **Temporal Head:** 2-Layer Bi-LSTM + Attention Pooling
            """
        )

        col_acc, col_auc = st.columns(2)
        col_acc.metric("Test Accuracy", "86.33%")
        col_auc.metric("ROC-AUC", "0.930")

        st.divider()
        st.header("⚙️ Inference Settings")
        threshold = st.slider(
            "Decision Threshold (Fake Probability)",
            min_value=0.10,
            max_value=0.90,
            value=DEFAULT_THRESHOLD,
            step=0.01,
            help=(
                "Videos with Fake Probability ≥ threshold are classified as FAKE. "
                "Lower to ~0.42 for higher sensitivity to subtle manipulations."
            ),
        )
        st.caption(f"Current rule: `P(FAKE) ≥ {threshold:.2f}` → **FAKE**")

        st.divider()
        st.header("📋 Sample Test Instructions")
        st.markdown(
            """
            1. **Upload a video** (`.mp4`, `.avi`, `.mov`, or `.mkv`) containing a clearly visible human face.
            2. **Preview** the uploaded clip in the video player.
            3. Click **Run Deepfake Analysis** to extract 20 strided face crops (`15%` start offset, stride `3`) and run CPU inference.
            4. Inspect the **Verdict Banner**, **Fake Probability Gauge**, **224×224 Face Crops**, and **Temporal Attention Chart** to see which frames contributed most.
            """
        )

        st.caption("Running on CPU (`torch.inference_mode`) • FaceForensics++ C23 checkpoint (Epoch 14)")

    return threshold


# ==================== VISUALIZATION HELPERS ====================
def render_verdict_banner(label: str, confidence: float, fake_prob: float, threshold: float) -> None:
    is_fake = label == "FAKE"
    banner_cls = "verdict-fake" if is_fake else "verdict-real"
    icon = "🚨" if is_fake else "✅"
    fill_cls = "prob-bar-fill-fake" if is_fake else "prob-bar-fill-real"
    bar_pct = max(2.0, min(100.0, fake_prob * 100.0))

    st.markdown(
        f"""
        <div class="verdict-banner {banner_cls}">
            <div class="verdict-title">{icon} VERDICT: {label} &nbsp;|&nbsp; Confidence: {confidence:.2f}%</div>
            <div class="verdict-subtitle">
                Fake Probability: <strong>{fake_prob:.4f}</strong> ({fake_prob * 100:.2f}%)
                &nbsp;•&nbsp; Decision Threshold: <strong>{threshold:.2f}</strong>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.caption(f"Fake Probability Gauge ({fake_prob * 100:.2f}% FAKE / {(1.0 - fake_prob) * 100:.2f}% REAL)")
    st.markdown(
        f"""
        <div class="prob-bar-container">
            <div class="{fill_cls}" style="width: {bar_pct:.2f}%;"></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_attention_chart(attention_weights: list[float], frames_extracted: int) -> None:
    peak_idx = max(range(len(attention_weights)), key=lambda i: attention_weights[i])
    df = pd.DataFrame(
        {
            "Frame": [f"F{i + 1:02d}" for i in range(len(attention_weights))],
            "FrameIndex": list(range(1, len(attention_weights) + 1)),
            "AttentionWeight": attention_weights,
            "Source": [
                "Peak Attention"
                if i == peak_idx
                else ("Padded (Repeated)" if i >= frames_extracted else "Extracted Face")
                for i in range(len(attention_weights))
            ],
        }
    )

    color_scale = alt.Scale(
        domain=["Extracted Face", "Peak Attention", "Padded (Repeated)"],
        range=["#3b82f6", "#ef4444", "#94a3b8"],
    )

    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("Frame:N", sort=None, title="Sampled Sequence Frame (20 Frames)"),
            y=alt.Y("AttentionWeight:Q", title="Temporal Attention Weight"),
            color=alt.Color("Source:N", scale=color_scale, legend=alt.Legend(orient="top")),
            tooltip=[
                alt.Tooltip("Frame:N", title="Frame"),
                alt.Tooltip("AttentionWeight:Q", title="Attention Weight", format=".4f"),
                alt.Tooltip("Source:N", title="Frame Type"),
            ],
        )
    )

    line = (
        alt.Chart(df)
        .mark_line(color="#f59e0b", strokeWidth=2, point=True)
        .encode(
            x=alt.X("Frame:N", sort=None),
            y=alt.Y("AttentionWeight:Q"),
        )
    )

    chart = (bars + line).properties(height=300).interactive(bind_y=False)
    st.altair_chart(chart, use_container_width=True)


def render_face_gallery(
    face_crops_rgb: list[Any],
    attention_weights: list[float],
    frames_extracted: int,
) -> None:
    peak_idx = max(range(len(attention_weights)), key=lambda i: attention_weights[i])
    cols_per_row = 5

    for row_start in range(0, len(face_crops_rgb), cols_per_row):
        cols = st.columns(cols_per_row)
        for offset, col in enumerate(cols):
            idx = row_start + offset
            if idx >= len(face_crops_rgb):
                break
            weight = attention_weights[idx]
            tag = " ★ Peak" if idx == peak_idx else (" (Pad)" if idx >= frames_extracted else "")
            caption = f"F{idx + 1:02d} • Attn: {weight:.3f}{tag}"
            col.image(face_crops_rgb[idx], caption=caption, use_container_width=True)


# ==================== MAIN APPLICATION ====================
def main() -> None:
    threshold = render_sidebar()

    st.title("Dual-Branch Deepfake Video Detection")
    st.markdown(
        "Upload a video clip to analyze spatial facial artifacts (**EfficientNet-B0**) and "
        "high-frequency noise residuals (**SRM Filter + CNN**) across time using a **Bidirectional LSTM**."
    )

    try:
        predictor = get_predictor()
    except FileNotFoundError as exc:
        st.error(f"Model checkpoint missing: {exc}")
        st.stop()
    except Exception as exc:
        st.error(f"Failed to initialize inference models: {exc}")
        st.stop()

    uploaded_file = st.file_uploader(
        "Upload a video file for deepfake analysis",
        type=["mp4", "avi", "mov", "mkv"],
        help="Supported formats: MP4, AVI, MOV, MKV",
    )

    if uploaded_file is None:
        st.info("Upload a video above to preview it and run deepfake detection.")
        return

    file_sig = f"{uploaded_file.name}:{uploaded_file.size}"
    if st.session_state.get("last_file_sig") != file_sig:
        st.session_state["last_file_sig"] = file_sig
        st.session_state.pop("last_result", None)

    preview_col, action_col = st.columns([2, 1], gap="large")
    with preview_col:
        st.subheader("Uploaded Video Preview")
        st.video(uploaded_file)

    with action_col:
        st.subheader("Video Details & Controls")
        file_mb = uploaded_file.size / (1024 * 1024)
        st.write(f"**Filename:** `{uploaded_file.name}`")
        st.write(f"**File Size:** `{file_mb:.2f} MB`")
        st.write(f"**Sequence Target:** `{SEQ_LENGTH}` strided face frames")
        st.write(f"**Active Threshold:** `{threshold:.2f}`")
        analyze_clicked = st.button("🔍 Run Deepfake Analysis", type="primary", use_container_width=True)

    if analyze_clicked:
        suffix = Path(uploaded_file.name).suffix or ".mp4"
        tmp_path: Path | None = None
        try:
            with st.spinner("Extracting face sequence with MTCNN and running Dual-Branch Bi-LSTM inference on CPU..."):
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
                    tmp_file.write(uploaded_file.getbuffer())
                    tmp_path = Path(tmp_file.name)

                result = predictor.predict(tmp_path, threshold=threshold)
                st.session_state["last_result"] = result
        except ValueError as exc:
            st.warning(str(exc))
            return
        except Exception as exc:
            st.error(f"Analysis failed: {exc}")
            return
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    result = st.session_state.get("last_result")
    if result is None:
        return

    # Recompute verdict & confidence dynamically if the user adjusts the threshold slider
    fake_prob = float(result["fake_probability"])
    label = "FAKE" if fake_prob >= threshold else "REAL"
    confidence = (fake_prob * 100.0) if label == "FAKE" else ((1.0 - fake_prob) * 100.0)

    st.divider()
    st.subheader("Analysis Results")
    render_verdict_banner(label, confidence, fake_prob, threshold)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Prediction", label)
    m2.metric("Confidence", f"{confidence:.2f}%")
    m3.metric(
        "Faces Extracted",
        f"{result['frames_extracted']} / {SEQ_LENGTH}",
        help="Unique confident faces detected before sequence padding.",
    )
    m4.metric("CPU Inference Time", f"{result['inference_time_sec']:.2f} s")

    st.subheader("Temporal Attention Weights Across 20 Frames")
    st.caption(
        "Higher attention weights indicate which sampled frames contributed most strongly to the Bi-LSTM video representation."
    )
    render_attention_chart(result["frame_attention_weights"], result["frames_extracted"])

    st.subheader("Extracted Face Crops (224×224 RGB)")
    st.caption("Largest detected face per sampled frame with 20% margin padding. Peak-attended frame is marked with ★.")
    render_face_gallery(
        result["face_crops_rgb"],
        result["frame_attention_weights"],
        result["frames_extracted"],
    )


if __name__ == "__main__":
    main()

