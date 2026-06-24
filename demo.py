"""
MsFIN Gradio Demo App
---------------------
Upload a dashcam video → get accident risk prediction with visualization.
Run: python demo.py
"""

import os
import torch
import numpy as np
import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tempfile
import cv2
from PIL import Image

from model.msfin import MsFIN
from data.extractor import FeatureExtractor
from inference import predict_video, create_output_video, save_prob_plot


# ─────────────────────────────────────────────
# Global model + extractor (loaded once)
# ─────────────────────────────────────────────
DEVICE    = "cuda" if torch.cuda.is_available() else "cpu"
N_OBJECTS = 19
D_IN      = 4096
D_MODEL   = 512
THRESHOLD = 0.5

print(f"Loading model on {DEVICE}...")
extractor = FeatureExtractor(n_objects=N_OBJECTS, device=DEVICE)

model = MsFIN(
    d_in      = D_IN,
    d_model   = D_MODEL,
    n_heads   = 8,
    n_layers  = 2,
    n_objects = N_OBJECTS,
).to(DEVICE).eval()

# Load checkpoint if exists, else use random weights (for demo structure)
CKPT_PATH = "./checkpoints/best_model.pth"
if os.path.exists(CKPT_PATH):
    ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
    model.load_state_dict(ckpt.get("model_state", ckpt))
    print("✓ Loaded trained weights")
else:
    print("⚠ No checkpoint found — using random weights (demo mode)")


# ─────────────────────────────────────────────
# Core prediction function called by Gradio
# ─────────────────────────────────────────────
def analyze_video(video_path: str, threshold: float = 0.5, max_frames: int = 100):
    """
    Called by Gradio when user uploads a video.
    Returns: annotated_video_path, plot_image, summary_text
    """
    if video_path is None:
        return None, None, "Please upload a video first."

    try:
        # ── Run inference ─────────────────────────────────────────
        probs, timestamps, fps, warning_t = predict_video(
            video_path, model, extractor,
            device    = DEVICE,
            max_frames= max_frames,
            threshold = threshold,
        )

        # ── Generate probability plot ─────────────────────────────
        fig, ax = plt.subplots(figsize=(10, 3.5))
        ax.plot(timestamps, probs, color="#E63946", linewidth=2.5,
                label="Accident Risk")
        ax.axhline(threshold, color="#1D3557", linestyle="--", linewidth=1.5,
                   label=f"Threshold ({threshold:.2f})")

        if warning_t is not None:
            ax.axvline(warning_t, color="#F4A261", linestyle="--", linewidth=2,
                       label=f"⚠ Warning at {warning_t:.2f}s")
            ax.fill_between(timestamps, probs,
                            where=(probs >= threshold),
                            alpha=0.3, color="#E63946", label="High Risk Zone")

        ax.fill_between(timestamps, probs, alpha=0.1, color="#E63946")
        ax.set_xlabel("Time (seconds)", fontsize=11)
        ax.set_ylabel("Accident Probability", fontsize=11)
        ax.set_ylim(0, 1.05)
        ax.set_title("MsFIN — Accident Risk Timeline", fontsize=13, fontweight="bold")
        ax.legend(fontsize=9, loc="upper left")
        ax.grid(alpha=0.25)
        plt.tight_layout()

        # Save plot to temp file
        plot_path = tempfile.mktemp(suffix=".png")
        plt.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close()

        # ── Generate annotated video ──────────────────────────────
        out_video_path = tempfile.mktemp(suffix=".mp4")
        create_output_video(video_path, out_video_path, probs, fps, threshold)

        # ── Summary text ──────────────────────────────────────────
        max_risk   = float(probs.max())
        mean_risk  = float(probs.mean())
        n_warning  = int((probs >= threshold).sum())
        duration   = float(timestamps[-1])

        if warning_t is not None:
            verdict = f"⚠️  ACCIDENT RISK DETECTED at {warning_t:.2f}s"
        else:
            verdict = "✅  No accident risk detected above threshold"

        summary = f"""
## Analysis Results

**{verdict}**

| Metric | Value |
|--------|-------|
| Video Duration | {duration:.2f}s |
| Frames Analyzed | {len(probs)} |
| Peak Risk Score | {max_risk:.2%} |
| Mean Risk Score | {mean_risk:.2%} |
| High-Risk Frames | {n_warning} / {len(probs)} |
| Warning Time | {f"{warning_t:.2f}s" if warning_t else "None"} |

*Higher = more dangerous. Threshold = {threshold:.2f}*
        """

        return out_video_path, plot_path, summary

    except Exception as e:
        import traceback
        err = traceback.format_exc()
        return None, None, f"❌ Error during analysis:\n```\n{err}\n```"


# ─────────────────────────────────────────────
# Gradio Interface
# ─────────────────────────────────────────────
with gr.Blocks(
    title="MsFIN — Traffic Accident Anticipation",
    theme=gr.themes.Base(
        primary_hue="red",
        neutral_hue="slate",
    ),
    css="""
    .gradio-container { max-width: 1000px; margin: auto; }
    h1 { text-align: center; color: #E63946; }
    .warning { background: #fff3cd; padding: 10px; border-radius: 6px; }
    """
) as demo:

    gr.Markdown("""
    # 🚗 MsFIN — Traffic Accident Anticipation
    **Multi-scale Feature Interaction Network** — Upload a dashcam video to predict accident risk.

    > ⚠️ If no trained checkpoint is found, the model runs with random weights (for architecture demo only).
    """)

    with gr.Row():
        with gr.Column(scale=1):
            video_input = gr.Video(
                label="Upload Dashcam Video",
                sources=["upload"],
            )
            with gr.Accordion("⚙️ Settings", open=False):
                threshold_slider = gr.Slider(
                    minimum=0.1, maximum=0.9, value=0.5, step=0.05,
                    label="Detection Threshold",
                    info="Lower = more sensitive (more warnings)"
                )
                max_frames_slider = gr.Slider(
                    minimum=50, maximum=300, value=100, step=10,
                    label="Max Frames to Analyze",
                    info="More frames = slower but more complete"
                )
            analyze_btn = gr.Button("🔍 Analyze Video", variant="primary", size="lg")

        with gr.Column(scale=1):
            summary_output = gr.Markdown(label="Results")

    with gr.Row():
        plot_output = gr.Image(label="Risk Timeline", type="filepath")
        video_output = gr.Video(label="Annotated Video")

    analyze_btn.click(
        fn       = analyze_video,
        inputs   = [video_input, threshold_slider, max_frames_slider],
        outputs  = [video_output, plot_output, summary_output],
        show_progress="full",
    )

    gr.Markdown("""
    ---
    ### How it works
    1. **Feature Extraction** — VGG16 extracts per-frame and per-object visual features
    2. **Multi-scale Pooling** — Short/mid/long term temporal windows capture different accident dynamics
    3. **Attention Fusion** — Transformers model interactions between traffic participants
    4. **Risk Score** — MLP outputs probability of accident for each frame
    """)


if __name__ == "__main__":
    demo.launch(
        server_name = "0.0.0.0",
        server_port = 7860,
        share       = True,       # Creates a public URL (useful for Colab)
        debug       = True,
    )
