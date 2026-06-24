"""
MsFIN Inference
---------------
Run the trained model on a single dashcam video.
Returns per-frame accident probabilities and optionally
overlays them on the video.
"""

import os
import torch
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from model.msfin import MsFIN
from data.extractor import FeatureExtractor


# ─────────────────────────────────────────────
# Load model from checkpoint
# ─────────────────────────────────────────────
def load_model(ckpt_path: str, device: str = "cpu", **model_kwargs) -> MsFIN:
    model = MsFIN(**model_kwargs)
    ckpt  = torch.load(ckpt_path, map_location=device)
    state = ckpt.get("model_state", ckpt)
    model.load_state_dict(state)
    model.to(device).eval()
    print(f"Loaded model from {ckpt_path}")
    return model


# ─────────────────────────────────────────────
# Run inference on a video
# ─────────────────────────────────────────────
@torch.no_grad()
def predict_video(
    video_path:  str,
    model:       MsFIN,
    extractor:   FeatureExtractor,
    device:      str   = "cpu",
    max_frames:  int   = 150,
    threshold:   float = 0.5,
):
    """
    Returns:
      probs      : np.ndarray (T,)  — accident probability per frame
      timestamps : np.ndarray (T,)  — time in seconds per frame
      fps        : float
      warning_t  : float or None    — time of first warning (seconds)
    """
    print(f"Extracting features from: {video_path}")
    frame_feats, obj_feats = extractor.extract_video(video_path, max_frames=max_frames)

    T = frame_feats.shape[0]

    # Get FPS from video
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    cap.release()

    # Add batch dimension
    frame_feats = frame_feats.unsqueeze(0).to(device)        # (1, T, d)
    obj_feats   = obj_feats.unsqueeze(0).to(device)          # (1, T, N, d)

    print("Running model inference...")
    probs = model(frame_feats, obj_feats)                    # (1, T)
    probs = probs.squeeze(0).cpu().numpy()                   # (T,)

    timestamps = np.arange(T) / fps

    # Find first warning frame
    warning_t = None
    for t_idx, p in enumerate(probs):
        if p >= threshold:
            warning_t = timestamps[t_idx]
            break

    return probs, timestamps, fps, warning_t


# ─────────────────────────────────────────────
# Generate annotated output video
# ─────────────────────────────────────────────
def create_output_video(
    input_path:  str,
    output_path: str,
    probs:       np.ndarray,
    fps:         float,
    threshold:   float = 0.5,
):
    cap  = cv2.VideoCapture(input_path)
    W    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_H = H + 120                                          # extra space for prob bar

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (W, out_H))

    frame_idx = 0
    while cap.isOpened() and frame_idx < len(probs):
        ret, frame = cap.read()
        if not ret:
            break

        prob  = probs[frame_idx]
        color = (0, 0, 255) if prob >= threshold else (0, 200, 0)  # red/green

        # ── Probability bar ───────────────────────────────────────
        bar_frame = np.zeros((120, W, 3), dtype=np.uint8)
        bar_frame[:] = (30, 30, 30)

        bar_w = int(prob * (W - 40))
        cv2.rectangle(bar_frame, (20, 20), (20 + bar_w, 70), color, -1)
        cv2.rectangle(bar_frame, (20, 20), (W - 20, 70), (200, 200, 200), 2)

        label = f"Accident Probability: {prob:.2%}"
        if prob >= threshold:
            label += "  ⚠ WARNING"
        cv2.putText(bar_frame, label, (20, 105),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        # Stack frame + bar
        combined = np.vstack([frame, bar_frame])
        writer.write(combined)
        frame_idx += 1

    cap.release()
    writer.release()
    print(f"Output video saved: {output_path}")


# ─────────────────────────────────────────────
# Save probability timeline plot
# ─────────────────────────────────────────────
def save_prob_plot(
    probs:      np.ndarray,
    timestamps: np.ndarray,
    save_path:  str,
    threshold:  float = 0.5,
    warning_t:  float = None,
):
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(timestamps, probs, color="#E63946", linewidth=2, label="Accident Probability")
    ax.axhline(threshold, color="#457B9D", linestyle="--", linewidth=1.5,
               label=f"Threshold ({threshold})")

    if warning_t is not None:
        ax.axvline(warning_t, color="#F4A261", linestyle="--", linewidth=1.5,
                   label=f"⚠ Warning at {warning_t:.2f}s")

    ax.fill_between(timestamps, probs, alpha=0.15, color="#E63946")
    ax.set_xlabel("Time (seconds)", fontsize=12)
    ax.set_ylabel("Probability", fontsize=12)
    ax.set_ylim(0, 1.05)
    ax.set_title("MsFIN — Accident Risk Over Time", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Plot saved: {save_path}")


# ─────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--video",      type=str, required=True)
    parser.add_argument("--ckpt",       type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./outputs")
    parser.add_argument("--threshold",  type=float, default=0.5)
    parser.add_argument("--max_frames", type=int, default=150)
    parser.add_argument("--d_in",       type=int, default=4096)
    parser.add_argument("--d_model",    type=int, default=512)
    parser.add_argument("--n_objects",  type=int, default=19)
    args = parser.parse_args()

    device    = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.output_dir, exist_ok=True)

    extractor = FeatureExtractor(n_objects=args.n_objects, device=device)
    model     = load_model(args.ckpt, device=device,
                           d_in=args.d_in, d_model=args.d_model,
                           n_objects=args.n_objects)

    probs, timestamps, fps, warning_t = predict_video(
        args.video, model, extractor,
        device=device, max_frames=args.max_frames, threshold=args.threshold
    )

    if warning_t:
        print(f"\n⚠  Warning triggered at t = {warning_t:.2f}s")
    else:
        print("\n✓  No accident predicted above threshold")

    # Save outputs
    base = os.path.splitext(os.path.basename(args.video))[0]
    save_prob_plot(probs, timestamps, f"{args.output_dir}/{base}_plot.png",
                   args.threshold, warning_t)
    create_output_video(args.video, f"{args.output_dir}/{base}_out.mp4",
                        probs, fps, args.threshold)
