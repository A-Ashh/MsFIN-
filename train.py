"""
MsFIN Training Script
---------------------
Run this after extracting features from your videos.

Usage:
  python train.py --data_dir ./data/features --epochs 60
"""

import os
import argparse
import torch
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from sklearn.metrics import average_precision_score
import numpy as np

from model.msfin import MsFIN
from model.loss  import MsFINLoss
from data.dataset import get_dataloaders


# ─────────────────────────────────────────────
# Training loop for one epoch
# ─────────────────────────────────────────────
def train_one_epoch(model, loader, optimizer, loss_fn, scaler, device):
    model.train()
    total_loss = 0.0

    for batch in loader:
        frame_feats = batch["frame_feats"].to(device)        # (B, T, d)
        obj_feats   = batch["obj_feats"].to(device)          # (B, T, N, d)
        labels      = batch["label"].to(device)              # (B,)
        t_ao        = batch["t_ao"].to(device)               # (B,)

        optimizer.zero_grad()

        with autocast(enabled=(device.type == "cuda")):
            probs = model(frame_feats, obj_feats)            # (B, T)
            loss  = loss_fn(probs, labels, t_ao)

        scaler.scale(loss).backward()
        # Gradient clipping for stability
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()

    return total_loss / len(loader)


# ─────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────
@torch.no_grad()
def evaluate(model, loader, device, threshold=0.5):
    model.eval()
    all_probs  = []
    all_labels = []
    all_ttas   = []

    for batch in loader:
        frame_feats = batch["frame_feats"].to(device)
        obj_feats   = batch["obj_feats"].to(device)
        labels      = batch["label"]
        t_ao        = batch["t_ao"]

        probs = model(frame_feats, obj_feats).cpu()          # (B, T)

        for b in range(probs.shape[0]):
            # Max probability across the sequence = video-level score
            max_prob  = probs[b].max().item()
            all_probs.append(max_prob)
            all_labels.append(labels[b].item())

            # Compute TTA for positive samples
            if labels[b].item() == 1:
                tao    = t_ao[b].item()
                p_seq  = probs[b]                            # (T,)
                # Find earliest frame where prob > threshold, before accident
                for t in range(min(tao, p_seq.shape[0])):
                    if p_seq[t].item() >= threshold:
                        tta = (tao - t) / 20.0              # assuming 20fps
                        all_ttas.append(tta)
                        break

    # Compute AP
    ap = average_precision_score(all_labels, all_probs) if len(set(all_labels)) > 1 else 0.0
    mtta = np.mean(all_ttas) if all_ttas else 0.0

    return {"AP": ap * 100, "mTTA": mtta}


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────
def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ── Data ──────────────────────────────────────────────────────
    train_loader, test_loader = get_dataloaders(
        data_dir    = args.data_dir,
        batch_size  = args.batch_size,
        max_frames  = args.max_frames,
        n_objects   = args.n_objects,
    )

    # ── Model ─────────────────────────────────────────────────────
    model = MsFIN(
        d_in      = args.d_in,
        d_model   = args.d_model,
        n_heads   = args.n_heads,
        n_layers  = args.n_layers,
        n_objects = args.n_objects,
        ws        = args.ws,
        wm        = args.wm,
        dropout   = args.dropout,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {n_params:,}")

    # ── Loss, Optimizer, Scheduler ────────────────────────────────
    loss_fn   = MsFINLoss(alpha=args.alpha, gamma=args.gamma, fps=args.fps)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler    = GradScaler(enabled=(device.type == "cuda"))

    # ── Training loop ─────────────────────────────────────────────
    best_ap = 0.0
    os.makedirs(args.save_dir, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model, train_loader, optimizer, loss_fn, scaler, device
        )
        scheduler.step()

        if epoch % args.eval_every == 0:
            metrics = evaluate(model, test_loader, device)
            ap, mtta = metrics["AP"], metrics["mTTA"]
            print(
                f"Epoch {epoch:3d}/{args.epochs} | "
                f"Loss: {train_loss:.4f} | "
                f"AP: {ap:.2f}% | "
                f"mTTA: {mtta:.2f}s"
            )

            # Save best model
            if ap > best_ap:
                best_ap = ap
                ckpt_path = os.path.join(args.save_dir, "best_model.pth")
                torch.save({
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "ap": ap,
                    "mtta": mtta,
                }, ckpt_path)
                print(f"  ✓ Saved best model (AP={ap:.2f}%)")
        else:
            print(f"Epoch {epoch:3d}/{args.epochs} | Loss: {train_loss:.4f}")

    print(f"\nTraining complete. Best AP: {best_ap:.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # Paths
    parser.add_argument("--data_dir",  type=str, default="./data/features")
    parser.add_argument("--save_dir",  type=str, default="./checkpoints")
    # Data
    parser.add_argument("--max_frames",type=int, default=100)
    parser.add_argument("--n_objects", type=int, default=19)
    parser.add_argument("--fps",       type=int, default=20)
    # Model
    parser.add_argument("--d_in",      type=int, default=4096)
    parser.add_argument("--d_model",   type=int, default=512)
    parser.add_argument("--n_heads",   type=int, default=8)
    parser.add_argument("--n_layers",  type=int, default=2)
    parser.add_argument("--ws",        type=int, default=5)
    parser.add_argument("--wm",        type=int, default=15)
    parser.add_argument("--dropout",   type=float, default=0.1)
    # Loss
    parser.add_argument("--alpha",     type=float, default=0.25)
    parser.add_argument("--gamma",     type=float, default=2.0)
    # Training
    parser.add_argument("--epochs",    type=int, default=60)
    parser.add_argument("--batch_size",type=int, default=8)
    parser.add_argument("--lr",        type=float, default=1e-4)
    parser.add_argument("--eval_every",type=int, default=5)

    args = parser.parse_args()
    main(args)
