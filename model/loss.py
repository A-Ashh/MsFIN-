"""
MsFIN Loss Function
-------------------
Combines:
  1. Exponential decay loss  — penalizes missing predictions close to accident
  2. Focal loss              — focuses training on hard examples
"""

import torch
import torch.nn as nn


class MsFINLoss(nn.Module):
    def __init__(
        self,
        alpha: float = 0.25,   # class weight (pos vs neg balance)
        gamma: float = 2.0,    # focal loss modulation factor
        fps:   int   = 20,     # frames per second of video
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.fps   = fps

    def forward(self, probs, labels, t_ao=None):
        """
        probs  : (B, T)     — predicted accident probability per frame
        labels : (B,)       — 1 for accident sequence, 0 for normal
        t_ao   : (B,)       — accident occurrence frame index (only for positive)
                              None means no accident info → treat as negative
        """
        B, T = probs.shape
        device = probs.device

        eps = 1e-7
        p  = probs.clamp(eps, 1 - eps)                       # (B, T)

        total_loss = torch.tensor(0.0, device=device)

        for b in range(B):
            y  = labels[b].item()
            pb = p[b]                                         # (T,)

            if y == 0:
                # ── Negative sample: standard focal cross-entropy ─
                # focal weight
                focal_w = self.alpha * pb ** self.gamma      # (T,)
                neg_loss = focal_w * torch.log(1 - pb)
                total_loss -= neg_loss.mean()

            else:
                # ── Positive sample ───────────────────────────────
                tao = int(t_ao[b].item()) if t_ao is not None else T - 1

                # Exponential decay weights per frame
                t_idx = torch.arange(T, device=device, dtype=torch.float32)
                decay = torch.exp(
                    -torch.clamp((tao - t_idx) / self.fps, min=0)
                )                                            # (T,)

                # Focal weight for positive class
                focal_w = (1 - self.alpha) * (1 - pb) ** self.gamma  # (T,)

                pos_loss = focal_w * decay * torch.log(pb)
                total_loss -= pos_loss.mean()

        return total_loss / B


# ─────────────────────────────────────────────
# Quick sanity check
# ─────────────────────────────────────────────
if __name__ == "__main__":
    loss_fn = MsFINLoss()
    probs   = torch.rand(4, 100)                             # batch=4, T=100
    labels  = torch.tensor([1, 0, 1, 0])
    t_ao    = torch.tensor([90, 0, 85, 0])
    loss    = loss_fn(probs, labels, t_ao)
    print(f"Loss: {loss.item():.4f}")                        # Should be a valid float
