"""
MsFIN — Multi-scale Feature Interaction Network
------------------------------------------------
Full model: takes pre-extracted frame & object features,
outputs per-frame accident probability.

Input shapes (per forward call):
  frame_feats  : (B, T, d_in)   — VGG16 frame features
  obj_feats    : (B, T, N, d_in)— VGG16 object features

Output:
  probs        : (B, T)         — accident probability per frame
"""

import torch
import torch.nn as nn
from model.modules import (
    SelfAttentionModule,
    CrossAttentionModule,
    MultiScaleModule,
    CausalTemporalModule,
)


class MsFIN(nn.Module):
    def __init__(
        self,
        d_in:      int = 4096,   # raw VGG16 feature dim
        d_model:   int = 512,    # internal model dim
        n_heads:   int = 8,
        n_layers:  int = 2,
        n_objects: int = 19,     # max detected objects per frame
        ws:        int = 5,      # short-term window
        wm:        int = 15,     # mid-term window
        dropout:   float = 0.1,
    ):
        super().__init__()
        self.d_model   = d_model
        self.n_objects = n_objects

        # ── Input projections ─────────────────────────────────────
        self.frame_proj = nn.Linear(d_in, d_model)
        self.obj_proj   = nn.Linear(d_in, d_model)

        # ── Positional encodings (learnable) ──────────────────────
        # Will be resized dynamically if T changes
        self.frame_pos = nn.Parameter(torch.randn(1, 500, d_model) * 0.02)
        self.obj_pos   = nn.Parameter(torch.randn(1, n_objects, d_model) * 0.02)

        # ── Stage 1: Multi-scale Feature Aggregation ──────────────
        # Object-level: self-attention among objects
        self.sam = SelfAttentionModule(d_model, n_heads, dropout)
        # Object-level: cross-attention from scene to each object
        self.cam_pre = CrossAttentionModule(d_model, n_heads, dropout)
        # Object feature fusion projection
        self.obj_fuse = nn.Linear(d_model * 2, d_model)

        # Scene-level: multi-scale temporal pooling
        self.msm = MultiScaleModule(d_model, ws=ws, wm=wm)

        # ── Stage 2: Temporal Feature Processing ──────────────────
        # One CTM for object temporal evolution (per-object)
        self.ctm_obj = CausalTemporalModule(d_model, n_heads, n_layers, dropout)
        # Three CTMs for each temporal scale of scene features
        self.ctm_s   = CausalTemporalModule(d_model, n_heads, n_layers, dropout)
        self.ctm_m   = CausalTemporalModule(d_model, n_heads, n_layers, dropout)
        self.ctm_l   = CausalTemporalModule(d_model, n_heads, n_layers, dropout)

        # ── Stage 3: Multi-scale Feature Post-Fusion ──────────────
        # Three CaMs: scene_scale queries, objects as key/value
        self.cam_s = CrossAttentionModule(d_model, n_heads, dropout)
        self.cam_m = CrossAttentionModule(d_model, n_heads, dropout)
        self.cam_l = CrossAttentionModule(d_model, n_heads, dropout)

        # ── MLP Head ──────────────────────────────────────────────
        # Input = concat of 3 scale outputs → predict probability
        self.mlp = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    # ─────────────────────────────────────────────────────────────
    def forward(self, frame_feats, obj_feats):
        """
        frame_feats : (B, T, d_in)
        obj_feats   : (B, T, N, d_in)
        returns probs (B, T)
        """
        B, T, N, _ = obj_feats.shape

        # ── Project to d_model ────────────────────────────────────
        F = self.frame_proj(frame_feats)                     # (B, T, d)
        O = self.obj_proj(obj_feats)                         # (B, T, N, d)

        # Add positional encodings
        F = F + self.frame_pos[:, :T, :]
        O = O + self.obj_pos[:, :N, :].unsqueeze(0)         # broadcast over B,T

        # ── Stage 1a: Object-level feature aggregation ────────────
        # Flatten time into batch for per-frame attention
        O_flat = O.reshape(B * T, N, self.d_model)          # (B*T, N, d)
        F_flat = F.reshape(B * T, self.d_model)              # (B*T, d)

        O_s = self.sam(O_flat)                               # (B*T, N, d) — self-attn
        O_c = self.cam_pre(O_flat, F_flat)                   # (B*T, N, d) — cross-attn

        # Fuse self + cross attended features
        O_hat = self.obj_fuse(
            torch.cat([O_s, O_c], dim=-1)
        )                                                    # (B*T, N, d)
        O_hat = O_hat.reshape(B, T, N, self.d_model)        # (B, T, N, d)

        # ── Stage 1b: Scene-level multi-scale aggregation ─────────
        Fs, Fm, Fl = self.msm(F)                             # each (B, T, d)

        # ── Stage 2: Temporal feature processing ─────────────────
        # Object: reshape to (B*N, T, d) → CTM → back
        O_temp = O_hat.permute(0, 2, 1, 3).reshape(
            B * N, T, self.d_model
        )                                                    # (B*N, T, d)
        O_temp = self.ctm_obj(O_temp)                        # (B*N, T, d)
        O_tilde = O_temp.reshape(
            B, N, T, self.d_model
        ).permute(0, 2, 1, 3)                                # (B, T, N, d)

        # Scene scales through CTM
        Fs_tilde = self.ctm_s(Fs)                            # (B, T, d)
        Fm_tilde = self.ctm_m(Fm)                            # (B, T, d)
        Fl_tilde = self.ctm_l(Fl)                            # (B, T, d)

        # ── Stage 3: Multi-scale post-fusion ─────────────────────
        # For each time step: scale feature queries, obj key/value
        Hs = torch.zeros(B, T, self.d_model, device=F.device)
        Hm = torch.zeros(B, T, self.d_model, device=F.device)
        Hl = torch.zeros(B, T, self.d_model, device=F.device)

        for t in range(T):
            o_t  = O_tilde[:, t, :, :]                      # (B, N, d)
            fs_t = Fs_tilde[:, t, :].unsqueeze(1)           # (B, 1, d)
            fm_t = Fm_tilde[:, t, :].unsqueeze(1)           # (B, 1, d)
            fl_t = Fl_tilde[:, t, :].unsqueeze(1)           # (B, 1, d)

            # Cross-attention: scale queries object kv → (B, 1, d)
            Hs[:, t, :] = self.cam_s(fs_t, o_t).squeeze(1)
            Hm[:, t, :] = self.cam_m(fm_t, o_t).squeeze(1)
            Hl[:, t, :] = self.cam_l(fl_t, o_t).squeeze(1)

        # Concat all three scale representations
        H = torch.cat([Hs, Hm, Hl], dim=-1)                 # (B, T, 3d)

        # ── MLP head → accident probability ──────────────────────
        logits = self.mlp(H).squeeze(-1)                     # (B, T)
        probs  = torch.sigmoid(logits)                       # (B, T)

        return probs
