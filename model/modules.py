"""
MsFIN Core Modules
------------------
SaM  : Self-attention Module       → object-to-object interaction
CaM  : Cross-attention Module      → scene-to-object interaction
MsM  : Multi-scale Module          → short / mid / long term pooling
CTM  : Causal Temporal Module      → time-aware transformer (no future leakage)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# ─────────────────────────────────────────────
# Shared MLP block used inside attention modules
# ─────────────────────────────────────────────
class FeedForward(nn.Module):
    def __init__(self, d_model: int, expansion: int = 4, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model * expansion),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * expansion, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


# ─────────────────────────────────────────────
# Multi-Head Self-Attention Module (SaM)
# Models interactions AMONG traffic participants
# Input : (B, N, d)  — B=batch, N=num objects, d=feature dim
# Output: (B, N, d)
# ─────────────────────────────────────────────
class SelfAttentionModule(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.n_heads = n_heads
        self.d_head  = d_model // n_heads
        self.scale   = math.sqrt(self.d_head)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.qkv  = nn.Linear(d_model, d_model * 3, bias=False)
        self.proj = nn.Linear(d_model, d_model)
        self.ff   = FeedForward(d_model, dropout=dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, N, d)
        B, N, d = x.shape
        residual = x
        x = self.norm1(x)

        # Compute Q, K, V in one shot
        qkv = self.qkv(x).reshape(B, N, 3, self.n_heads, self.d_head)
        qkv = qkv.permute(2, 0, 3, 1, 4)   # (3, B, heads, N, d_head)
        Q, K, V = qkv.unbind(0)

        attn = (Q @ K.transpose(-2, -1)) / self.scale          # (B, heads, N, N)
        attn = F.softmax(attn, dim=-1)
        attn = self.drop(attn)

        out = (attn @ V).transpose(1, 2).reshape(B, N, d)      # (B, N, d)
        out = self.proj(out)
        out = residual + self.drop(out)

        # Feed-forward with residual
        out = out + self.ff(self.norm2(out))
        return out


# ─────────────────────────────────────────────
# Multi-Head Cross-Attention Module (CaM)
# Query = objects, Key/Value = scene (frame features)
# Input : q (B, N, d),  kv (B, d)  or  (B, T, d)
# Output: (B, N, d)
# ─────────────────────────────────────────────
class CrossAttentionModule(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head  = d_model // n_heads
        self.scale   = math.sqrt(self.d_head)

        self.norm_q  = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.norm2   = nn.LayerNorm(d_model)

        self.Wq   = nn.Linear(d_model, d_model, bias=False)
        self.Wk   = nn.Linear(d_model, d_model, bias=False)
        self.Wv   = nn.Linear(d_model, d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model)
        self.ff   = FeedForward(d_model, dropout=dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, q, kv):
        """
        q  : (B, Nq, d)  — object features as queries
        kv : (B, Nk, d)  — frame/scene features as keys & values
                           if kv is (B, d), unsqueeze to (B, 1, d)
        """
        if kv.dim() == 2:
            kv = kv.unsqueeze(1)                   # (B, 1, d)

        B, Nq, d = q.shape
        Nk = kv.shape[1]
        residual = q

        q_  = self.norm_q(q)
        kv_ = self.norm_kv(kv)

        Q = self.Wq(q_).reshape(B, Nq, self.n_heads, self.d_head).transpose(1, 2)
        K = self.Wk(kv_).reshape(B, Nk, self.n_heads, self.d_head).transpose(1, 2)
        V = self.Wv(kv_).reshape(B, Nk, self.n_heads, self.d_head).transpose(1, 2)

        attn = (Q @ K.transpose(-2, -1)) / self.scale          # (B, heads, Nq, Nk)
        attn = F.softmax(attn, dim=-1)
        attn = self.drop(attn)

        out = (attn @ V).transpose(1, 2).reshape(B, Nq, d)
        out = self.proj(out)
        out = residual + self.drop(out)
        out = out + self.ff(self.norm2(out))
        return out


# ─────────────────────────────────────────────
# Multi-scale Module (MsM)
# Extracts short / mid / long term scene features
# via parallel pooling strategies
# Input : F (B, T, d)  — frame feature sequence
# Output: dict with keys 's', 'm', 'l'  each (B, T, d)
# ─────────────────────────────────────────────
class MultiScaleModule(nn.Module):
    def __init__(self, d_model: int, ws: int = 5, wm: int = 15):
        """
        ws : short-term window size  (frames)
        wm : mid-term  window size   (frames)
        long-term uses the entire past sequence
        """
        super().__init__()
        self.ws = ws
        self.wm = wm
        self.d  = d_model

        # Projection before pooling
        self.proj = nn.Linear(d_model, d_model)

        # Per-scale linear layers
        self.lin_s = nn.Linear(d_model * 2, d_model)
        self.lin_m = nn.Linear(d_model * 2, d_model)
        self.lin_l = nn.Linear(d_model * 2, d_model)

    def _short_max(self, f_proj, t):
        """Max pool over (t-ws, t]"""
        start = max(0, t - self.ws)
        return f_proj[:, start:t+1, :].max(dim=1).values   # (B, d)

    def _mid_avg(self, f_proj, t):
        """Average pool over (t-wm, t]"""
        start = max(0, t - self.wm)
        return f_proj[:, start:t+1, :].mean(dim=1)          # (B, d)

    def _long_max(self, f_proj, t):
        """Max pool over [0, t]"""
        return f_proj[:, :t+1, :].max(dim=1).values         # (B, d)

    def forward(self, F):
        """
        F : (B, T, d)
        returns Fs, Fm, Fl each (B, T, d)
        """
        B, T, d = F.shape
        f_proj = self.proj(F)                                # (B, T, d)

        Fs = torch.zeros_like(F)
        Fm = torch.zeros_like(F)
        Fl = torch.zeros_like(F)

        for t in range(T):
            ft    = f_proj[:, t, :]                          # (B, d)
            fs_t  = self._short_max(f_proj, t)
            fm_t  = self._mid_avg(f_proj, t)
            fl_t  = self._long_max(f_proj, t)

            # Residual concat-project
            Fs[:, t, :] = self.lin_s(torch.cat([fs_t, ft], dim=-1)) + F[:, t, :]
            Fm[:, t, :] = self.lin_m(torch.cat([fm_t, ft], dim=-1)) + F[:, t, :]
            Fl[:, t, :] = self.lin_l(torch.cat([fl_t, ft], dim=-1)) + F[:, t, :]

        return Fs, Fm, Fl


# ─────────────────────────────────────────────
# Causal Temporal Module (CTM)
# Transformer with causal mask — no future leakage
# Input : (B, T, d)
# Output: (B, T, d)
# ─────────────────────────────────────────────
class CausalTemporalModule(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 8,
                 n_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,          # Pre-LN for stability
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

    @staticmethod
    def _causal_mask(T: int, device) -> torch.Tensor:
        """Upper-triangular mask: position i cannot attend to j > i"""
        mask = torch.triu(torch.ones(T, T, device=device), diagonal=1).bool()
        return mask                                          # True = ignore

    def forward(self, x):
        # x: (B, T, d)
        T = x.shape[1]
        mask = self._causal_mask(T, x.device)
        return self.transformer(x, mask=mask)
