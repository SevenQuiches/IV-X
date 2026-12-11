# -*- coding: utf-8 -*-
"""Channel branch: target patch tokens + exogenous variable tokens -> horizon."""

import math

import torch
import torch.nn.functional as F
from torch import nn

__all__ = [
    "n_patches",
    "make_encoder",
    "TargetPatchEmbedding",
    "ExogTokenEmbedding",
    "ChannelBranch",
]


def n_patches(length, patch_len, stride):
    """Number of (possibly overlapping) patches covering ``length`` steps."""
    length, patch_len, stride = int(length), int(patch_len), int(stride)
    if length <= patch_len:
        return 1
    return int(math.ceil((length - patch_len) / stride)) + 1


def make_encoder(d_model, n_heads, d_ff, e_layers, dropout):
    """Pre-norm Transformer encoder."""
    layer = nn.TransformerEncoderLayer(
        d_model=d_model,
        nhead=n_heads,
        dim_feedforward=d_ff,
        dropout=dropout,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )
    return nn.TransformerEncoder(layer, num_layers=int(e_layers))


class TargetPatchEmbedding(nn.Module):
    """Target history -> patch tokens plus one learnable global token."""

    def __init__(self, seq_len, patch_len, stride, d_model, dropout=0.0):
        super().__init__()
        self.seq_len = int(seq_len)
        self.patch_len = max(1, int(patch_len))
        self.stride = max(1, int(stride))
        self.n_tokens = n_patches(self.seq_len, self.patch_len, self.stride)
        self.patch_proj = nn.Linear(self.patch_len, d_model, bias=False)
        self.pos_embed = nn.Parameter(torch.zeros(self.n_tokens, d_model))
        self.global_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.global_token, std=0.02)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x_hist_norm):
        z = x_hist_norm.squeeze(-1)                              # [B, L]
        needed = (self.n_tokens - 1) * self.stride + self.patch_len
        if needed > z.shape[1]:
            z = F.pad(z, (0, needed - z.shape[1]), mode="replicate")
        patches = z.unfold(-1, self.patch_len, self.stride)      # [B, n, pl]
        tokens = self.patch_proj(patches) + self.pos_embed.unsqueeze(0)
        glb = self.global_token.expand(z.shape[0], -1, -1)
        return self.dropout(torch.cat([tokens, glb], dim=1))     # [B, n+1, d]


class ExogTokenEmbedding(nn.Module):
    """One inverted token per exogenous variable over [history; future]."""

    def __init__(self, seq_len, pred_len, exog_dim, d_model, dropout=0.0):
        super().__init__()
        self.exog_dim = int(exog_dim)
        self.window = int(seq_len) + int(pred_len)
        self.window_proj = nn.Linear(self.window, d_model)
        self.var_id_embed = nn.Parameter(torch.zeros(self.exog_dim, d_model))
        nn.init.trunc_normal_(self.var_id_embed, std=0.02)
        self.dropout = nn.Dropout(dropout)

    def forward(self, exog_hist_norm, exog_fut_norm):
        x = torch.cat([exog_hist_norm, exog_fut_norm], dim=1)    # [B, L+P, E]
        tokens = self.window_proj(x.transpose(1, 2))             # [B, E, d]
        return self.dropout(tokens + self.var_id_embed.unsqueeze(0))


class ChannelBranch(nn.Module):
    """Cross-variable branch: tokens -> transformer -> horizon read-out."""

    def __init__(self, seq_len, pred_len, exog_dim, d_model, d_ff, n_heads,
                 e_layers, dropout, patch_len=16, stride=8, cal_dim=0,
                 head_bottleneck=0):
        super().__init__()
        self.pred_len = int(pred_len)
        self.target_embed = TargetPatchEmbedding(seq_len, patch_len, stride,
                                                 d_model, dropout)
        self.use_exog = int(exog_dim) > 0
        if self.use_exog:
            self.exog_embed = ExogTokenEmbedding(seq_len, pred_len, exog_dim,
                                                 d_model, dropout)
        self.cal_proj = nn.Linear(int(cal_dim), d_model) if cal_dim else None
        self.encoder = make_encoder(d_model, n_heads, d_ff, e_layers, dropout)
        self.norm = nn.LayerNorm(d_model)

        feat_dim = d_model * (self.target_embed.n_tokens + 1)
        if head_bottleneck:
            self.head = nn.Sequential(
                nn.Linear(feat_dim, int(head_bottleneck)), nn.GELU(),
                nn.Linear(int(head_bottleneck), self.pred_len),
            )
            last = self.head[-1]
        else:
            self.head = nn.Linear(feat_dim, self.pred_len)
            last = self.head
        # zero-init: the branch contributes nothing at step 0
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def forward(self, x_hist_norm, exog_hist_norm, exog_fut_norm,
                cal_future=None):
        target_tokens = self.target_embed(x_hist_norm)           # [B, n+1, d]
        tokens = [target_tokens]
        if self.use_exog and exog_fut_norm is not None:
            tokens.append(self.exog_embed(exog_hist_norm, exog_fut_norm))
        tokens = torch.cat(tokens, dim=1)
        if self.cal_proj is not None and cal_future is not None:
            cal_token = self.cal_proj(cal_future.mean(dim=1))    # [B, d]
            tokens = torch.cat([tokens, cal_token.unsqueeze(1)], dim=1)
        h = self.encoder(tokens)
        target_out = h[:, : target_tokens.shape[1]]
        return self.head(self.norm(target_out).flatten(1))       # [B, P]
