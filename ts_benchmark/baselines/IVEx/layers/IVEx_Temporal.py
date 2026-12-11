# -*- coding: utf-8 -*-
"""Temporal branch: deterministic prior + patch-MLP residual, one horizon vector.

Prior terms (each zero-initialised except the seasonal-naive tile):
    trend / season linear heads   Linear(L, P)
    seasonal-naive tiles          last observed cycle, tiled over the horizon
    low-rank future-exogenous head
    calendar head                 Linear(P * C, P)
Residual:
    patch tokens -> token mixing + per-token MLP -> (last, mean, std) read-out,
    damped by a learnable scalar.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn

from ts_benchmark.baselines.IVEx.layers.IVEx_Channel import n_patches

__all__ = ["moving_avg", "ExogLowRankHead", "TemporalBranch"]


def moving_avg(x, kernel):
    """Replicate-padded moving average over the last dimension."""
    kernel = int(kernel)
    if kernel <= 1:
        return x
    if kernel % 2 == 0:
        kernel += 1
    pad = kernel // 2
    z = F.pad(x, (pad, pad), mode="replicate").unsqueeze(1)
    return F.avg_pool1d(z, kernel, stride=1).squeeze(1)


class ExogLowRankHead(nn.Module):
    """Low-rank map of the observed future exogenous window onto the horizon.

    Parameter count grows as ``rank * P * E`` instead of ``P * P * E``; the
    up-projection is zero-initialised so it contributes nothing at step 0.
    """

    def __init__(self, pred_len, exog_dim, rank=16):
        super().__init__()
        self.pred_len = int(pred_len)
        self.exog_dim = int(exog_dim)
        self.rank = int(rank)
        if self.exog_dim == 0:
            self.down = self.up = None
            return
        self.down = nn.Linear(self.pred_len * self.exog_dim, self.rank,
                              bias=False)
        self.up = nn.Linear(self.rank, self.pred_len)
        nn.init.trunc_normal_(self.down.weight, std=0.02)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, exog_future):
        if self.up is None or exog_future is None or exog_future.shape[-1] == 0:
            return None
        flat = exog_future.reshape(exog_future.shape[0], -1)
        return self.up(self.down(flat))


class TemporalBranch(nn.Module):
    """Temporal branch producing the temporal component of the forecast.

    ``x_hist``      [B, L, 1]  instance-normalised target look-back
    ``exog_future`` [B, P, E]  instance-normalised observed future exogenous
    ``cal_future``  [B, P, C]  future calendar features
    -> ``[B, P]``
    """

    def __init__(self, seq_len, pred_len, d_model=64, periods=(24,),
                 kernel=25, exog_dim=0, exog_rank=16, cal_dim=0,
                 conv_kernel=7, conv_dilations=(1, 2, 4), scale=0.5,
                 dropout=0.0, conv_dropout=0.0,
                 residual_patch_len=16, residual_stride=8,
                 residual_layers=2, residual_ff=0):
        super().__init__()
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.trend_kernel = int(kernel)
        self.periods = tuple(int(p) for p in periods if 0 < int(p) <= self.seq_len)

        # ---- prior heads ----------------------------------------------------
        self.trend_head = nn.Linear(self.seq_len, self.pred_len)
        self.season_head = nn.Linear(self.seq_len, self.pred_len)
        nn.init.zeros_(self.trend_head.weight)
        nn.init.zeros_(self.trend_head.bias)
        nn.init.zeros_(self.season_head.weight)
        nn.init.zeros_(self.season_head.bias)

        if self.periods:
            amp = torch.zeros(len(self.periods), self.pred_len)
            amp[0] = 1.0                       # first period carries amplitude 1
            self.tile_amp = nn.Parameter(amp)
        else:
            self.tile_amp = None

        self.exog_head = ExogLowRankHead(self.pred_len, exog_dim, rank=exog_rank)
        self.cal_head = (
            nn.Linear(self.pred_len * int(cal_dim), self.pred_len)
            if cal_dim
            else None
        )
        if self.cal_head is not None:
            nn.init.zeros_(self.cal_head.weight)
            nn.init.zeros_(self.cal_head.bias)
        self.dropout = nn.Dropout(dropout)

        # ---- residual: patch-MLP --------------------------------------------
        self.patch_len = max(1, int(residual_patch_len))
        self.patch_stride = max(1, int(residual_stride))
        self.n_tokens = n_patches(self.seq_len, self.patch_len,
                                  self.patch_stride)
        self.patch_proj = nn.Linear(self.patch_len, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(self.n_tokens, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.n_layers = max(1, int(residual_layers))
        ff = int(residual_ff) or 2 * int(d_model)
        self.token_mix = nn.ModuleList(
            nn.Linear(self.n_tokens, self.n_tokens) for _ in range(self.n_layers)
        )
        self.feat_mix = nn.ModuleList(
            nn.Sequential(nn.Linear(d_model, ff), nn.GELU(),
                          nn.Linear(ff, d_model))
            for _ in range(self.n_layers)
        )
        self.norm_token = nn.ModuleList(
            nn.LayerNorm(d_model) for _ in range(self.n_layers)
        )
        self.norm_feat = nn.ModuleList(
            nn.LayerNorm(d_model) for _ in range(self.n_layers)
        )
        self.dropout_res = nn.Dropout(conv_dropout)
        self.out_norm = nn.LayerNorm(d_model)
        self.residual_head = nn.Linear(3 * d_model, self.pred_len)
        nn.init.zeros_(self.residual_head.weight)
        nn.init.zeros_(self.residual_head.bias)
        self.residual_scale = nn.Parameter(torch.tensor(float(scale)))

    def _prior(self, x_hist_norm, exog_future, cal_future):
        z = x_hist_norm.squeeze(-1)                              # [B, L]
        trend = moving_avg(z, self.trend_kernel)
        season = z - trend

        y = self.trend_head(self.dropout(trend)) + self.season_head(
            self.dropout(season)
        )

        if self.tile_amp is not None:
            tiles = []
            for period in self.periods:
                repeats = int(math.ceil(self.pred_len / period))
                # phase-aligned repeat of the last observed cycle
                tiles.append(z[:, -period:].repeat(1, repeats)[:, : self.pred_len])
            y = y + (self.tile_amp.unsqueeze(0)
                     * torch.stack(tiles, dim=1)).sum(1)

        exog_term = self.exog_head(exog_future)
        if exog_term is not None:
            y = y + exog_term
        if self.cal_head is not None and cal_future is not None:
            y = y + self.cal_head(cal_future.reshape(cal_future.shape[0], -1))
        return y

    def _residual(self, x_hist_norm):
        """Patch-MLP residual over the whole normalised history."""
        z = x_hist_norm.squeeze(-1)                                 # [B, L]
        needed = (self.n_tokens - 1) * self.patch_stride + self.patch_len
        if needed > z.shape[1]:
            z = F.pad(z, (0, needed - z.shape[1]), mode="replicate")
        patches = z.unfold(-1, self.patch_len, self.patch_stride)   # [B, n, pl]
        h = self.patch_proj(patches) + self.pos_embed.unsqueeze(0)  # [B, n, d]
        h = self.dropout_res(h)
        for mix_tok, mix_feat, norm_tok, norm_feat in zip(
                self.token_mix, self.feat_mix, self.norm_token, self.norm_feat):
            t = norm_tok(h)
            t = mix_tok(t.transpose(1, 2)).transpose(1, 2)
            h = h + self.dropout_res(t)
            f = mix_feat(norm_feat(h))
            h = h + self.dropout_res(f)
        h = self.out_norm(h)
        summary = torch.cat([h[:, -1], h.mean(dim=1), h.std(dim=1)], dim=-1)
        return self.residual_scale * self.residual_head(summary)

    def forward(self, x_hist_norm, exog_future=None, cal_future=None):
        return (self._prior(x_hist_norm, exog_future, cal_future)
                + self._residual(x_hist_norm))
