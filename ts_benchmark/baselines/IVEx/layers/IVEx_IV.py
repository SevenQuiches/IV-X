# -*- coding: utf-8 -*-
"""IV module: exogenous window -> pseudo instrument U -> fitted target.

The same module is applied to the historical and to the future exogenous
window, so ``f_phi`` is a single shared function and the historical fit
(supervised by target reconstruction) transfers to the future fit used by the
gate.  The read-out ``to_target`` is zero-initialised.
"""

import torch
from torch import nn

__all__ = ["IVModule"]


class _TimeConv(nn.Module):
    """1D convolution over time, implemented as unfold + Linear.

    Equivalent to ``nn.Conv1d`` but its backward pass is a matmul, which is
    bit-reproducible on CUDA (unlike cuDNN convolution gradients).
    """

    def __init__(self, in_ch, out_ch, kernel):
        super().__init__()
        self.kernel = int(kernel)
        self.pad = self.kernel // 2
        self.proj = nn.Linear(int(in_ch) * self.kernel, int(out_ch))

    def forward(self, x):
        batch, length, _ = x.shape                             # [B, L, C]
        if self.pad:
            x = nn.functional.pad(
                x.transpose(1, 2), (self.pad, self.pad), mode="replicate"
            ).transpose(1, 2)
        win = x.unfold(1, self.kernel, 1)                      # [B, L, C, k]
        win = win.reshape(batch, length, -1)
        return self.proj(win)


class IVModule(nn.Module):
    """``exog window [B, L, E] -> U [B, L, r], target fit [B, L, 1]``."""

    def __init__(self, exog_dim, iv_rank, d_model=64, kernel=7, e_layers=2,
                 dropout=0.1):
        super().__init__()
        self.exog_dim = int(exog_dim)
        self.iv_rank = int(iv_rank)
        self.d_model = int(d_model)
        self.kernel = max(1, int(kernel))
        self.pad = self.kernel // 2
        self.conv1 = _TimeConv(self.exog_dim, self.d_model, self.kernel)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    _TimeConv(self.d_model, self.d_model, self.kernel),
                    nn.GELU(),
                    nn.Linear(self.d_model, self.d_model),
                )
                for _ in range(int(e_layers))
            ]
        )
        self.norm = nn.LayerNorm(self.d_model)
        self.dropout = nn.Dropout(dropout)
        self.to_iv = nn.Linear(self.d_model, self.iv_rank)
        self.to_target = nn.Linear(self.iv_rank, 1)
        nn.init.zeros_(self.to_target.weight)
        nn.init.zeros_(self.to_target.bias)

    def forward(self, exog_norm):
        """Return the pseudo instrument U and the instrument-based target fit."""
        if self.exog_dim == 0:
            batch, length = exog_norm.shape[0], exog_norm.shape[1]
            zeros = exog_norm.new_zeros(batch, length, self.iv_rank)
            return zeros, exog_norm.new_zeros(batch, length, 1)

        h = self.conv1(exog_norm)                                # [B, L, d]
        h = nn.functional.gelu(h)
        for block in self.blocks:
            h = h + block(h)
        h = self.norm(h)
        h = self.dropout(h)                                      # [B, L, d]

        u_iv = self.to_iv(h)                                     # [B, L, r]
        y_fit = self.to_target(u_iv)                             # [B, L, 1]
        return u_iv, y_fit
