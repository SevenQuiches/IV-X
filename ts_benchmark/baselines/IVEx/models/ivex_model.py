# -*- coding: utf-8 -*-
"""IVEx model.

Single target channel, many exogenous variables, observed future exogenous
window (the w_future / MS setting).  Two base pathways plus one gate:

    temporal branch : the target's own temporal view
    channel branch  : the cross-variable view
    IV module       : builds the pseudo instrument U from the exogenous windows
                      and regresses the instrument-based target fit
    gate            : per-horizon signed blending of the two forecasts

    y_base = temporal + channel
    y      = y_iv + gate * (y_base - y_iv)
"""

import atexit
import os

import torch
from torch import nn

from ts_benchmark.baselines.IVEx.layers.IVEx_Channel import ChannelBranch
from ts_benchmark.baselines.IVEx.layers.IVEx_Temporal import TemporalBranch
from ts_benchmark.baselines.IVEx.layers.IVEx_IV import IVModule

__all__ = ["IVExModel", "MIN_STD"]

# floor of the instance-normalisation standard deviation
MIN_STD = 0.02

# ---- optional gate diagnostics ---------------------------------------------
# When IVEX_GATE_DIR is set, each eval-mode forward accumulates the per-horizon
# gate coefficient and the mean |correction|; the buffers are dumped to CSV at
# process exit.  Unset by default -> zero overhead.
_GATE_DIR = os.environ.get("IVEX_GATE_DIR", "")
_GATE_TAG = os.environ.get("IVEX_GATE_TAG", "run")
_GATE_BUF = {}


def _dump_gate():
    if not _GATE_DIR or not _GATE_BUF:
        return
    os.makedirs(_GATE_DIR, exist_ok=True)
    for key, (coef_sum, corr_sum, count) in _GATE_BUF.items():
        if count <= 0:
            continue
        coef = (coef_sum / count).detach().cpu().numpy()
        corr = (corr_sum / count).detach().cpu().numpy()
        path = os.path.join(_GATE_DIR, f"{key}.csv")
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("step,mean_coef,mean_abs_correction\n")
            for i in range(coef.shape[0]):
                fh.write(f"{i},{coef[i]:.8f},{corr[i]:.8f}\n")
        print(f"[gate] wrote {path}", flush=True)


atexit.register(_dump_gate)


class IVExModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.seq_len = int(config.seq_len)
        self.pred_len = int(config.pred_len)
        self.series_dim = int(config.series_dim)
        self.exog_dim = int(config.input_dim) - self.series_dim
        self.infer_use_future = bool(getattr(config, "infer_use_future", True))
        self.criterion = getattr(config, "criterion", None) or nn.L1Loss()

        d_model = int(config.d_model)
        d_ff = int(config.d_ff)
        n_heads = int(config.n_heads)
        e_layers = int(getattr(config, "e_layers", 1))
        dropout = float(config.dropout)
        cal_dim = int(getattr(config, "cal_dim", 0) or 0)

        branch_dropout = float(getattr(config, "branch_dropout", -1.0))
        self.temporal_branch = TemporalBranch(
            self.seq_len, self.pred_len,
            d_model=d_model,
            periods=tuple(getattr(config, "base_periods", (24,))),
            kernel=int(getattr(config, "base_kernel", 25)),
            exog_dim=self.exog_dim,
            exog_rank=int(getattr(config, "exog_rank", 16)),
            cal_dim=cal_dim,
            conv_kernel=int(getattr(config, "conv_kernel", 7)),
            conv_dilations=tuple(getattr(config, "conv_dilations", (1, 2, 4))),
            scale=float(getattr(config, "branch_scale", 0.5)),
            dropout=float(getattr(config, "base_dropout", 0.0)),
            conv_dropout=dropout if branch_dropout < 0 else branch_dropout,
            residual_patch_len=int(getattr(config, "patch_len", 16)),
            residual_stride=int(getattr(config, "stride", 8)),
            residual_layers=int(getattr(config, "residual_layers", 2)),
            residual_ff=int(getattr(config, "d_ff", 0) or 0),
        )
        self.channel_branch = ChannelBranch(
            self.seq_len, self.pred_len,
            exog_dim=self.exog_dim, d_model=d_model, d_ff=d_ff,
            n_heads=n_heads, e_layers=e_layers, dropout=dropout,
            patch_len=int(getattr(config, "patch_len", 16)),
            stride=int(getattr(config, "stride", 8)),
            cal_dim=cal_dim,
            head_bottleneck=int(getattr(config, "head_bottleneck", 256)),
        )

        # ---- path switches (ablation variants) ------------------------------
        self.use_temporal = bool(getattr(config, "use_temporal", True))
        self.use_channel = bool(getattr(config, "use_channel", True))
        self.use_iv_fusion = bool(getattr(config, "use_iv_fusion", True))

        self.use_iv = bool(getattr(config, "use_iv", True))
        self.iv_rank = int(getattr(config, "iv_rank", 0))
        self.iv_lambda_rel = float(getattr(config, "iv_lambda_rel", 0.05))
        self.iv_noise = float(getattr(config, "iv_noise", 0.0))
        self.iv_enabled = self.use_iv and self.iv_rank > 0 and self.exog_dim > 0
        if self.iv_enabled:
            self.iv_module = IVModule(
                exog_dim=self.exog_dim,
                iv_rank=self.iv_rank,
                d_model=d_model,
                kernel=int(getattr(config, "iv_kernel", 7)),
                e_layers=e_layers,
                dropout=dropout,
            )
            gate_hidden = int(getattr(config, "gate_hidden", 32))
            self.iv_gate = nn.Sequential(
                nn.Linear(5, gate_hidden),
                nn.GELU(),
                nn.Linear(gate_hidden, 1),
            )
            nn.init.zeros_(self.iv_gate[-1].weight)
            nn.init.zeros_(self.iv_gate[-1].bias)
            self.gate_horizon_bias = nn.Parameter(torch.zeros(self.pred_len))
            self.gate_shift = nn.Linear(self.iv_rank, 1)
            nn.init.zeros_(self.gate_shift.weight)
            nn.init.zeros_(self.gate_shift.bias)

    # ------------------------------------------------------------------ utils
    def _norm_stats(self, x):
        means = x.mean(1, keepdim=True).detach()
        stdev = torch.sqrt(
            torch.var(x, dim=1, keepdim=True, unbiased=False) + 1e-5
        ).detach()
        return means, stdev.clamp_min(MIN_STD)

    @staticmethod
    def sample_norm(x, means, stdev):
        return (x - means) / stdev

    @staticmethod
    def sample_denorm(x, means, stdev):
        length = x.shape[1]
        return x * stdev[:, 0, :].unsqueeze(1).repeat(1, length, 1) + means[
            :, 0, :
        ].unsqueeze(1).repeat(1, length, 1)

    def _fuse_gate(self, y_base, y_iv, u_history, u_future):
        """Per-horizon gated blending of the base forecast with the IV fit."""
        diff = y_iv - y_base
        shift = self.gate_shift(
            u_future.mean(1) - u_history.mean(1)
        ).expand(-1, y_iv.shape[-1])
        feats = torch.stack([y_base, y_iv, diff, diff.abs(), shift], dim=-1)
        # y = y_base + coef * (y_iv - y_base); the gate is zero-initialised so
        # y == y_base at step 0, and coef < 0 extrapolates away from the IV fit.
        coef = torch.tanh(self.iv_gate(feats).squeeze(-1) + self.gate_horizon_bias)

        if _GATE_DIR and not self.training:
            key = f"{_GATE_TAG}_h{self.pred_len}_{os.getpid()}"
            prev = _GATE_BUF.get(key)
            c_sum = coef.detach().sum(dim=0)
            r_sum = (coef.detach() * diff.detach()).abs().sum(dim=0)
            if prev is None:
                _GATE_BUF[key] = (c_sum, r_sum, int(coef.shape[0]))
            else:
                _GATE_BUF[key] = (prev[0] + c_sum, prev[1] + r_sum,
                                  prev[2] + int(coef.shape[0]))

        return y_base + coef * diff

    # ---------------------------------------------------------------- forward
    def forward(self, input, exog_true_future=None, input_mark=None,
                target_mark=None):
        exog_history = input[:, :, self.series_dim:]
        x_history = input[:, :, : self.series_dim]

        if self.infer_use_future and self.exog_dim > 0 and exog_true_future is None:
            raise ValueError(
                "IVEx requires the observed future exogenous window."
            )

        x_means, x_stdev = self._norm_stats(x_history)
        x_norm = self.sample_norm(x_history, x_means, x_stdev)

        if self.exog_dim > 0:
            e_means, e_stdev = self._norm_stats(exog_history)
            exog_hist_norm = self.sample_norm(exog_history, e_means, e_stdev)
            exog_fut_norm = self.sample_norm(exog_true_future, e_means, e_stdev)
        else:
            exog_hist_norm = exog_fut_norm = None

        cal_future = None
        if target_mark is not None:
            cal_future = target_mark[:, -self.pred_len :, :]

        aux_losses = []
        u_history = u_future = y_iv = None

        if self.iv_enabled:
            exog_iv_input = exog_hist_norm
            if self.training and self.iv_noise > 0:
                exog_iv_input = exog_hist_norm + self.iv_noise * torch.randn_like(
                    exog_hist_norm
                )
            u_history, x_recon = self.iv_module(exog_iv_input)
            if exog_fut_norm is not None:
                u_future, y_iv = self.iv_module(exog_fut_norm)
            if self.training and self.iv_lambda_rel > 0:
                aux_losses.append(
                    self.iv_lambda_rel * self.criterion(x_recon, x_norm)
                )

        y_base = None
        if self.use_temporal:
            y_base = self.temporal_branch(x_norm, exog_fut_norm, cal_future)
        if self.use_channel:
            y_channel = self.channel_branch(
                x_norm, exog_hist_norm, exog_fut_norm, cal_future
            )
            y_base = y_channel if y_base is None else y_base + y_channel

        # IV-only ablation: both base pathways off, the IV fit is the forecast.
        if y_base is None:
            if y_iv is None:
                raise ValueError(
                    "base pathways are off, so the IV module must be enabled"
                )
            y = y_iv.squeeze(-1)
        elif y_iv is not None and self.use_iv_fusion:
            y = self._fuse_gate(y_base, y_iv.squeeze(-1), u_history, u_future)
        else:
            y = y_base

        output = self.sample_denorm(y.unsqueeze(-1), x_means, x_stdev)
        aux = (
            sum(aux_losses)
            if aux_losses
            else torch.zeros((), device=input.device, dtype=torch.float32)
        )
        return output, aux
