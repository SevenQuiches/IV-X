# -*- coding: utf-8 -*-
"""Hyper-parameters of IVEx.

A dependency-free stand-in for the benchmark's ``Config`` namespace with
exactly the attributes the network reads, using the defaults of the paper.
"""
from dataclasses import dataclass, field
from typing import Optional, Sequence

import torch.nn as nn


@dataclass
class IVExConfig:
    # ---- task shape -----------------------------------------------------
    seq_len: int = 168            # look-back window length L
    pred_len: int = 24            # forecast horizon H
    series_dim: int = 1           # target channels (single-target MS task)
    input_dim: int = 3            # series_dim + exogenous dimension
    cal_dim: int = 0              # calendar feature width (0 = unused)

    # ---- channel branch -------------------------------------------------
    d_model: int = 128
    d_ff: int = 256
    n_heads: int = 4
    e_layers: int = 1
    dropout: float = 0.2
    patch_len: int = 16
    stride: int = 8
    head_bottleneck: int = 256

    # ---- temporal branch: prior terms -----------------------------------
    base_periods: Sequence[int] = (24, 168)
    base_kernel: int = 25         # moving-average kernel for trend/season
    base_dropout: float = 0.0
    exog_rank: int = 16           # low-rank width of the future-exogenous head

    # ---- temporal branch: patch-MLP residual ----------------------------
    conv_kernel: int = 7          # kept for config compatibility
    conv_dilations: Sequence[int] = (1, 2, 4)
    branch_dropout: float = -1.0
    branch_scale: float = 0.5
    residual_ff: int = 256
    residual_layers: int = 2

    # ---- IV module ------------------------------------------------------
    use_iv: bool = True
    iv_rank: int = 4              # rank r of the pseudo instrument U
    iv_lambda_rel: float = 0.05   # weight of the reconstruction loss
    iv_kernel: int = 7
    gate_hidden: int = 32
    iv_noise: float = 0.05        # std of the Gaussian input noise
    use_iv_fusion: bool = True

    # ---- branch switches (ablation variants) ----------------------------
    use_temporal: bool = True
    use_channel: bool = True

    # ---- misc -----------------------------------------------------------
    infer_use_future: bool = True
    criterion: Optional[nn.Module] = field(default=None, repr=False)

    @property
    def horizon(self) -> int:
        return self.pred_len
