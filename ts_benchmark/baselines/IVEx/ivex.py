# -*- coding: utf-8 -*-
"""IVEx baseline (w_future, MS task).

Framework adapter, structurally identical to ``baselines/dag/dag.py``:
``MODEL_HYPER_PARAMS`` holds the defaults, ``IVEx`` subclasses
``DeepForecastingModelBase`` and delegates the network to
``models/ivex_model.py``.

Architecture (see ``models/ivex_model.py``)::

    y_base = temporal + channel
    y      = y_iv + gate * (y_base - y_iv)

    temporal branch  the target's own temporal view
                     (``layers/IVEx_Temporal.py``): seasonal-naive tiles
                     + trend/season heads + low-rank future-exogenous head
                     + calendar head + patch-MLP residual (zero-init)
    channel branch   the cross-variable view (``layers/IVEx_Channel.py``):
                     target patch tokens + one token per exogenous variable
                     -> transformer -> flatten head (zero-init)
    IV module        pseudo-instrument U from the exogenous windows
                     (``layers/IVEx_IV.py``), supervised on the target history
    gate             per-horizon signed blending of the two forecasts
"""
import numpy as np
import pandas as pd
import torch.nn as nn
from torch import optim

from ts_benchmark.baselines.deep_forecasting_model_base import (
    DeepForecastingModelBase,
)
from ts_benchmark.baselines.IVEx.models.ivex_model import IVExModel
from ts_benchmark.baselines.utils import get_time_mark

__all__ = ["IVEx", "MODEL_HYPER_PARAMS"]

MODEL_HYPER_PARAMS = {
    # --- channel branch ---
    "d_model": 128,
    "d_ff": 256,
    "n_heads": 4,
    "e_layers": 1,
    "dropout": 0.2,
    "patch_len": 16,
    "stride": 8,
    "head_bottleneck": 256,
    # --- seasonal / linear / exogenous / calendar base ---
    "base_periods": "auto",
    "base_kernel": 25,
    "base_dropout": 0.0,
    "exog_rank": 16,
    # --- temporal branch ---
    "conv_kernel": 7,
    "conv_dilations": (1, 2, 4),
    "branch_dropout": -1.0,
    "branch_scale": 0.5,
    "residual_ff": 256,
    "residual_layers": 1,
    # --- instrumental-variable surrogate ---
    "use_iv": True,
    "iv_rank": 4,
    "iv_lambda_rel": 0.05,
    "iv_kernel": 7,
    "gate_hidden": 32,
    "iv_noise": 0.05,
    "use_iv_fusion": True,
    # --- branches on/off (ablation) ---
    "use_temporal": True,
    "use_channel": True,
    # --- optimisation ---
    "loss": "MAE",
    "batch_size": 64,
    "lradj": "type3",
    "lr": 5e-4,
    "weight_decay": 1e-3,
    "num_epochs": 50,
    "num_workers": 0,
    "patience": 5,
    "infer_use_future": True,
}

# seasonal tile periods used by ``base_periods="auto"``, keyed by the frequency
# letter the benchmark derives from the index
_AUTO_PERIODS = {
    "h": (24, 168),
    "t": (60,),
    "s": (96, 672),
    "d": (7,),
    "w": (52,),
    "m": (12,),
    "b": (5,),
}


class IVEx(DeepForecastingModelBase):
    """Pseudo-instrumental-variable forecaster with a gate over two base paths.

    Attributes:
        model_name (str): name used for identification.
        _init_model: builds ``IVExModel``.
        _process: forward pass, returns the prediction and the auxiliary loss.
        _init_criterion: defines the loss (always MAE, a structural prior).
        _init_optimizer: Adam with the configured weight decay.
    """

    def __init__(self, **kwargs):
        super(IVEx, self).__init__(MODEL_HYPER_PARAMS, **kwargs)

    @property
    def model_name(self):
        return "IVEx"

    def _init_criterion(self):
        # the loss is a structural prior of this model: always MAE
        criterion = nn.L1Loss()
        self.config.criterion = criterion
        return criterion

    def _init_optimizer(self, CovariateFusion=None):
        weight_decay = float(getattr(self.config, "weight_decay", 0.0))
        params = list(self.model.parameters())
        if CovariateFusion is not None:
            params += list(CovariateFusion.parameters())
        return optim.Adam(params, lr=self.config.lr, weight_decay=weight_decay)

    def _resolve_periods(self):
        """Turn ``base_periods`` into a concrete tuple of tile periods."""
        raw = getattr(self.config, "base_periods", "auto")
        seq_len = int(self.config.seq_len)
        pred_len = int(self.config.pred_len)
        if isinstance(raw, str):
            if raw != "auto":
                raise ValueError(f"unknown base_periods: {raw}")
            freq = str(getattr(self.config, "freq", "h")).lower()
            raw = _AUTO_PERIODS.get(freq, (24,))
        periods = []
        for p in raw:
            p = int(p)
            # a tile must not be longer than the lookback, and a period longer
            # than the horizon would only contribute its oldest part
            if 0 < p <= seq_len and p <= max(pred_len, 24) and p not in periods:
                periods.append(p)
        return tuple(periods)

    def _calendar_dim(self):
        """Width of the mark vector the benchmark produces for ``config.freq``."""
        freq = str(getattr(self.config, "freq", "h"))
        try:
            stamps = np.array(
                pd.date_range("2020-01-01", periods=4, freq=freq.upper())
            ).reshape(1, -1)
            return int(get_time_mark(stamps, 1, freq).shape[-1])
        except Exception:
            return 4

    def _init_model(self):
        config = self.config
        if int(getattr(config, "series_dim", 1)) != 1:
            raise ValueError(
                "IVEx only supports the MS task (one target channel); "
                f"got series_dim={getattr(config, 'series_dim', None)}."
            )
        if not hasattr(config, "horizon"):
            config.horizon = config.pred_len
        if int(config.pred_len) != int(config.horizon):
            raise ValueError(
                "IVEx requires pred_len == horizon "
                f"(got pred_len={config.pred_len}, horizon={config.horizon})."
            )
        if int(config.d_model) % int(config.n_heads) != 0:
            raise ValueError(
                f"d_model ({config.d_model}) must be divisible by n_heads "
                f"({config.n_heads})."
            )
        config.loss = "MAE"
        config.base_periods = self._resolve_periods()
        config.cal_dim = self._calendar_dim()
        return IVExModel(config)

    def _process(self, input, target, input_mark, target_mark, exog_future=None):
        output, aux_loss = self.model(input, exog_future, input_mark, target_mark)
        out_loss = {"output": output}
        if self.model.training:
            out_loss["additional_loss"] = aux_loss
        return out_loss
