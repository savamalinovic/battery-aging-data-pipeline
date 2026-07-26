"""Structured discrete-time survival network with a shared scalar risk.

The interval intercepts deliberately live in the baseline logits, leaving the
encoder to learn only a common, proportional change in risk.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn

from pipeline.ml.discrete_time_survival import (
    DEFAULT_DROPOUT,
    DEFAULT_HIDDEN_LAYERS,
    DEFAULT_NUMBER_OF_FEATURES,
    NUMBER_OF_INTERVALS,
    _validate_finite,
)


class SharedRiskNeuralSurvivalMLP(nn.Module):
    """MLP encoder followed by a bias-free scalar risk and 20 intercepts."""

    def __init__(
        self,
        number_of_features: int = DEFAULT_NUMBER_OF_FEATURES,
        number_of_intervals: int = NUMBER_OF_INTERVALS,
        hidden_layers: Sequence[int] = DEFAULT_HIDDEN_LAYERS,
        dropout: float = DEFAULT_DROPOUT,
        initial_baseline_logits: Tensor | object | None = None,
    ) -> None:
        super().__init__()
        if number_of_features <= 0 or number_of_intervals <= 0:
            raise ValueError("feature and interval counts must be positive")
        sizes = tuple(hidden_layers)
        if any(not isinstance(size, int) or size <= 0 for size in sizes):
            raise ValueError("hidden_layers must contain positive integers")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be between zero and one")
        self.number_of_features = number_of_features
        self.number_of_intervals = number_of_intervals
        self.hidden_layers = sizes
        self.dropout = float(dropout)
        layers: list[nn.Module] = []
        previous = number_of_features
        for index, size in enumerate(sizes):
            layers.extend((nn.Linear(previous, size), nn.ReLU()))
            if dropout and (len(sizes) == 1 or index < len(sizes) - 1):
                layers.append(nn.Dropout(dropout))
            previous = size
        self.encoder = nn.Sequential(*layers) if layers else nn.Identity()
        # No bias: interval-specific intercepts are exclusively baseline_logits.
        self.risk_head = nn.Linear(previous, 1, bias=False)
        self.baseline_hazard_logits = nn.Parameter(torch.zeros(number_of_intervals))
        self.apply(self._initialize_linear)
        if initial_baseline_logits is None:
            initial = torch.zeros(number_of_intervals, dtype=torch.float32)
        else:
            initial = torch.as_tensor(initial_baseline_logits, dtype=torch.float32)
            if initial.shape != (number_of_intervals,) or not torch.isfinite(initial).all():
                raise ValueError("initial_baseline_logits has wrong shape or nonfinite values")
            with torch.no_grad():
                self.baseline_hazard_logits.copy_(initial)
        self.register_buffer("initial_baseline_hazard_logits", initial.clone())

    @staticmethod
    def _initialize_linear(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(module.weight, mode="fan_in", nonlinearity="relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def scalar_risk_score(self, features: Tensor) -> Tensor:
        if features.ndim != 2 or features.shape[1] != self.number_of_features:
            raise ValueError(f"features must have shape (batch_size, {self.number_of_features})")
        if not features.is_floating_point():
            raise ValueError("features must be a floating-point tensor")
        _validate_finite(features, "features")
        return self.risk_head(self.encoder(features)).squeeze(1)

    def forward(self, features: Tensor) -> Tensor:
        return self.scalar_risk_score(features).unsqueeze(1) + self.baseline_hazard_logits.unsqueeze(0)


# Explicit alias for callers that prefer the architecture-oriented name.
SharedRiskNeuralSurvivalModel = SharedRiskNeuralSurvivalMLP
