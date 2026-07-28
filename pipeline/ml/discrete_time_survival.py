"""PyTorch foundations for discrete-time neural survival modeling."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import torch
from torch import Tensor, nn
import torch.nn.functional as F


INTERVAL_WIDTH = 10
MAXIMUM_HORIZON = 200
NUMBER_OF_INTERVALS = 20
DEFAULT_NUMBER_OF_FEATURES = 11
DEFAULT_HIDDEN_LAYERS = (16, 8)
DEFAULT_DROPOUT = 0.20

Reduction = Literal["none", "mean", "sum"]


def _validate_configuration(
    interval_width: int,
    maximum_horizon: int,
    number_of_intervals: int,
) -> None:
    if interval_width <= 0:
        raise ValueError("interval_width must be positive")
    if maximum_horizon <= 0:
        raise ValueError("maximum_horizon must be positive")
    if number_of_intervals <= 0:
        raise ValueError("number_of_intervals must be positive")
    if interval_width * number_of_intervals != maximum_horizon:
        raise ValueError(
            "interval_width * number_of_intervals must equal "
            "maximum_horizon"
        )


def _as_tensor(values: Tensor | object, name: str) -> Tensor:
    try:
        tensor = (
            values
            if isinstance(values, Tensor)
            else torch.as_tensor(values)
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if tensor.is_complex():
        raise ValueError(f"{name} must contain real values")
    return tensor


def _validate_finite(tensor: Tensor, name: str) -> None:
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} contains NaN or infinite values")


def _validate_logits(
    logits: Tensor | object,
    number_of_intervals: int = NUMBER_OF_INTERVALS,
) -> Tensor:
    tensor = _as_tensor(logits, "logits")
    if tensor.ndim != 2 or tensor.shape[1] != number_of_intervals:
        raise ValueError(
            "logits must have shape "
            f"(batch_size, {number_of_intervals})"
        )
    if not tensor.is_floating_point():
        tensor = tensor.to(dtype=torch.get_default_dtype())
    _validate_finite(tensor, "logits")
    return tensor


def _validate_survival(
    survival: Tensor | object,
    number_of_intervals: int = NUMBER_OF_INTERVALS,
) -> Tensor:
    tensor = _as_tensor(survival, "survival")
    if tensor.ndim != 2 or tensor.shape[1] != number_of_intervals:
        raise ValueError(
            "survival must have shape "
            f"(batch_size, {number_of_intervals})"
        )
    if not tensor.is_floating_point():
        tensor = tensor.to(dtype=torch.get_default_dtype())
    _validate_finite(tensor, "survival")
    if ((tensor < 0) | (tensor > 1)).any():
        raise ValueError("survival probabilities must be between 0 and 1")
    if tensor.shape[1] > 1 and (
        tensor[:, 1:] > tensor[:, :-1] + 1e-7
    ).any():
        raise ValueError("survival probabilities must not increase over time")
    return tensor


def duration_to_interval_index(
    durations: Tensor | object,
    interval_width: int = INTERVAL_WIDTH,
    maximum_horizon: int = MAXIMUM_HORIZON,
    number_of_intervals: int = NUMBER_OF_INTERVALS,
) -> Tensor:
    """Map positive integer cycle durations to zero-based interval indices."""
    _validate_configuration(
        interval_width, maximum_horizon, number_of_intervals
    )
    values = _as_tensor(durations, "durations")
    if values.ndim == 0:
        values = values.reshape(1)
    if values.ndim != 1:
        raise ValueError("durations must be a one-dimensional batch")
    _validate_finite(values, "durations")
    numeric = values.to(dtype=torch.float64)
    if not torch.equal(numeric, torch.floor(numeric)):
        raise ValueError("durations must contain whole cycle counts")
    if ((numeric <= 0) | (numeric > maximum_horizon)).any():
        raise ValueError(
            f"durations must be between 1 and {maximum_horizon} cycles"
        )
    indices = torch.div(
        numeric.to(dtype=torch.long) - 1,
        interval_width,
        rounding_mode="floor",
    )
    if (indices >= number_of_intervals).any():
        raise ValueError("duration maps outside the configured intervals")
    return indices


class DiscreteTimeSurvivalMLP(nn.Module):
    """Small MLP returning one raw conditional-hazard logit per interval."""

    def __init__(
        self,
        number_of_features: int = DEFAULT_NUMBER_OF_FEATURES,
        number_of_intervals: int = NUMBER_OF_INTERVALS,
        hidden_layers: Sequence[int] = DEFAULT_HIDDEN_LAYERS,
        dropout: float = DEFAULT_DROPOUT,
    ) -> None:
        super().__init__()
        if number_of_features <= 0:
            raise ValueError("number_of_features must be positive")
        if number_of_intervals <= 0:
            raise ValueError("number_of_intervals must be positive")
        if isinstance(hidden_layers, (str, bytes)):
            raise ValueError("hidden_layers must be a sequence of integers")
        hidden_layer_sizes = tuple(hidden_layers)
        if any(
            not isinstance(size, int)
            or isinstance(size, bool)
            or size <= 0
            for size in hidden_layer_sizes
        ):
            raise ValueError(
                "hidden_layers must contain only positive integers"
            )
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be between zero and one")
        self.number_of_features = number_of_features
        self.number_of_intervals = number_of_intervals
        self.hidden_layers = hidden_layer_sizes
        self.dropout = float(dropout)

        layers: list[nn.Module] = []
        previous_size = number_of_features
        for index, hidden_size in enumerate(hidden_layer_sizes):
            layers.extend(
                [
                    nn.Linear(previous_size, hidden_size),
                    nn.ReLU(),
                ]
            )
            # Preserve the original 16 -> 8 layout (dropout between its two
            # hidden layers), while ensuring a one-hidden-layer candidate can
            # still use dropout before its output layer.
            if dropout > 0.0 and (
                len(hidden_layer_sizes) == 1
                or index < len(hidden_layer_sizes) - 1
            ):
                layers.append(nn.Dropout(p=dropout))
            previous_size = hidden_size
        layers.append(nn.Linear(previous_size, number_of_intervals))
        self.network = nn.Sequential(*layers)
        self.apply(self._initialize_linear)

    @staticmethod
    def _initialize_linear(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(
                module.weight,
                mode="fan_in",
                nonlinearity="relu",
            )
            nn.init.zeros_(module.bias)

    def forward(self, features: Tensor) -> Tensor:
        if features.ndim != 2 or features.shape[1] != self.number_of_features:
            raise ValueError(
                "features must have shape "
                f"(batch_size, {self.number_of_features})"
            )
        if not features.is_floating_point():
            raise ValueError("features must be a floating-point tensor")
        _validate_finite(features, "features")
        return self.network(features)


def logits_to_hazards(logits: Tensor | object) -> Tensor:
    """Convert raw logits to conditional event probabilities."""
    values = _validate_logits(logits)
    return torch.sigmoid(values)


def hazards_to_survival(hazards: Tensor | object) -> Tensor:
    """Convert conditional hazards to survival through each interval."""
    values = _as_tensor(hazards, "hazards")
    if values.ndim != 2 or values.shape[1] != NUMBER_OF_INTERVALS:
        raise ValueError(
            "hazards must have shape "
            f"(batch_size, {NUMBER_OF_INTERVALS})"
        )
    if not values.is_floating_point():
        values = values.to(dtype=torch.get_default_dtype())
    _validate_finite(values, "hazards")
    if ((values < 0) | (values > 1)).any():
        raise ValueError("hazards must be between 0 and 1")
    interval_survival = (1.0 - values).clamp(min=0.0, max=1.0)
    return torch.cumprod(interval_survival, dim=1)


def logits_to_survival(logits: Tensor | object) -> Tensor:
    """Convert raw hazard logits directly to a survival curve."""
    return hazards_to_survival(logits_to_hazards(logits))


def _validate_event_indicators(
    event_observed: Tensor | object,
    batch_size: int,
) -> Tensor:
    values = _as_tensor(event_observed, "event_observed")
    if values.ndim == 0:
        values = values.reshape(1)
    if values.ndim != 1 or len(values) != batch_size:
        raise ValueError(
            "event_observed must be one-dimensional and match batch size"
        )
    _validate_finite(values, "event_observed")
    numeric = values.to(dtype=torch.float64)
    if not ((numeric == 0) | (numeric == 1)).all():
        raise ValueError("event_observed values must be boolean or 0/1")
    return numeric.to(dtype=torch.bool)


def _validate_sample_weight(
    sample_weight: Tensor | object,
    batch_size: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    weights = _as_tensor(sample_weight, "sample_weight")
    if weights.ndim == 0:
        weights = weights.reshape(1)
    if weights.ndim != 1 or len(weights) != batch_size:
        raise ValueError(
            "sample_weight must be one-dimensional and match batch size"
        )
    weights = weights.to(device=device, dtype=dtype)
    _validate_finite(weights, "sample_weight")
    if (weights < 0).any():
        raise ValueError("sample_weight cannot contain negative values")
    return weights


def discrete_time_survival_nll(
    logits: Tensor,
    durations: Tensor | object,
    event_observed: Tensor | object,
    *,
    sample_weight: Tensor | object | None = None,
    reduction: Reduction = "mean",
    interval_width: int = INTERVAL_WIDTH,
    maximum_horizon: int = MAXIMUM_HORIZON,
    number_of_intervals: int = NUMBER_OF_INTERVALS,
) -> Tensor:
    """Numerically stable discrete-time negative log-likelihood.

    Event rows survive intervals before their event bin and fail in that bin.
    Censored rows survive through their censoring bin.
    """
    if reduction not in {"none", "mean", "sum"}:
        raise ValueError("reduction must be 'none', 'mean', or 'sum'")
    values = _validate_logits(logits, number_of_intervals)
    batch_size = values.shape[0]
    indices = duration_to_interval_index(
        durations,
        interval_width,
        maximum_horizon,
        number_of_intervals,
    ).to(device=values.device)
    if len(indices) != batch_size:
        raise ValueError("durations length must match logits batch size")
    events = _validate_event_indicators(
        event_observed, batch_size
    ).to(device=values.device)

    positions = torch.arange(
        number_of_intervals, device=values.device
    ).unsqueeze(0)
    survive_count = indices + (~events).to(dtype=torch.long)
    survival_mask = positions < survive_count.unsqueeze(1)
    log_survival = F.logsigmoid(-values)
    per_row = -(log_survival * survival_mask).sum(dim=1)
    event_log_hazard = F.logsigmoid(values).gather(
        1, indices.unsqueeze(1)
    ).squeeze(1)
    per_row = per_row - event_log_hazard * events.to(dtype=values.dtype)

    weights: Tensor | None = None
    if sample_weight is not None:
        weights = _validate_sample_weight(
            sample_weight,
            batch_size,
            device=values.device,
            dtype=values.dtype,
        )
        per_row = per_row * weights

    if reduction == "none":
        return per_row
    if reduction == "sum":
        return per_row.sum()
    if weights is None:
        return per_row.mean()
    total_weight = weights.sum()
    if total_weight <= 0:
        raise ValueError(
            "weighted mean requires a positive total sample weight"
        )
    return per_row.sum() / total_weight


def median_rul_from_survival(
    survival: Tensor | object,
    interval_width: int = INTERVAL_WIDTH,
    maximum_horizon: int = MAXIMUM_HORIZON,
) -> Tensor:
    """Return first <=0.5 boundary, or the maximum horizon if never reached."""
    number_of_intervals = maximum_horizon // interval_width
    _validate_configuration(
        interval_width, maximum_horizon, number_of_intervals
    )
    values = _validate_survival(survival, number_of_intervals)
    reached = values <= 0.5
    first = reached.to(dtype=torch.int64).argmax(dim=1)
    boundary = (first + 1) * interval_width
    fallback = torch.full_like(boundary, maximum_horizon)
    return torch.where(reached.any(dim=1), boundary, fallback)


def q25_rul_from_survival(
    survival: Tensor | object,
    interval_width: int = INTERVAL_WIDTH,
    maximum_horizon: int = MAXIMUM_HORIZON,
) -> Tensor:
    """Return first <=0.75 boundary, or the maximum horizon if never reached."""
    number_of_intervals = maximum_horizon // interval_width
    _validate_configuration(
        interval_width, maximum_horizon, number_of_intervals
    )
    values = _validate_survival(survival, number_of_intervals)
    reached = values <= 0.75
    first = reached.to(dtype=torch.int64).argmax(dim=1)
    boundary = (first + 1) * interval_width
    fallback = torch.full_like(boundary, maximum_horizon)
    return torch.where(reached.any(dim=1), boundary, fallback)


def restricted_expected_rul_from_survival(
    survival: Tensor | object,
    interval_width: int = INTERVAL_WIDTH,
    maximum_horizon: int = MAXIMUM_HORIZON,
) -> Tensor:
    """Return interval-start restricted mean RUL through the horizon.

    ``survival`` contains interval-end values S(10), ..., S(200), while
    S(0) = 1 is implicit. Because the model assigns an event interval to its
    ending boundary, the restricted mean uses survival at interval starts:
    S(0), S(10), ..., S(190). The result is restricted to the configured
    maximum horizon (200 cycles by default) and does not extrapolate beyond it.
    """
    number_of_intervals = maximum_horizon // interval_width
    _validate_configuration(
        interval_width, maximum_horizon, number_of_intervals
    )
    values = _validate_survival(survival, number_of_intervals)
    return (1.0 + values[:, :-1].sum(dim=1)) * interval_width


def expected_rul_from_survival(
    survival: Tensor | object,
    interval_width: int = INTERVAL_WIDTH,
    maximum_horizon: int = MAXIMUM_HORIZON,
) -> Tensor:
    """Return interval-start expected RUL restricted to the modeled horizon."""
    return restricted_expected_rul_from_survival(
        survival, interval_width, maximum_horizon
    )


def event_probability_by_horizon(
    survival: Tensor | object,
    horizon: int,
    interval_width: int = INTERVAL_WIDTH,
    maximum_horizon: int = MAXIMUM_HORIZON,
) -> Tensor:
    """Return cumulative event probability at a modeled interval boundary."""
    number_of_intervals = maximum_horizon // interval_width
    _validate_configuration(
        interval_width, maximum_horizon, number_of_intervals
    )
    values = _validate_survival(survival, number_of_intervals)
    if (
        not isinstance(horizon, int)
        or isinstance(horizon, bool)
        or horizon <= 0
        or horizon > maximum_horizon
        or horizon % interval_width != 0
    ):
        raise ValueError(
            f"horizon must be an interval boundary from {interval_width} "
            f"to {maximum_horizon}"
        )
    return 1.0 - values[:, horizon // interval_width - 1]


def model_parameter_count(model: nn.Module) -> int:
    """Return the total number of trainable model parameters."""
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
