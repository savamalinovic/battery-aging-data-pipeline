import math

import pytest
import torch
from torch import nn
import torch.nn.functional as F

from pipeline.ml.discrete_time_survival import (
    DiscreteTimeSurvivalMLP,
    discrete_time_survival_nll,
    duration_to_interval_index,
    event_probability_by_horizon,
    expected_rul_from_survival,
    hazards_to_survival,
    logits_to_hazards,
    logits_to_survival,
    median_rul_from_survival,
    model_parameter_count,
)


def test_model_output_shape_and_exactly_twenty_logits() -> None:
    model = DiscreteTimeSurvivalMLP(number_of_features=11)
    output = model(torch.randn(7, 11))

    assert output.shape == (7, 20)
    assert model.network[-1].out_features == 20
    assert model_parameter_count(model) == 508


def test_model_contains_dropout_point_two() -> None:
    model = DiscreteTimeSurvivalMLP()
    dropouts = [
        module for module in model.modules() if isinstance(module, nn.Dropout)
    ]

    assert len(dropouts) == 1
    assert dropouts[0].p == pytest.approx(0.20)


@pytest.mark.parametrize(
    ("hidden_layers", "dropout", "parameter_count"),
    [
        ([], 0.0, 240),
        ([8], 0.0, 276),
        ([8], 0.2, 276),
        ([16, 8], 0.0, 508),
        ([32, 16], 0.2, 1252),
    ],
)
def test_configurable_architectures_have_expected_shape_and_parameter_count(
    hidden_layers: list[int],
    dropout: float,
    parameter_count: int,
) -> None:
    model = DiscreteTimeSurvivalMLP(
        hidden_layers=hidden_layers,
        dropout=dropout,
    )

    assert model(torch.randn(4, 11)).shape == (4, 20)
    assert model.hidden_layers == tuple(hidden_layers)
    assert model_parameter_count(model) == parameter_count


def test_one_hidden_layer_dropout_is_applied_before_output() -> None:
    model = DiscreteTimeSurvivalMLP(
        hidden_layers=[8],
        dropout=0.2,
    )
    dropouts = [
        module for module in model.modules() if isinstance(module, nn.Dropout)
    ]

    assert len(dropouts) == 1
    assert dropouts[0].p == pytest.approx(0.2)


def test_default_architecture_remains_sixteen_then_eight() -> None:
    model = DiscreteTimeSurvivalMLP()
    linear_layers = [
        module for module in model.modules() if isinstance(module, nn.Linear)
    ]

    assert [
        (layer.in_features, layer.out_features) for layer in linear_layers
    ] == [(11, 16), (16, 8), (8, 20)]
    assert model_parameter_count(model) == 508


def test_duration_to_interval_boundary_cases() -> None:
    durations = torch.tensor([1, 10, 11, 20, 21, 190, 191, 200])

    assert duration_to_interval_index(durations).tolist() == [
        0,
        0,
        1,
        1,
        2,
        18,
        19,
        19,
    ]


@pytest.mark.parametrize(
    "durations",
    [
        [0],
        [-1],
        [201],
        [1.5],
        [float("nan")],
        [float("inf")],
    ],
)
def test_invalid_durations_are_rejected(durations: list[float]) -> None:
    with pytest.raises(ValueError):
        duration_to_interval_index(durations)


def test_event_loss_matches_logsigmoid_formula() -> None:
    logits = torch.tensor([[0.2] * 20], dtype=torch.float64)
    duration = torch.tensor([11])
    loss = discrete_time_survival_nll(
        logits, duration, [True], reduction="none"
    )
    expected = -F.logsigmoid(-logits[0, 0]) - F.logsigmoid(logits[0, 1])

    assert loss.item() == pytest.approx(expected.item())


def test_censored_loss_matches_logsigmoid_formula() -> None:
    logits = torch.tensor([[0.2] * 20], dtype=torch.float64)
    loss = discrete_time_survival_nll(
        logits, [11], [False], reduction="none"
    )
    expected = -F.logsigmoid(-logits[0, :2]).sum()

    assert loss.item() == pytest.approx(expected.item())


def test_event_and_censoring_produce_different_losses() -> None:
    logits = torch.zeros(2, 20)
    logits[:, 1] = 2.0
    losses = discrete_time_survival_nll(
        logits,
        [11, 11],
        [True, False],
        reduction="none",
    )

    assert losses[0] < losses[1]


def test_sample_weighted_mean_uses_sum_of_weights() -> None:
    logits = torch.tensor(
        [[-0.5] * 20, [0.5] * 20], dtype=torch.float64
    )
    raw = discrete_time_survival_nll(
        logits, [10, 20], [True, False], reduction="none"
    )
    weights = torch.tensor([1.0, 3.0], dtype=torch.float64)
    weighted = discrete_time_survival_nll(
        logits,
        [10, 20],
        [True, False],
        sample_weight=weights,
        reduction="mean",
    )

    assert weighted.item() == pytest.approx(
        ((raw * weights).sum() / weights.sum()).item()
    )


def test_invalid_loss_inputs_are_rejected() -> None:
    logits = torch.zeros(2, 20)

    with pytest.raises(ValueError, match="logits must have shape"):
        discrete_time_survival_nll(
            torch.zeros(2, 19), [1, 2], [True, False]
        )
    with pytest.raises(ValueError, match="event_observed"):
        discrete_time_survival_nll(logits, [1, 2], [True, 2])
    with pytest.raises(ValueError, match="length"):
        discrete_time_survival_nll(logits, [1], [True, False])
    with pytest.raises(ValueError, match="negative"):
        discrete_time_survival_nll(
            logits,
            [1, 2],
            [True, False],
            sample_weight=[1.0, -1.0],
        )
    with pytest.raises(ValueError, match="positive total"):
        discrete_time_survival_nll(
            logits,
            [1, 2],
            [True, False],
            sample_weight=[0.0, 0.0],
        )
    with pytest.raises(ValueError, match="NaN or infinite"):
        bad_logits = logits.clone()
        bad_logits[0, 0] = float("nan")
        discrete_time_survival_nll(
            bad_logits, [1, 2], [True, False]
        )


def test_hazards_are_probabilities() -> None:
    hazards = logits_to_hazards(torch.tensor([[-3.0, 0.0, 3.0] + [0.0] * 17]))

    assert ((hazards > 0) & (hazards < 1)).all()


def test_survival_never_increases_and_starts_at_or_below_one() -> None:
    survival = logits_to_survival(torch.randn(5, 20))

    assert (survival[:, 0] <= 1).all()
    assert (survival[:, 1:] <= survival[:, :-1]).all()


def test_deterministic_hazards_produce_expected_survival() -> None:
    hazards = torch.zeros(1, 20, dtype=torch.float64)
    hazards[0, 0] = 0.10
    hazards[0, 1] = 0.20
    survival = hazards_to_survival(hazards)

    assert survival[0, 0].item() == pytest.approx(0.90)
    assert survival[0, 1].item() == pytest.approx(0.72)
    assert survival[0, -1].item() == pytest.approx(0.72)


def test_median_rul_uses_first_half_survival_boundary() -> None:
    survival = torch.tensor(
        [
            [0.8, 0.6, 0.5] + [0.4] * 17,
            [0.9] * 20,
        ]
    )

    assert median_rul_from_survival(survival).tolist() == [30, 200]


def test_restricted_expected_rul_for_half_survival_is_105_cycles() -> None:
    survival = torch.tensor([[0.5] * 20])

    assert expected_rul_from_survival(survival).item() == pytest.approx(105.0)


def test_restricted_expected_rul_for_full_survival_is_200_cycles() -> None:
    survival = torch.ones(1, 20)

    assert expected_rul_from_survival(survival).item() == pytest.approx(200.0)


def test_restricted_expected_rul_for_zero_survival_is_10_cycles() -> None:
    survival = torch.zeros(1, 20)

    assert expected_rul_from_survival(survival).item() == pytest.approx(10.0)


def test_restricted_expected_rul_stays_within_modeled_horizon() -> None:
    hazards = torch.rand(100, 20)
    survival = hazards_to_survival(hazards)
    expected_rul = expected_rul_from_survival(survival)

    assert (expected_rul >= 10.0).all()
    assert (expected_rul <= 200.0).all()


def test_gradients_propagate_through_expected_rul() -> None:
    logits = torch.randn(3, 20, requires_grad=True)
    expected_rul = expected_rul_from_survival(
        logits_to_survival(logits)
    ).sum()
    expected_rul.backward()

    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert logits.grad.abs().sum() > 0


def test_event_probability_at_requested_horizons() -> None:
    hazards = torch.full((1, 20), 0.10, dtype=torch.float64)
    survival = hazards_to_survival(hazards)

    for horizon in (10, 20, 50, 100, 200):
        intervals = horizon // 10
        expected = 1.0 - math.pow(0.9, intervals)
        actual = event_probability_by_horizon(survival, horizon)
        assert actual.item() == pytest.approx(expected)


def test_gradients_propagate_through_survival_loss() -> None:
    logits = torch.randn(3, 20, requires_grad=True)
    loss = discrete_time_survival_nll(
        logits, [5, 25, 100], [True, False, True]
    )
    loss.backward()

    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert logits.grad.abs().sum() > 0


def test_one_optimizer_step_changes_model_parameters() -> None:
    torch.manual_seed(7)
    model = DiscreteTimeSurvivalMLP()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    features = torch.randn(4, 11)
    before = [parameter.detach().clone() for parameter in model.parameters()]

    optimizer.zero_grad()
    logits = model(features)
    loss = discrete_time_survival_nll(
        logits,
        [5, 15, 35, 80],
        [True, False, True, False],
    )
    loss.backward()
    optimizer.step()

    assert any(
        not torch.equal(old, new.detach())
        for old, new in zip(before, model.parameters())
    )
