from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import torch

from pipeline.ml.build_survival_dataset import FEATURE_COLUMNS
from pipeline.ml.discrete_time_survival import discrete_time_survival_nll
from pipeline.ml.train_neural_survival import (
    OOF_PREDICTION_COLUMNS,
    FoldSplit,
    TrainingConfig,
    fit_fold_scaler,
    make_grouped_folds,
    train_grouped_cross_validation,
    train_one_fold,
    validate_training_dataset,
)


def _synthetic_dataset(
    *,
    battery_count: int = 25,
    event_battery_count: int = 10,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for battery_number in range(battery_count):
        battery_id = f"S{battery_number:03d}"
        event_observed = battery_number < event_battery_count
        landmark_count = 2 + battery_number % 3
        for landmark_number in range(landmark_count):
            row: dict[str, object] = {
                "battery_id": battery_id,
                "prediction_cycle": 5 * (landmark_number + 1),
                "event_observed": event_observed,
                "remaining_observed_duration": (
                    20 + battery_number + 3 * landmark_number
                ),
                "sample_weight": 1.0 / landmark_count,
                "termination_type": (
                    "software_crash"
                    if battery_number in {0, 1}
                    else "capacity_threshold"
                ),
            }
            for feature_number, feature_name in enumerate(FEATURE_COLUMNS):
                row[feature_name] = (
                    battery_number * 10.0
                    + landmark_number
                    + feature_number / 100.0
                )
            rows.append(row)
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def synthetic_dataset() -> pd.DataFrame:
    return _synthetic_dataset()


@pytest.fixture(scope="module")
def cross_validation_run(
    tmp_path_factory: pytest.TempPathFactory,
    synthetic_dataset: pd.DataFrame,
):
    output = tmp_path_factory.mktemp("neural-survival-cv")
    config = TrainingConfig(
        maximum_epochs=6,
        early_stopping_patience=2,
        minimum_improvement=0.0001,
    )
    result = train_grouped_cross_validation(
        synthetic_dataset,
        model_directory=output / "models",
        oof_predictions_path=output / "oof.parquet",
        fold_metrics_path=output / "metrics.parquet",
        training_history_path=output / "history.parquet",
        config=config,
    )
    return output, config, result


def _rows_for_split(
    dataset: pd.DataFrame, battery_ids: tuple[str, ...]
) -> pd.DataFrame:
    return dataset.loc[dataset["battery_id"].isin(battery_ids)].copy()


def test_no_battery_overlap_and_every_battery_has_one_test_fold(
    synthetic_dataset: pd.DataFrame,
) -> None:
    folds = make_grouped_folds(synthetic_dataset)
    all_test_ids: list[str] = []

    for fold in folds:
        train = set(fold.train_battery_ids)
        validation = set(fold.validation_battery_ids)
        test = set(fold.test_battery_ids)
        assert train.isdisjoint(validation)
        assert train.isdisjoint(test)
        assert validation.isdisjoint(test)
        all_test_ids.extend(fold.test_battery_ids)

    expected_ids = set(synthetic_dataset["battery_id"])
    assert set(all_test_ids) == expected_ids
    assert len(all_test_ids) == len(set(all_test_ids))


def test_outer_test_folds_have_exactly_two_event_batteries(
    synthetic_dataset: pd.DataFrame,
) -> None:
    event_by_battery = (
        synthetic_dataset.groupby("battery_id")["event_observed"].first()
    )
    folds = make_grouped_folds(synthetic_dataset)

    assert [
        int(event_by_battery.loc[list(fold.test_battery_ids)].sum())
        for fold in folds
    ] == [2, 2, 2, 2, 2]


def test_scaler_fits_only_training_rows_and_preserves_feature_order(
    synthetic_dataset: pd.DataFrame,
) -> None:
    fold = make_grouped_folds(synthetic_dataset)[0]
    scaler = fit_fold_scaler(
        synthetic_dataset, fold.train_battery_ids
    )
    train_rows = _rows_for_split(
        synthetic_dataset, fold.train_battery_ids
    )
    expected_mean = train_rows.loc[:, FEATURE_COLUMNS].mean().to_numpy()
    combined_mean = synthetic_dataset.loc[:, FEATURE_COLUMNS].mean().to_numpy()

    assert tuple(scaler.feature_names_in_) == FEATURE_COLUMNS
    assert np.allclose(scaler.mean_, expected_mean)
    assert not np.allclose(scaler.mean_, combined_mean)
    assert set(fold.validation_battery_ids).isdisjoint(
        fold.train_battery_ids
    )
    assert set(fold.test_battery_ids).isdisjoint(fold.train_battery_ids)


def test_sample_weights_sum_to_one_per_battery(
    synthetic_dataset: pd.DataFrame,
) -> None:
    sums = synthetic_dataset.groupby("battery_id")["sample_weight"].sum()
    assert np.allclose(sums, 1.0)
    validate_training_dataset(synthetic_dataset)

    invalid = synthetic_dataset.copy()
    invalid.loc[invalid.index[0], "sample_weight"] = 0.9
    with pytest.raises(ValueError, match="sum to approximately one"):
        validate_training_dataset(invalid)


def test_early_stopping_restores_lowest_validation_loss_state(
    synthetic_dataset: pd.DataFrame,
) -> None:
    fold = make_grouped_folds(synthetic_dataset)[0]
    scaler = fit_fold_scaler(
        synthetic_dataset, fold.train_battery_ids
    )
    train_rows = _rows_for_split(
        synthetic_dataset, fold.train_battery_ids
    )
    validation_rows = _rows_for_split(
        synthetic_dataset, fold.validation_battery_ids
    )
    config = TrainingConfig(
        maximum_epochs=20,
        early_stopping_patience=2,
        minimum_improvement=1_000_000.0,
    )
    trained = train_one_fold(
        train_rows,
        validation_rows,
        scaler,
        fold_number=fold.fold_number,
        config=config,
    )

    features = torch.as_tensor(
        scaler.transform(
            validation_rows.loc[:, FEATURE_COLUMNS].astype(float)
        ),
        dtype=torch.float32,
    )
    durations = torch.as_tensor(
        validation_rows["remaining_observed_duration"].to_numpy(copy=True),
        dtype=torch.long,
    )
    events = torch.as_tensor(
        validation_rows["event_observed"].to_numpy(copy=True),
        dtype=torch.bool,
    )
    weights = torch.as_tensor(
        validation_rows["sample_weight"].to_numpy(copy=True),
        dtype=torch.float32,
    )
    trained.model.eval()
    with torch.no_grad():
        restored_loss = discrete_time_survival_nll(
            trained.model(features),
            durations,
            events,
            sample_weight=weights,
        )

    assert len(trained.history) == 3
    assert trained.history["is_best_epoch"].sum() == 1
    expected_best_row = trained.history.loc[
        trained.history["validation_loss"].idxmin()
    ]
    assert trained.best_epoch == expected_best_row["epoch"]
    assert trained.best_validation_loss == pytest.approx(
        expected_best_row["validation_loss"]
    )
    assert float(restored_loss) == pytest.approx(
        trained.best_validation_loss, abs=1e-7
    )


def test_checkpoint_metadata_and_feature_order(
    cross_validation_run,
) -> None:
    _, config, result = cross_validation_run
    required_keys = {
        "model_state_dict",
        "feature_names",
        "interval_width",
        "maximum_horizon",
        "number_of_intervals",
        "fold_number",
        "random_seed",
        "best_epoch",
        "best_validation_loss",
        "train_battery_ids",
        "validation_battery_ids",
        "test_battery_ids",
    }

    assert len(result.checkpoint_paths) == 5
    assert len(result.scaler_paths) == 5
    for fold, checkpoint_path, scaler_path in zip(
        result.folds, result.checkpoint_paths, result.scaler_paths
    ):
        checkpoint = torch.load(checkpoint_path, weights_only=False)
        scaler = joblib.load(scaler_path)
        assert required_keys.issubset(checkpoint)
        assert checkpoint["feature_names"] == list(FEATURE_COLUMNS)
        assert tuple(scaler.feature_names_in_) == FEATURE_COLUMNS
        assert checkpoint["fold_number"] == fold.fold_number
        assert checkpoint["random_seed"] == config.random_seed
        assert checkpoint["train_battery_ids"] == list(
            fold.train_battery_ids
        )
        assert checkpoint["validation_battery_ids"] == list(
            fold.validation_battery_ids
        )
        assert checkpoint["test_battery_ids"] == list(fold.test_battery_ids)


def test_oof_predictions_contain_only_each_folds_test_batteries(
    synthetic_dataset: pd.DataFrame,
    cross_validation_run,
) -> None:
    _, _, result = cross_validation_run
    assert len(result.oof_predictions) == len(synthetic_dataset)

    for fold in result.folds:
        predicted_ids = set(
            result.oof_predictions.loc[
                result.oof_predictions["fold_number"].eq(fold.fold_number),
                "battery_id",
            ]
        )
        assert predicted_ids == set(fold.test_battery_ids)
        assert predicted_ids.isdisjoint(fold.train_battery_ids)
        assert predicted_ids.isdisjoint(fold.validation_battery_ids)


def test_prediction_columns_and_ranges(cross_validation_run) -> None:
    output, _, result = cross_validation_run
    predictions = result.oof_predictions

    assert tuple(predictions.columns) == OOF_PREDICTION_COLUMNS
    assert (output / "oof.parquet").exists()
    assert predictions["predicted_median_rul"].between(10, 200).all()
    assert (
        predictions["predicted_median_rul"].to_numpy(dtype=int) % 10 == 0
    ).all()
    assert predictions[
        "predicted_restricted_expected_rul"
    ].between(10, 200).all()
    probability_columns = [
        f"event_probability_{horizon}"
        for horizon in (10, 20, 50, 100, 200)
    ]
    assert predictions[probability_columns].ge(0).all().all()
    assert predictions[probability_columns].le(1).all().all()
    assert (
        np.diff(
            predictions[probability_columns].to_numpy(dtype=float), axis=1
        )
        >= -1e-7
    ).all()


def test_training_history_records_every_epoch_and_best_epoch(
    cross_validation_run,
) -> None:
    _, _, result = cross_validation_run
    for fold_number, history in result.training_history.groupby(
        "fold_number"
    ):
        assert history["epoch"].tolist() == list(
            range(1, len(history) + 1)
        )
        assert history["is_best_epoch"].sum() == 1
        best_epoch = int(
            result.fold_metrics.loc[
                result.fold_metrics["fold_number"].eq(fold_number),
                "best_epoch",
            ].iloc[0]
        )
        assert history.loc[
            history["is_best_epoch"], "epoch"
        ].iloc[0] == best_epoch
        assert history["metric_scope"].eq("exploratory").all()


def test_reproducibility_on_small_synthetic_dataset(
    synthetic_dataset: pd.DataFrame,
    cross_validation_run,
    tmp_path: Path,
) -> None:
    _, config, first = cross_validation_run
    second = train_grouped_cross_validation(
        synthetic_dataset,
        model_directory=tmp_path / "models",
        oof_predictions_path=tmp_path / "oof.parquet",
        fold_metrics_path=tmp_path / "metrics.parquet",
        training_history_path=tmp_path / "history.parquet",
        config=config,
    )

    assert second.folds == first.folds
    numeric_metric_columns = [
        "weighted_test_nll",
        "event_landmark_mae_expected_rul",
        "event_landmark_mae_median_rul",
        "best_validation_loss",
    ]
    assert np.allclose(
        first.fold_metrics[numeric_metric_columns],
        second.fold_metrics[numeric_metric_columns],
        rtol=1e-7,
        atol=1e-8,
    )
    prediction_columns = [
        column
        for column in OOF_PREDICTION_COLUMNS
        if column.startswith("predicted_")
        or column.startswith("event_probability_")
    ]
    assert np.allclose(
        first.oof_predictions[prediction_columns],
        second.oof_predictions[prediction_columns],
        rtol=1e-7,
        atol=1e-8,
    )
