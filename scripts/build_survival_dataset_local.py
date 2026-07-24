"""Build the causal survival landmark dataset from local artifacts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.ml.build_survival_dataset import (
    DEFAULT_LANDMARK_STRIDE,
    FEATURE_COLUMNS,
    build_survival_dataset,
    build_survival_dataset_summary,
)


HEALTH_CYCLES_PATH = (
    PROJECT_ROOT / "data/cleaned/discharge_cycles_health.parquet"
)
COHORT_AUDIT_PATH = (
    PROJECT_ROOT / "data/quality/survival_cohort_audit.parquet"
)
METADATA_PATH = PROJECT_ROOT / "configs/battery_experiment_metadata.csv"
DATASET_PATH = PROJECT_ROOT / "data/ml/survival_landmark_dataset.parquet"
SUMMARY_PATH = PROJECT_ROOT / "data/ml/survival_dataset_summary.parquet"
REPORT_PATH = PROJECT_ROOT / "docs/ml_survival_dataset.md"


def _markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_No rows._"

    def display(value: object) -> str:
        if pd.isna(value):
            return ""
        if isinstance(value, float):
            return f"{value:.3f}".rstrip("0").rstrip(".")
        return str(value).replace("|", "\\|").replace("\n", " ")

    columns = [str(column) for column in frame.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for values in frame.itertuples(index=False, name=None):
        lines.append(
            "| " + " | ".join(display(value) for value in values) + " |"
        )
    return "\n".join(lines)


def write_report(
    dataset: pd.DataFrame,
    landmark_stride: int,
    output_path: Path = REPORT_PATH,
) -> None:
    battery_summary = (
        dataset.groupby(
            [
                "battery_id",
                "event_observed",
                "experiment_group",
                "termination_type",
            ],
            dropna=False,
        )
        .agg(
            landmark_rows=("prediction_cycle", "size"),
            first_landmark=("prediction_cycle", "min"),
            final_landmark=("prediction_cycle", "max"),
            minimum_remaining_duration=(
                "remaining_observed_duration",
                "min",
            ),
        )
        .reset_index()
    )
    missing = pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS,
            "missing_values": [
                int(dataset[column].isna().sum())
                for column in FEATURE_COLUMNS
            ],
        }
    )
    duration = dataset["remaining_observed_duration"].astype(float)
    duration_summary = pd.DataFrame(
        {
            "statistic": ["minimum", "p25", "median", "mean", "p75", "maximum"],
            "cycles": [
                duration.min(),
                duration.quantile(0.25),
                duration.median(),
                duration.mean(),
                duration.quantile(0.75),
                duration.max(),
            ],
        }
    )
    group_rows = (
        dataset.groupby("experiment_group")
        .size()
        .rename("landmark_rows")
        .reset_index()
    )
    termination_rows = (
        dataset.groupby("termination_type")
        .size()
        .rename("landmark_rows")
        .reset_index()
    )
    comparison_rows: list[dict[str, object]] = []
    for label, subset in (
        ("including software-crash batteries", dataset),
        (
            "excluding software-crash batteries",
            dataset.loc[
                ~dataset["termination_type"].eq("software_crash")
            ],
        ),
    ):
        events = subset.groupby("battery_id")["event_observed"].first()
        comparison_rows.append(
            {
                "comparison": label,
                "landmark_rows": len(subset),
                "eligible_batteries": subset["battery_id"].nunique(),
                "event_batteries": int(events.sum()),
                "censored_batteries": int((~events).sum()),
            }
        )
    comparison = pd.DataFrame(comparison_rows)
    battery_events = dataset.groupby("battery_id")["event_observed"].first()
    lines = [
        "# Causal landmark survival dataset",
        "",
        "This dataset supports exploratory dynamic survival predictions. It "
        "does not implement PyTorch training and does not modify the cohort "
        "decision, production SOH logic, dashboard, or AWS code.",
        "",
        "## Construction",
        "",
        "- Cohort statuses included: `incident_event`, `right_censored`.",
        "- Target: `relative_capacity_le_80pct_early_baseline` with "
        "`rule_two_of_next_three`.",
        "- A landmark uses the current and previous usable discharge "
        "observations only.",
        f"- Regular landmarks are spaced every {landmark_stride} usable "
        "observations from model entry.",
        "- Model entry and the final usable observation strictly before the "
        "event or censor boundary are forced into the dataset.",
        "- Event landmarks stop strictly before the validated event; censored "
        "landmarks stop strictly before the final usable censor cycle. The "
        "censor cycle is retained as the target boundary. A landmark on that "
        "same cycle would have zero remaining duration, so it is excluded by "
        "the required positive-duration rule.",
        "- Original discharge-cycle numbers define landmarks, slopes, and "
        "remaining durations.",
        "- Each battery's row weights sum to one, so long trajectories do not "
        "dominate solely by producing more landmarks.",
        "",
        "The original request also asked to include the final usable censor "
        "cycle as a landmark. That is mathematically incompatible with "
        "`remaining_observed_duration = censor_cycle - prediction_cycle` and "
        "the requirement to exclude durations less than or equal to zero. "
        "This build gives precedence to the positive-duration invariant and "
        "includes the last valid pre-censor landmark instead.",
        "",
        "## Overall summary",
        "",
        f"- Total landmark rows: **{len(dataset)}**",
        f"- Eligible batteries: **{dataset['battery_id'].nunique()}**",
        f"- Event batteries: **{int(battery_events.sum())}**",
        f"- Censored batteries: **{int((~battery_events).sum())}**",
        "- Dataset validation: **passed**",
        "",
        "## Landmark rows per battery",
        "",
        _markdown_table(battery_summary),
        "",
        "## Missing values per feature",
        "",
        _markdown_table(missing),
        "",
        "## Remaining-duration distribution",
        "",
        _markdown_table(duration_summary),
        "",
        "## Rows by experiment group",
        "",
        _markdown_table(group_rows),
        "",
        "## Rows by termination type",
        "",
        _markdown_table(termination_rows),
        "",
        "## Software-crash sensitivity",
        "",
        _markdown_table(comparison),
        "",
        "Software-crash termination is preserved as protocol context only. It "
        "does not create an event; crash-terminated batteries are event "
        "batteries only when the previously audited measurements independently "
        "validated the selected endpoint.",
        "",
        "## Feature boundary",
        "",
        "The model feature list is deliberately low-dimensional and excludes "
        "`battery_id`, protocol metadata, `reference_capacity_ah`, `soh`, "
        "`eol_flag`, `life_stage`, `rul_cycles_actual`, and "
        "`capacity_fade_from_initial_percent`. Protocol fields are preserved "
        "for later evaluation but are not encoded as model features.",
        "",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--health-cycles-path", type=Path, default=HEALTH_CYCLES_PATH
    )
    parser.add_argument(
        "--cohort-audit-path", type=Path, default=COHORT_AUDIT_PATH
    )
    parser.add_argument("--metadata-path", type=Path, default=METADATA_PATH)
    parser.add_argument("--dataset-path", type=Path, default=DATASET_PATH)
    parser.add_argument("--summary-path", type=Path, default=SUMMARY_PATH)
    parser.add_argument("--report-path", type=Path, default=REPORT_PATH)
    parser.add_argument(
        "--landmark-stride",
        type=int,
        default=DEFAULT_LANDMARK_STRIDE,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    health_cycles = pd.read_parquet(args.health_cycles_path)
    cohort_audit = pd.read_parquet(args.cohort_audit_path)
    metadata = pd.read_csv(args.metadata_path)
    dataset = build_survival_dataset(
        health_cycles,
        cohort_audit,
        metadata,
        landmark_stride=args.landmark_stride,
    )
    summary = build_survival_dataset_summary(dataset)
    args.dataset_path.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_parquet(args.dataset_path, index=False)
    summary.to_parquet(args.summary_path, index=False)
    write_report(dataset, args.landmark_stride, args.report_path)
    print(f"Wrote {len(dataset):,} landmarks to {args.dataset_path}")
    print(f"Wrote {len(summary):,} summary rows to {args.summary_path}")
    print(f"Wrote report to {args.report_path}")
    print(
        f"Eligible batteries: {dataset['battery_id'].nunique()}, "
        f"events: {dataset.groupby('battery_id')['event_observed'].first().sum()}, "
        f"censored: "
        f"{(~dataset.groupby('battery_id')['event_observed'].first()).sum()}"
    )
    print("Dataset validation passed.")


if __name__ == "__main__":
    main()
