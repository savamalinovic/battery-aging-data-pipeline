"""Build a read-only eligibility audit for the selected survival cohort."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pipeline.ml.survival_cycle_eligibility import (
    apply_ml_cycle_eligibility_policy,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DISCHARGE_PATH = PROJECT_ROOT / "data/cleaned/discharge_cycles.parquet"
HEALTH_CYCLES_PATH = (
    PROJECT_ROOT / "data/cleaned/discharge_cycles_health.parquet"
)
HEALTH_QUALITY_PATH = (
    PROJECT_ROOT / "data/quality/health_quality_summary.parquet"
)
EOL_AUDIT_PATH = PROJECT_ROOT / "data/quality/eol_event_quality_audit.parquet"
METADATA_PATH = PROJECT_ROOT / "configs/battery_experiment_metadata.csv"
AUDIT_PARQUET_PATH = (
    PROJECT_ROOT / "data/quality/survival_cohort_audit.parquet"
)
AUDIT_CSV_PATH = PROJECT_ROOT / "data/quality/survival_cohort_audit.csv"
REPORT_PATH = PROJECT_ROOT / "docs/ml_survival_cohort_audit.md"

ENDPOINT_DEFINITION = "relative_capacity_le_80pct_early_baseline"
VALIDATION_RULE = "rule_two_of_next_three"
BASELINE_CYCLE_COUNT = 5
THRESHOLD_FRACTION = 0.80
PREVIOUS_RAW_EVENT_COUNT = 14

STATUS_ORDER = (
    "incident_event",
    "right_censored",
    "prevalent_at_entry",
    "excluded_health_quality",
    "excluded_insufficient_baseline",
    "excluded_no_followup",
)

OUTPUT_COLUMNS = (
    "battery_id",
    "experiment_group",
    "termination_type",
    "health_usable_for_analytics",
    "plausible_cycle_count",
    "early_baseline_capacity_ah",
    "baseline_start_cycle",
    "baseline_complete_cycle",
    "model_entry_cycle",
    "selected_threshold_capacity_ah",
    "validated_event_cycle",
    "last_usable_cycle",
    "cohort_status",
    "event_observed",
    "observed_duration_from_entry",
    "usable_cycles_before_event_or_censoring",
    "exclusion_reason",
    "endpoint_definition",
    "validation_rule",
)

INTEGER_COLUMNS = (
    "plausible_cycle_count",
    "baseline_start_cycle",
    "baseline_complete_cycle",
    "model_entry_cycle",
    "validated_event_cycle",
    "last_usable_cycle",
    "observed_duration_from_entry",
    "usable_cycles_before_event_or_censoring",
)


def _require_columns(
    frame: pd.DataFrame, columns: set[str], source_name: str
) -> None:
    missing = sorted(columns.difference(frame.columns))
    if missing:
        raise ValueError(
            f"{source_name} is missing required columns: {', '.join(missing)}"
        )


def validate_inputs(
    discharge_cycles: pd.DataFrame,
    health_cycles: pd.DataFrame,
    health_quality: pd.DataFrame,
    eol_audit: pd.DataFrame,
    metadata: pd.DataFrame,
) -> None:
    """Validate the five read-only source artifacts and their battery keys."""
    _require_columns(
        discharge_cycles,
        {"battery_id", "discharge_cycle_number"},
        "discharge_cycles",
    )
    _require_columns(
        health_cycles,
        {
            "battery_id",
            "capacity_ah",
            "original_discharge_cycle_number",
        },
        "discharge_cycles_health",
    )
    _require_columns(
        health_quality,
        {
            "battery_id",
            "plausible_discharge_cycles",
            "usable_for_health_analytics",
            "health_exclusion_reason",
        },
        "health_quality_summary",
    )
    _require_columns(
        eol_audit,
        {
            "battery_id",
            "endpoint_definition",
            "validation_rule",
            "event_observed",
        },
        "eol_event_quality_audit",
    )
    _require_columns(
        metadata,
        {"battery_id", "experiment_group", "termination_type"},
        "battery_experiment_metadata",
    )

    for name, frame in (
        ("health_quality_summary", health_quality),
        ("battery_experiment_metadata", metadata),
    ):
        duplicated = frame.loc[frame["battery_id"].duplicated(), "battery_id"]
        if len(duplicated):
            raise ValueError(
                f"{name} has duplicate battery IDs: "
                + ", ".join(sorted(duplicated.astype(str).unique()))
            )

    metadata_ids = set(metadata["battery_id"].astype(str))
    for name, frame in (
        ("discharge_cycles", discharge_cycles),
        ("health_quality_summary", health_quality),
    ):
        missing_metadata = set(frame["battery_id"].astype(str)) - metadata_ids
        if missing_metadata:
            raise ValueError(
                f"{name} has batteries missing metadata: "
                + ", ".join(sorted(missing_metadata))
            )

    raw_keys = set(
        zip(
            discharge_cycles["battery_id"].astype(str),
            pd.to_numeric(
                discharge_cycles["discharge_cycle_number"], errors="coerce"
            ),
        )
    )
    health_keys = set(
        zip(
            health_cycles["battery_id"].astype(str),
            pd.to_numeric(
                health_cycles["original_discharge_cycle_number"],
                errors="coerce",
            ),
        )
    )
    missing_raw_rows = health_keys - raw_keys
    if missing_raw_rows:
        sample = sorted(missing_raw_rows)[:5]
        raise ValueError(
            "Health-cycle original timeline rows are absent from raw "
            f"discharge cycles; examples: {sample}"
        )


def two_of_next_three_event_position(
    capacities: pd.Series | np.ndarray,
    threshold: float,
) -> int | None:
    """Return the first persistent crossing position in an ordered series."""
    values = np.asarray(capacities, dtype=float)
    if not np.isfinite(threshold):
        return None
    below = values <= threshold
    for position in np.flatnonzero(below):
        if below[position + 1 : position + 4].sum() >= 2:
            return int(position)
    return None


def _nullable_int(value: Any) -> int | None:
    return None if value is None or pd.isna(value) else int(value)


def _empty_outcome_row(
    battery_id: str,
    metadata_row: pd.Series,
    health_usable: bool,
    plausible_count: int,
) -> dict[str, Any]:
    return {
        "battery_id": battery_id,
        "experiment_group": metadata_row["experiment_group"],
        "termination_type": metadata_row["termination_type"],
        "health_usable_for_analytics": health_usable,
        "plausible_cycle_count": plausible_count,
        "early_baseline_capacity_ah": None,
        "baseline_start_cycle": None,
        "baseline_complete_cycle": None,
        "model_entry_cycle": None,
        "selected_threshold_capacity_ah": None,
        "validated_event_cycle": None,
        "last_usable_cycle": None,
        "cohort_status": None,
        "event_observed": False,
        "observed_duration_from_entry": None,
        "usable_cycles_before_event_or_censoring": None,
        "exclusion_reason": None,
        "endpoint_definition": ENDPOINT_DEFINITION,
        "validation_rule": VALIDATION_RULE,
    }


def build_survival_cohort_audit(
    health_cycles: pd.DataFrame,
    health_quality: pd.DataFrame,
    metadata: pd.DataFrame,
) -> pd.DataFrame:
    """Classify every metadata battery for the selected survival cohort."""
    health_cycles = apply_ml_cycle_eligibility_policy(health_cycles)
    quality = health_quality.set_index("battery_id")
    metadata_indexed = metadata.set_index("battery_id", drop=False)
    rows: list[dict[str, Any]] = []

    for battery_id in metadata["battery_id"].astype(str):
        if battery_id not in quality.index:
            raise ValueError(f"Missing health-quality row for {battery_id}")
        quality_row = quality.loc[battery_id]
        metadata_row = metadata_indexed.loc[battery_id]
        health_usable = bool(quality_row["usable_for_health_analytics"])
        plausible_count = int(quality_row["plausible_discharge_cycles"])
        row = _empty_outcome_row(
            battery_id,
            metadata_row,
            health_usable,
            plausible_count,
        )

        battery_cycles = health_cycles.loc[
            health_cycles["battery_id"].astype(str).eq(battery_id)
        ].copy()
        battery_cycles = battery_cycles.reset_index(drop=True)

        if not health_usable:
            reason = quality_row.get("health_exclusion_reason")
            detail = (
                str(reason)
                if pd.notna(reason)
                else "battery_not_usable_for_health_analytics"
            )
            row.update(
                cohort_status="excluded_health_quality",
                exclusion_reason=detail,
            )
            rows.append(row)
            continue

        # For eligible batteries the health table is the authoritative list
        # of observations that passed the existing per-cycle quality rules.
        if len(battery_cycles) != plausible_count:
            raise ValueError(
                f"{battery_id} has {len(battery_cycles)} usable health rows "
                f"but health quality reports {plausible_count}"
            )

        if len(battery_cycles) < BASELINE_CYCLE_COUNT:
            row.update(
                cohort_status="excluded_insufficient_baseline",
                exclusion_reason="fewer_than_5_plausible_cycles",
                last_usable_cycle=(
                    _nullable_int(
                        battery_cycles[
                            "original_discharge_cycle_number"
                        ].max()
                    )
                    if len(battery_cycles)
                    else None
                ),
            )
            rows.append(row)
            continue

        baseline_cycles = battery_cycles.head(BASELINE_CYCLE_COUNT)
        baseline = float(baseline_cycles["capacity_ah"].mean())
        baseline_start = int(
            baseline_cycles.iloc[0]["original_discharge_cycle_number"]
        )
        baseline_complete = int(
            baseline_cycles.iloc[-1]["original_discharge_cycle_number"]
        )
        model_entry = baseline_complete
        threshold = baseline * THRESHOLD_FRACTION
        last_usable = int(
            battery_cycles["original_discharge_cycle_number"].max()
        )
        event_position = two_of_next_three_event_position(
            battery_cycles["capacity_ah"], threshold
        )
        event_cycle = (
            None
            if event_position is None
            else int(
                battery_cycles.iloc[event_position][
                    "original_discharge_cycle_number"
                ]
            )
        )
        has_followup = bool(
            (
                battery_cycles["original_discharge_cycle_number"]
                > model_entry
            ).any()
        )

        row.update(
            early_baseline_capacity_ah=baseline,
            baseline_start_cycle=baseline_start,
            baseline_complete_cycle=baseline_complete,
            model_entry_cycle=model_entry,
            selected_threshold_capacity_ah=threshold,
            validated_event_cycle=event_cycle,
            last_usable_cycle=last_usable,
        )

        if event_cycle is not None and event_cycle <= model_entry:
            row.update(
                cohort_status="prevalent_at_entry",
                exclusion_reason="validated_event_on_or_before_model_entry",
            )
        elif not has_followup:
            row.update(
                cohort_status="excluded_no_followup",
                exclusion_reason="no_usable_observation_after_model_entry",
            )
        elif event_cycle is not None:
            duration = event_cycle - model_entry
            at_risk_cycles = int(
                (
                    (
                        battery_cycles["original_discharge_cycle_number"]
                        > model_entry
                    )
                    & (
                        battery_cycles["original_discharge_cycle_number"]
                        <= event_cycle
                    )
                ).sum()
            )
            row.update(
                cohort_status="incident_event",
                event_observed=True,
                observed_duration_from_entry=duration,
                usable_cycles_before_event_or_censoring=at_risk_cycles,
            )
        else:
            duration = last_usable - model_entry
            at_risk_cycles = int(
                (
                    battery_cycles["original_discharge_cycle_number"]
                    > model_entry
                ).sum()
            )
            row.update(
                cohort_status="right_censored",
                observed_duration_from_entry=duration,
                usable_cycles_before_event_or_censoring=at_risk_cycles,
            )
        rows.append(row)

    audit = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    for column in INTEGER_COLUMNS:
        audit[column] = pd.array(audit[column], dtype="Int64")
    audit["event_observed"] = audit["event_observed"].astype(bool)
    audit["health_usable_for_analytics"] = audit[
        "health_usable_for_analytics"
    ].astype(bool)
    return audit


def _markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_No rows._"

    def display(value: Any) -> str:
        if pd.isna(value):
            return ""
        if isinstance(value, (float, np.floating)):
            return f"{float(value):.3f}".rstrip("0").rstrip(".")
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


def _status_counts(audit: pd.DataFrame) -> pd.DataFrame:
    counts = audit["cohort_status"].value_counts()
    return pd.DataFrame(
        {
            "cohort_status": STATUS_ORDER,
            "battery_count": [int(counts.get(status, 0)) for status in STATUS_ORDER],
        }
    )


def _breakdown(audit: pd.DataFrame, column: str) -> pd.DataFrame:
    table = pd.crosstab(audit[column], audit["cohort_status"])
    for status in STATUS_ORDER:
        if status not in table:
            table[status] = 0
    return (
        table[list(STATUS_ORDER)]
        .reset_index()
        .sort_values(column)
        .reset_index(drop=True)
    )


def _id_list(audit: pd.DataFrame, status: str) -> str:
    values = sorted(
        audit.loc[audit["cohort_status"].eq(status), "battery_id"].astype(str)
    )
    return ", ".join(f"`{value}`" for value in values) if values else "_None._"


def _raw_selected_events(eol_audit: pd.DataFrame) -> pd.DataFrame:
    return eol_audit.loc[
        eol_audit["endpoint_definition"].eq(ENDPOINT_DEFINITION)
        & eol_audit["validation_rule"].eq(VALIDATION_RULE)
        & eol_audit["event_observed"].fillna(False).astype(bool)
    ].copy()


def write_report(
    audit: pd.DataFrame,
    eol_audit: pd.DataFrame,
    output_path: Path = REPORT_PATH,
) -> None:
    incident = audit.loc[audit["cohort_status"].eq("incident_event")]
    censored = audit.loc[audit["cohort_status"].eq("right_censored")]
    eligible = audit.loc[
        audit["cohort_status"].isin(["incident_event", "right_censored"])
    ]
    raw_events = _raw_selected_events(eol_audit)
    raw_event_ids = set(raw_events["battery_id"].astype(str))
    final_event_ids = set(incident["battery_id"].astype(str))
    reductions = audit.loc[
        audit["battery_id"].astype(str).isin(raw_event_ids - final_event_ids),
        ["battery_id", "cohort_status", "exclusion_reason"],
    ].copy()
    reductions = reductions.rename(
        columns={
            "cohort_status": "final_status",
            "exclusion_reason": "reason_for_reduction",
        }
    )
    event_count = len(incident)
    censored_count = len(censored)
    ratio = (
        f"{event_count / censored_count:.3f}:1"
        if censored_count
        else "undefined (no censored batteries)"
    )
    median_followup = (
        float(eligible["observed_duration_from_entry"].median())
        if len(eligible)
        else np.nan
    )
    raw_count_note = (
        f"The supplied prior audit contains {len(raw_events)} selected raw "
        "events, matching the documented count of 14."
        if len(raw_events) == PREVIOUS_RAW_EVENT_COUNT
        else f"The supplied prior audit contains {len(raw_events)} selected "
        "raw events; the documented comparison count is 14."
    )
    reduction_count = PREVIOUS_RAW_EVENT_COUNT - event_count

    lines = [
        "# Survival cohort eligibility audit",
        "",
        "This is a read-only cohort audit. It does not modify production SOH "
        "calculations, health rules, dashboards, AWS code, or build an ML "
        "feature dataset or neural network.",
        "",
        "## Selected target and entry rule",
        "",
        f"- Endpoint: `{ENDPOINT_DEFINITION}`",
        f"- Validation: `{VALIDATION_RULE}`",
        "- Early causal baseline: mean of the first five observations that "
        "already passed the repository's health-quality rules.",
        "- Model entry: the original discharge-cycle number of the fifth "
        "plausible baseline observation. Follow-up must occur strictly after "
        "that cycle.",
        "- Timeline: all entry, event, censoring, and duration values use "
        "`original_discharge_cycle_number`; the renumbered health-table cycle "
        "index is not used.",
        "- Event validation: the candidate crossing and at least two of its "
        "next three usable observations must be at or below 80% of the early "
        "baseline.",
        "",
        "Experiment termination never creates an event. Software crashes, "
        "`no_eol_stated`, and documented 1.4 Ah or 1.6 Ah stopping rules only "
        "describe observation termination. A measured event is counted only "
        "when the selected relative endpoint independently validates.",
        "",
        "## Cohort totals",
        "",
        f"- Total batteries: **{len(audit)}**",
        f"- Final eligible cohort: **{len(eligible)}**",
        f"- Incident events: **{event_count}**",
        f"- Right-censored batteries: **{censored_count}**",
        f"- Event-to-censor ratio: **{ratio}**",
        f"- Median follow-up duration on the original cycle timeline: "
        f"**{median_followup:g} cycles**",
        "",
        _markdown_table(_status_counts(audit)),
        "",
        "## Counts by experiment group",
        "",
        _markdown_table(_breakdown(audit, "experiment_group")),
        "",
        "## Counts by termination type",
        "",
        _markdown_table(_breakdown(audit, "termination_type")),
        "",
        "## Eligible battery IDs",
        "",
        "Incident-event batteries:",
        "",
        _id_list(audit, "incident_event"),
        "",
        "Right-censored batteries:",
        "",
        _id_list(audit, "right_censored"),
        "",
        "## Reduction from the previous raw event audit",
        "",
        raw_count_note,
        "",
        f"The entry-aware, health-eligible cohort has {event_count} incident "
        f"events, a reduction of {reduction_count} from the previous raw "
        "count of 14. Every removed raw event is accounted for below:",
        "",
        _markdown_table(reductions),
        "",
        "The reduction is an eligibility reduction, not a reinterpretation "
        "of termination. Batteries removed for health quality cannot enter "
        "this cohort even if the earlier raw audit found a persistent "
        "measurement crossing. No software crash, `no_eol_stated` record, or "
        "documented absolute stopping threshold was promoted to an event.",
        "",
        "## Modeling sufficiency and recommendation",
        "",
        f"The remaining cohort has {len(eligible)} batteries and {event_count} "
        "events. That is realistically enough only for a small, transparent "
        "baseline survival analysis (for example Kaplan–Meier and a very "
        "low-dimensional or penalized baseline model) used as exploratory "
        "work. It is not enough for stable multivariable inference.",
        "",
        "It is **not realistically large enough for a PyTorch neural survival "
        "model**. Ten events cannot support the parameter count, validation "
        "split, or reliable generalization assessment expected for even a "
        "small neural model.",
        "",
        "Recommendation: continue with this endpoint as the first target for "
        "a transparent baseline survival model and label-sensitivity checks, "
        "but do not proceed to neural survival modeling without materially "
        "more independent batteries and events.",
        "",
        "## Field interpretation",
        "",
        "`observed_duration_from_entry` is event cycle minus model-entry "
        "cycle for incident events and last usable cycle minus model-entry "
        "cycle for censoring. `usable_cycles_before_event_or_censoring` counts "
        "usable at-risk observations strictly after entry through and "
        "including the event or final censoring observation.",
        "",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--discharge-path", type=Path, default=DISCHARGE_PATH)
    parser.add_argument(
        "--health-cycles-path", type=Path, default=HEALTH_CYCLES_PATH
    )
    parser.add_argument(
        "--health-quality-path", type=Path, default=HEALTH_QUALITY_PATH
    )
    parser.add_argument(
        "--eol-audit-path", type=Path, default=EOL_AUDIT_PATH
    )
    parser.add_argument("--metadata-path", type=Path, default=METADATA_PATH)
    parser.add_argument(
        "--audit-parquet-path", type=Path, default=AUDIT_PARQUET_PATH
    )
    parser.add_argument("--audit-csv-path", type=Path, default=AUDIT_CSV_PATH)
    parser.add_argument("--report-path", type=Path, default=REPORT_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    discharge_cycles = pd.read_parquet(args.discharge_path)
    health_cycles = pd.read_parquet(args.health_cycles_path)
    health_quality = pd.read_parquet(args.health_quality_path)
    eol_audit = pd.read_parquet(args.eol_audit_path)
    metadata = pd.read_csv(args.metadata_path)
    validate_inputs(
        discharge_cycles,
        health_cycles,
        health_quality,
        eol_audit,
        metadata,
    )
    audit = build_survival_cohort_audit(
        health_cycles,
        health_quality,
        metadata,
    )
    args.audit_parquet_path.parent.mkdir(parents=True, exist_ok=True)
    audit.to_parquet(args.audit_parquet_path, index=False)
    audit.to_csv(args.audit_csv_path, index=False)
    write_report(audit, eol_audit, args.report_path)

    print(_status_counts(audit).to_string(index=False))
    print(f"\nWrote {len(audit)} rows to {args.audit_parquet_path}")
    print(f"Wrote {len(audit)} rows to {args.audit_csv_path}")
    print(f"Wrote report to {args.report_path}")


if __name__ == "__main__":
    main()
