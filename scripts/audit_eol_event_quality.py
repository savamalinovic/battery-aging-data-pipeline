from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.transforms.build_discharge_cycles_health import (
    MAX_ABS_CAPACITY_JUMP_AH,
    MAX_CAPACITY_AH,
    MIN_CAPACITY_AH,
)
from pipeline.ml.survival_cycle_eligibility import (
    RAW_EVENT_QUALITY_AUDIT_POLICY,
)


DISCHARGE_PATH = PROJECT_ROOT / "data/cleaned/discharge_cycles.parquet"
HEALTH_QUALITY_PATH = (
    PROJECT_ROOT / "data/quality/health_quality_summary.parquet"
)
METADATA_PATH = PROJECT_ROOT / "configs/battery_experiment_metadata.csv"
AUDIT_PATH = PROJECT_ROOT / "data/quality/eol_event_quality_audit.parquet"
CANDIDATES_PATH = (
    PROJECT_ROOT / "data/quality/eol_event_quality_candidates.parquet"
)
REPORT_PATH = PROJECT_ROOT / "docs/eol_event_quality_audit.md"
PLOT_DIR = PROJECT_ROOT / "docs/images/eol_event_audit"

BASELINE_CYCLE_COUNT = 5
SUBSTANTIAL_DISAGREEMENT_CYCLES = 10
RULES = (
    "rule_single_crossing",
    "rule_two_of_next_three",
    "rule_three_consecutive",
    "rule_rolling_median_3",
)


@dataclass(frozen=True)
class Endpoint:
    name: str
    fixed_threshold: float | None = None
    baseline_fraction: float | None = None

    def threshold(self, baseline: float | None) -> float | None:
        if self.fixed_threshold is not None:
            return self.fixed_threshold
        if baseline is None or not np.isfinite(baseline):
            return None
        return float(baseline * self.baseline_fraction)


ENDPOINTS = (
    Endpoint("fixed_capacity_le_1_4_ah", fixed_threshold=1.4),
    Endpoint("fixed_capacity_le_1_6_ah", fixed_threshold=1.6),
    Endpoint("relative_capacity_le_70pct_early_baseline", baseline_fraction=0.70),
    Endpoint("relative_capacity_le_80pct_early_baseline", baseline_fraction=0.80),
)

BAD_FLAG_COLUMNS = (
    "bad_is_valid",
    "bad_capacity_missing_or_nonfinite",
    "bad_capacity_non_positive",
    "bad_capacity_too_low",
    "bad_capacity_too_high",
    "bad_capacity_jump",
    "bad_duration",
)

# This named policy intentionally operates over raw anomaly-sensitive
# candidates. It is an independent sensitivity audit, not the authoritative
# health-filtered ML target timeline.
EVENT_QUALITY_AUDIT_POLICY = RAW_EVENT_QUALITY_AUDIT_POLICY


def _as_bool(series: pd.Series) -> pd.Series:
    return series.fillna(False).astype(bool)


def add_bad_cycle_flags(
    cycles: pd.DataFrame,
    min_capacity_ah: float = MIN_CAPACITY_AH,
    max_capacity_ah: float = MAX_CAPACITY_AH,
    max_abs_capacity_jump_ah: float = MAX_ABS_CAPACITY_JUMP_AH,
) -> pd.DataFrame:
    """Reconstruct the repository's existing per-cycle health bad flags."""
    df = cycles.sort_values(
        ["battery_id", "discharge_cycle_number"]
    ).copy()
    capacity = pd.to_numeric(df["capacity_ah"], errors="coerce")
    duration = pd.to_numeric(df["duration_seconds"], errors="coerce")
    previous = capacity.groupby(df["battery_id"]).shift(1)

    df["raw_previous_capacity_ah"] = previous
    df["raw_capacity_change_from_previous_ah"] = capacity - previous
    df["bad_is_valid"] = ~_as_bool(df["is_valid"])
    df["bad_capacity_missing_or_nonfinite"] = ~np.isfinite(capacity)
    df["bad_capacity_non_positive"] = capacity <= 0
    df["bad_capacity_too_low"] = capacity < min_capacity_ah
    df["bad_capacity_too_high"] = capacity > max_capacity_ah
    df["bad_capacity_jump"] = (
        df["raw_capacity_change_from_previous_ah"].abs()
        > max_abs_capacity_jump_ah
    )
    df["bad_duration"] = (~np.isfinite(duration)) | (duration <= 0)
    df["excluded_by_bad_cycle_flags"] = df[list(BAD_FLAG_COLUMNS)].any(axis=1)
    df["is_usable_observation"] = ~df["excluded_by_bad_cycle_flags"]
    return df


def plausible_baseline(
    cycles: pd.DataFrame,
    min_capacity_ah: float = MIN_CAPACITY_AH,
    max_capacity_ah: float = MAX_CAPACITY_AH,
    count: int = BASELINE_CYCLE_COUNT,
) -> float | None:
    """Mean of the first `count` plausible discharge cycles."""
    capacity = pd.to_numeric(cycles["capacity_ah"], errors="coerce")
    duration = pd.to_numeric(cycles["duration_seconds"], errors="coerce")
    plausible = (
        np.isfinite(capacity)
        & (capacity > 0)
        & capacity.between(min_capacity_ah, max_capacity_ah, inclusive="both")
        & np.isfinite(duration)
        & (duration > 0)
        & _as_bool(cycles["is_valid"])
    )
    values = capacity.loc[plausible].head(count)
    if len(values) < count:
        return None
    return float(values.mean())


def event_position(
    capacities: Iterable[float],
    threshold: float,
    rule: str,
) -> int | None:
    """Return the zero-based event position in an already-usable series."""
    values = np.asarray(list(capacities), dtype=float)
    if len(values) == 0 or not np.isfinite(threshold):
        return None

    below = values <= threshold
    if rule == "rule_single_crossing":
        matches = np.flatnonzero(below)
    elif rule == "rule_two_of_next_three":
        matches = np.asarray(
            [
                i
                for i in range(len(values))
                if below[i] and below[i + 1 : i + 4].sum() >= 2
            ],
            dtype=int,
        )
    elif rule == "rule_three_consecutive":
        matches = np.asarray(
            [
                i
                for i in range(max(0, len(values) - 2))
                if below[i : i + 3].all()
            ],
            dtype=int,
        )
    elif rule == "rule_rolling_median_3":
        matches = np.asarray(
            [
                i
                for i in range(2, len(values))
                if float(np.median(values[i - 2 : i + 1])) <= threshold
            ],
            dtype=int,
        )
    else:
        raise ValueError(f"Unknown event-validation rule: {rule}")
    return int(matches[0]) if len(matches) else None


def detect_events(
    usable_cycles: pd.DataFrame,
    threshold: float,
) -> dict[str, pd.Series | None]:
    ordered = usable_cycles.sort_values("discharge_cycle_number").reset_index(
        drop=True
    )
    capacities = ordered["capacity_ah"].to_numpy(dtype=float)
    result: dict[str, pd.Series | None] = {}
    for rule in RULES:
        position = event_position(capacities, threshold, rule)
        result[rule] = None if position is None else ordered.iloc[position]
    return result


def _value(row: pd.Series, name: str) -> Any:
    return row[name] if name in row.index else None


def _neighbor_values(
    ordered: pd.DataFrame, position: int, before: int, after: int
) -> dict[str, float | None]:
    result: dict[str, float | None] = {}
    for offset in range(1, before + 1):
        index = position - offset
        result[f"previous_capacity_{offset}_ah"] = (
            float(ordered.iloc[index]["capacity_ah"]) if index >= 0 else None
        )
    for offset in range(1, after + 1):
        index = position + offset
        result[f"next_capacity_{offset}_ah"] = (
            float(ordered.iloc[index]["capacity_ah"])
            if index < len(ordered)
            else None
        )
    return result


def build_candidate_rows(
    battery_cycles: pd.DataFrame,
    metadata: pd.Series,
    endpoint: Endpoint,
    threshold: float,
    baseline: float | None,
) -> list[dict[str, Any]]:
    ordered = battery_cycles.sort_values(
        "discharge_cycle_number"
    ).reset_index(drop=True)
    usable = ordered.loc[ordered["is_usable_observation"]].reset_index(drop=True)
    usable_cycle_numbers = set(usable["discharge_cycle_number"].astype(int))
    event_rows = detect_events(usable, threshold)
    event_cycle_by_rule = {
        rule: (
            None
            if row is None
            else int(row["discharge_cycle_number"])
        )
        for rule, row in event_rows.items()
    }

    rows: list[dict[str, Any]] = []
    capacity = pd.to_numeric(ordered["capacity_ah"], errors="coerce")
    raw_below = np.isfinite(capacity) & (capacity <= threshold)
    for position in np.flatnonzero(raw_below):
        candidate = ordered.iloc[int(position)]
        cycle_number = int(candidate["discharge_cycle_number"])
        usable_position_matches = np.flatnonzero(
            usable["discharge_cycle_number"].to_numpy() == cycle_number
        )
        is_usable = cycle_number in usable_cycle_numbers
        if is_usable:
            usable_position = int(usable_position_matches[0])
            next_usable = usable.iloc[usable_position + 1 :]
            next_three = next_usable.head(3)["capacity_ah"]
            next_five = next_usable.head(5)["capacity_ah"]
            after = next_usable["capacity_ah"]
            max_rebound = (
                max(0.0, float(after.max() - threshold))
                if len(after)
                else 0.0
            )
            usable_after = len(next_usable)
            final_usable = usable_after == 0
        else:
            next_three = pd.Series(dtype=float)
            next_five = pd.Series(dtype=float)
            max_rebound = None
            usable_after = None
            final_usable = False

        previous_capacity = (
            capacity.iloc[position - 1] if position > 0 else np.nan
        )
        bad_flags = [
            name for name in BAD_FLAG_COLUMNS if bool(candidate[name])
        ]
        row: dict[str, Any] = {
            "battery_id": candidate["battery_id"],
            "experiment_group": metadata["experiment_group"],
            "termination_type": metadata["termination_type"],
            "endpoint_definition": endpoint.name,
            "threshold_capacity_ah": threshold,
            "early_causal_baseline_ah": baseline,
            "candidate_crossing_cycle": cycle_number,
            "candidate_capacity_ah": float(candidate["capacity_ah"]),
            "is_downward_crossing": (
                position == 0
                or not np.isfinite(previous_capacity)
                or previous_capacity > threshold
            ),
            "eligible_event_candidate": is_usable,
            "number_next_3_valid_below_threshold": int(
                (next_three <= threshold).sum()
            ),
            "number_next_5_valid_below_threshold": int(
                (next_five <= threshold).sum()
            ),
            "maximum_rebound_above_threshold_ah": max_rebound,
            "capacity_change_from_previous_cycle_ah": _value(
                candidate, "capacity_change_from_previous_ah"
            ),
            "duration_seconds": candidate["duration_seconds"],
            "voltage_drop": candidate["voltage_drop"],
            "end_voltage": candidate["end_voltage"],
            "avg_temperature": candidate["avg_temperature"],
            "max_temperature": candidate["max_temperature"],
            "cutoff_voltage_v": metadata["cutoff_voltage_v"],
            "is_valid": candidate["is_valid"],
            "bad_cycle_flags": ",".join(bad_flags) if bad_flags else None,
            "excluded_by_bad_cycle_flags": candidate[
                "excluded_by_bad_cycle_flags"
            ],
            "is_final_usable_cycle": final_usable,
            "usable_observations_after_crossing": usable_after,
        }
        for flag in BAD_FLAG_COLUMNS:
            row[flag] = bool(candidate[flag])
        row.update(_neighbor_values(ordered, int(position), 3, 5))
        for rule in RULES:
            row[rule] = event_cycle_by_rule[rule] == cycle_number
        rows.append(row)
    return rows


def _isolated_crossing_count(
    usable: pd.DataFrame, threshold: float
) -> int:
    values = usable["capacity_ah"].to_numpy(dtype=float)
    below = values <= threshold
    count = 0
    for i in np.flatnonzero(below):
        if i > 0 and below[i - 1]:
            continue
        following = below[i + 1 : i + 4]
        if following.sum() < 2:
            count += 1
    return count


def build_audit(
    cycles: pd.DataFrame,
    health_quality: pd.DataFrame,
    metadata: pd.DataFrame,
    min_capacity_ah: float = MIN_CAPACITY_AH,
    max_capacity_ah: float = MAX_CAPACITY_AH,
    max_abs_capacity_jump_ah: float = MAX_ABS_CAPACITY_JUMP_AH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    flagged = add_bad_cycle_flags(
        cycles,
        min_capacity_ah=min_capacity_ah,
        max_capacity_ah=max_capacity_ah,
        max_abs_capacity_jump_ah=max_abs_capacity_jump_ah,
    )
    meta = metadata.set_index("battery_id", drop=False)
    quality = health_quality.set_index("battery_id", drop=False)
    audit_rows: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []

    for battery_id, battery_cycles in flagged.groupby(
        "battery_id", sort=True
    ):
        if battery_id not in meta.index:
            raise ValueError(f"Missing experiment metadata for {battery_id}")
        metadata_row = meta.loc[battery_id]
        baseline = plausible_baseline(
            battery_cycles, min_capacity_ah, max_capacity_ah
        )
        usable = battery_cycles.loc[
            battery_cycles["is_usable_observation"]
        ].sort_values("discharge_cycle_number").reset_index(drop=True)

        for endpoint in ENDPOINTS:
            threshold = endpoint.threshold(baseline)
            events = (
                {rule: None for rule in RULES}
                if threshold is None
                else detect_events(usable, threshold)
            )
            if threshold is not None:
                candidate_rows.extend(
                    build_candidate_rows(
                        battery_cycles,
                        metadata_row,
                        endpoint,
                        threshold,
                        baseline,
                    )
                )
            first_below = bool(
                threshold is not None
                and len(usable)
                and float(usable.iloc[0]["capacity_ah"]) <= threshold
            )
            isolated_count = (
                0
                if threshold is None
                else _isolated_crossing_count(usable, threshold)
            )
            for rule, event in events.items():
                observed = event is not None
                event_cycle = (
                    int(event["discharge_cycle_number"]) if observed else None
                )
                event_capacity = (
                    float(event["capacity_ah"]) if observed else None
                )
                pre_event_count = (
                    int(
                        (
                            usable["discharge_cycle_number"] < event_cycle
                        ).sum()
                    )
                    if observed
                    else None
                )
                stated_stop = metadata_row.get("stated_stop_capacity_ah")
                audit_rows.append(
                    {
                        "battery_id": battery_id,
                        "experiment_group": metadata_row["experiment_group"],
                        "termination_type": metadata_row["termination_type"],
                        "stated_stop_capacity_ah": stated_stop,
                        "endpoint_definition": endpoint.name,
                        "threshold_capacity_ah": threshold,
                        "early_causal_baseline_ah": baseline,
                        "validation_rule": rule,
                        "event_observed": observed,
                        "event_cycle": event_cycle,
                        "event_capacity_ah": event_capacity,
                        "censored": not observed,
                        "censoring_mechanism": (
                            None
                            if observed
                            else metadata_row["termination_type"]
                        ),
                        "first_plausible_cycle_below_threshold": first_below,
                        "isolated_crossings_rejected": (
                            0
                            if rule == "rule_single_crossing"
                            else isolated_count
                        ),
                        "pre_event_usable_cycles": pre_event_count,
                        "usable_cycle_count": int(len(usable)),
                        "documented_stop_minus_event_capacity_ah": (
                            float(stated_stop - event_capacity)
                            if observed
                            and pd.notna(stated_stop)
                            and event_capacity is not None
                            else None
                        ),
                        "plausible_discharge_cycles": (
                            quality.loc[battery_id][
                                "plausible_discharge_cycles"
                            ]
                            if battery_id in quality.index
                            else None
                        ),
                        "health_usable_for_analytics": (
                            quality.loc[battery_id][
                                "usable_for_health_analytics"
                            ]
                            if battery_id in quality.index
                            else None
                        ),
                    }
                )

    return pd.DataFrame(audit_rows), pd.DataFrame(candidate_rows)


def summarize_rules(audit: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (endpoint, rule), group in audit.groupby(
        ["endpoint_definition", "validation_rule"], sort=False
    ):
        events = group.loc[group["event_observed"]]
        rows.append(
            {
                "endpoint_definition": endpoint,
                "validation_rule": rule,
                "observed_events": int(group["event_observed"].sum()),
                "censored_batteries": int(group["censored"].sum()),
                "first_plausible_below": int(
                    group["first_plausible_cycle_below_threshold"].sum()
                ),
                "isolated_crossings_rejected": int(
                    group["isolated_crossings_rejected"].sum()
                ),
                "median_pre_event_usable_cycles": (
                    float(events["pre_event_usable_cycles"].median())
                    if len(events)
                    else None
                ),
            }
        )
    return pd.DataFrame(rows)


def _counts_table(
    group: pd.DataFrame, column: str
) -> str:
    table = (
        group.loc[group["event_observed"]]
        .groupby(column)
        .size()
        .rename("events")
        .reset_index()
    )
    return _markdown_table(table) if len(table) else "_No events._"


def _markdown_table(frame: pd.DataFrame) -> str:
    """Render a compact Markdown table without optional dependencies."""
    if frame.empty:
        return "_No rows._"

    def display(value: Any) -> str:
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
        lines.append("| " + " | ".join(display(value) for value in values) + " |")
    return "\n".join(lines)


def _status_change_table(audit: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, str]] = []
    for endpoint, group in audit.groupby("endpoint_definition", sort=False):
        pivot = group.pivot(
            index="battery_id",
            columns="validation_rule",
            values="event_observed",
        )
        for battery_id, values in pivot.iterrows():
            if values.nunique() > 1:
                observed = [rule for rule in RULES if bool(values[rule])]
                rows.append(
                    {
                        "endpoint_definition": endpoint,
                        "battery_id": battery_id,
                        "rules_observing_event": ", ".join(observed),
                    }
                )
    return pd.DataFrame(rows)


def write_report(
    audit: pd.DataFrame,
    candidates: pd.DataFrame,
    output_path: Path = REPORT_PATH,
) -> None:
    summary = summarize_rules(audit)
    status_changes = _status_change_table(audit)
    status_pivot = audit.pivot(
        index=["battery_id", "endpoint_definition"],
        columns="validation_rule",
        values=["event_observed", "event_cycle"],
    )
    observed = status_pivot["event_observed"].fillna(False).astype(bool)
    event_cycles = status_pivot["event_cycle"]
    rejected_by_two = int(
        (
            observed["rule_single_crossing"]
            & ~observed["rule_two_of_next_three"]
        ).sum()
    )
    two_three_status_differences = int(
        (
            observed["rule_two_of_next_three"]
            != observed["rule_three_consecutive"]
        ).sum()
    )
    both_persistent = (
        observed["rule_two_of_next_three"]
        & observed["rule_three_consecutive"]
    )
    two_rule_leads = (
        event_cycles.loc[both_persistent, "rule_three_consecutive"]
        - event_cycles.loc[both_persistent, "rule_two_of_next_three"]
    )
    earlier_two_count = int((two_rule_leads > 0).sum())
    maximum_two_lead = (
        int(two_rule_leads.max()) if len(two_rule_leads) else 0
    )
    excluded_candidates = int(
        candidates["excluded_by_bad_cycle_flags"].sum()
    ) if len(candidates) else 0
    lines = [
        "# EOL event-quality audit",
        "",
        "This is a read-only label-quality audit. It does not change the "
        "production pipeline, SOH calculation, health filtering, or ML code.",
        "",
        "## Method",
        "",
        "The early causal baseline is the mean of the first five discharge "
        "cycles that have finite positive capacity within the configured "
        f"{MIN_CAPACITY_AH:g}–{MAX_CAPACITY_AH:g} Ah audit bounds, positive "
        "duration, and `is_valid == True`. The full-trajectory maximum is "
        "never used. Existing health bad-cycle rules are reconstructed from "
        "the cleaned table; flagged observations remain visible in the "
        "candidate evidence output but cannot create or confirm an event.",
        "",
        f"The candidate table contains {len(candidates):,} raw below-threshold "
        f"observations; {excluded_candidates:,} are explicitly ineligible "
        "because of bad-cycle flags.",
        "",
        "## Endpoint/rule summary",
        "",
        _markdown_table(summary),
        "",
        "## Event counts by experiment group and termination type",
        "",
    ]
    for (endpoint, rule), group in audit.groupby(
        ["endpoint_definition", "validation_rule"], sort=False
    ):
        lines.extend(
            [
                f"### `{endpoint}` — `{rule}`",
                "",
                "By experiment group:",
                "",
                _counts_table(group, "experiment_group"),
                "",
                "By termination type:",
                "",
                _counts_table(group, "termination_type"),
                "",
            ]
        )
    lines.extend(
        [
            "## Batteries whose status changes between rules",
            "",
            (
                _markdown_table(status_changes)
                if len(status_changes)
                else "_No event-status changes._"
            ),
            "",
            "## Interpretation",
            "",
            f"`rule_two_of_next_three` rejected {rejected_by_two} "
            "battery/endpoint events accepted by the single-crossing rule. "
            "It had "
            f"{two_three_status_differences} status differences from "
            "`rule_three_consecutive`, but dated the event earlier in "
            f"{earlier_two_count} shared events (by at most "
            f"{maximum_two_lead} usable cycles). It is therefore the default "
            "audit recommendation: it rejects unconfirmed one-cycle lows "
            "while allowing one noisy rebound or missing/flagged raw cycle. "
            "`rule_three_consecutive` is stricter, while the trailing median "
            "rule detects a smoothed crossing. Software crashes "
            "remain censoring mechanisms; they never create an event by "
            "documentation alone. A crash-terminated battery is only counted "
            "as observed when its usable measurements independently satisfy "
            "the selected rule before observation ends.",
            "",
        ]
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")


def _batteries_to_plot(
    audit: pd.DataFrame, candidates: pd.DataFrame
) -> set[str]:
    selected = set(
        audit.loc[
            audit["termination_type"].eq("software_crash")
            | audit["first_plausible_cycle_below_threshold"],
            "battery_id",
        ]
    )
    if len(candidates):
        isolated = candidates.loc[
            candidates["eligible_event_candidate"]
            & candidates["is_downward_crossing"]
            & (
                candidates["number_next_3_valid_below_threshold"] < 2
            ),
            "battery_id",
        ]
        selected.update(isolated)

    single = audit.loc[
        audit["validation_rule"].eq("rule_single_crossing")
    ].pivot(
        index="battery_id",
        columns="endpoint_definition",
        values="event_cycle",
    )
    for percentage in ("70", "80"):
        fixed = f"fixed_capacity_le_1_{4 if percentage == '70' else 6}_ah"
        relative = (
            f"relative_capacity_le_{percentage}pct_early_baseline"
        )
        for battery_id, row in single.iterrows():
            a, b = row.get(fixed), row.get(relative)
            if (pd.isna(a) != pd.isna(b)) or (
                pd.notna(a)
                and pd.notna(b)
                and abs(float(a) - float(b))
                >= SUBSTANTIAL_DISAGREEMENT_CYCLES
            ):
                selected.add(str(battery_id))
    return selected


def create_plots(
    cycles: pd.DataFrame,
    audit: pd.DataFrame,
    candidates: pd.DataFrame,
    plot_dir: Path = PLOT_DIR,
) -> list[Path]:
    plot_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []
    selected = _batteries_to_plot(audit, candidates)
    colors = {
        "fixed_capacity_le_1_4_ah": "#c0392b",
        "fixed_capacity_le_1_6_ah": "#e67e22",
        "relative_capacity_le_70pct_early_baseline": "#8e44ad",
        "relative_capacity_le_80pct_early_baseline": "#2980b9",
    }
    for battery_id in sorted(selected):
        battery = cycles.loc[cycles["battery_id"].eq(battery_id)].sort_values(
            "discharge_cycle_number"
        )
        battery_audit = audit.loc[audit["battery_id"].eq(battery_id)]
        if battery.empty:
            continue
        fig, ax = plt.subplots(figsize=(11, 5.5))
        ax.plot(
            battery["discharge_cycle_number"],
            battery["capacity_ah"],
            color="#34495e",
            linewidth=1.2,
            marker=".",
            markersize=3,
            label="raw capacity",
        )
        ax.axhline(1.4, color=colors["fixed_capacity_le_1_4_ah"], ls="--", lw=1)
        ax.axhline(1.6, color=colors["fixed_capacity_le_1_6_ah"], ls="--", lw=1)
        relative_rows = battery_audit.loc[
            battery_audit["endpoint_definition"].str.startswith("relative")
        ]
        for endpoint, group in relative_rows.groupby("endpoint_definition"):
            threshold = group["threshold_capacity_ah"].dropna()
            if len(threshold):
                ax.axhline(
                    threshold.iloc[0],
                    color=colors[endpoint],
                    ls=":",
                    lw=1,
                    label=endpoint.replace("_", " "),
                )
        battery_candidates = candidates.loc[
            candidates["battery_id"].eq(battery_id)
            & candidates["is_downward_crossing"]
        ]
        ax.scatter(
            battery_candidates["candidate_crossing_cycle"],
            battery_candidates["candidate_capacity_ah"],
            facecolors="none",
            edgecolors="#7f8c8d",
            s=45,
            label="candidate crossing",
            zorder=4,
        )
        for rule, marker in (
            ("rule_two_of_next_three", "^"),
            ("rule_three_consecutive", "s"),
            ("rule_rolling_median_3", "D"),
        ):
            events = battery_audit.loc[
                battery_audit["validation_rule"].eq(rule)
                & battery_audit["event_observed"]
            ]
            ax.scatter(
                events["event_cycle"],
                events["event_capacity_ah"],
                marker=marker,
                s=42,
                label=rule.replace("rule_", ""),
                zorder=5,
            )
        ax.set(
            title=f"{battery_id}: EOL event-quality audit",
            xlabel="Discharge cycle number",
            ylabel="Capacity (Ah)",
        )
        ax.grid(alpha=0.2)
        handles, labels = ax.get_legend_handles_labels()
        unique = dict(zip(labels, handles))
        ax.legend(unique.values(), unique.keys(), fontsize=7, ncol=2)
        fig.tight_layout()
        output = plot_dir / f"{battery_id}.png"
        fig.savefig(output, dpi=150)
        plt.close(fig)
        created.append(output)
    return created


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--discharge-path", type=Path, default=DISCHARGE_PATH)
    parser.add_argument(
        "--health-quality-path", type=Path, default=HEALTH_QUALITY_PATH
    )
    parser.add_argument("--metadata-path", type=Path, default=METADATA_PATH)
    parser.add_argument("--audit-path", type=Path, default=AUDIT_PATH)
    parser.add_argument("--candidates-path", type=Path, default=CANDIDATES_PATH)
    parser.add_argument("--report-path", type=Path, default=REPORT_PATH)
    parser.add_argument("--plot-dir", type=Path, default=PLOT_DIR)
    parser.add_argument(
        "--min-capacity-ah", type=float, default=MIN_CAPACITY_AH
    )
    parser.add_argument(
        "--max-capacity-ah", type=float, default=MAX_CAPACITY_AH
    )
    parser.add_argument(
        "--max-abs-capacity-jump-ah",
        type=float,
        default=MAX_ABS_CAPACITY_JUMP_AH,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cycles = pd.read_parquet(args.discharge_path)
    health_quality = pd.read_parquet(args.health_quality_path)
    metadata = pd.read_csv(args.metadata_path)
    audit, candidates = build_audit(
        cycles,
        health_quality,
        metadata,
        min_capacity_ah=args.min_capacity_ah,
        max_capacity_ah=args.max_capacity_ah,
        max_abs_capacity_jump_ah=args.max_abs_capacity_jump_ah,
    )
    args.audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit.to_parquet(args.audit_path, index=False)
    candidates.to_parquet(args.candidates_path, index=False)
    write_report(audit, candidates, args.report_path)
    plots = create_plots(cycles, audit, candidates, args.plot_dir)
    print(summarize_rules(audit).to_string(index=False))
    print(f"\nWrote {len(audit):,} audit rows to {args.audit_path}")
    print(f"Wrote {len(candidates):,} candidate rows to {args.candidates_path}")
    print(f"Wrote report to {args.report_path}")
    print(f"Wrote {len(plots)} plots to {args.plot_dir}")


if __name__ == "__main__":
    main()
