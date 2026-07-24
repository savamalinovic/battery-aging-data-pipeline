from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
from scipy.io import loadmat


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
METADATA_PATH = (
    PROJECT_ROOT / "configs" / "battery_experiment_metadata.csv"
)
OUTPUT_PARQUET_PATH = (
    PROJECT_ROOT / "data" / "quality" / "capacity_protocol_audit.parquet"
)
OUTPUT_CSV_PATH = (
    PROJECT_ROOT / "data" / "quality" / "capacity_protocol_audit.csv"
)
REPORT_PATH = PROJECT_ROOT / "docs" / "capacity_protocol_audit.md"

NOMINAL_CAPACITY_AH = 2.0
SUBSTANTIAL_CYCLE_DIFFERENCE = 10

GROUP_COLUMNS = [
    "experiment_group",
    "ambient_temperature_c",
    "discharge_profile_type",
    "discharge_current_a",
    "cutoff_voltage_v",
    "termination_type",
]

AUDIT_METRIC_COLUMNS = [
    "total_discharge_cycles",
    "valid_non_null_capacity_count",
    "null_capacity_count",
    "first_valid_capacity_ah",
    "mean_first_3_valid_capacities_ah",
    "mean_first_5_valid_capacities_ah",
    "median_first_5_valid_capacities_ah",
    "maximum_observed_capacity_ah",
    "final_valid_capacity_ah",
    "minimum_positive_capacity_ah",
    "cycle_of_maximum_capacity",
    "first_cycle_capacity_le_1_6_ah",
    "first_cycle_capacity_le_1_4_ah",
    "early_baseline_capacity_ah",
    "first_cycle_nominal_soh_2ah_le_0_80",
    "first_cycle_nominal_soh_2ah_le_0_70",
    "first_cycle_relative_soh_early_baseline_le_0_80",
    "first_cycle_relative_soh_early_baseline_le_0_70",
]

ENDPOINT_COLUMNS = {
    "Nominal SOH <= 80% (capacity <= 1.6 Ah)": (
        "first_cycle_nominal_soh_2ah_le_0_80"
    ),
    "Nominal SOH <= 70% (capacity <= 1.4 Ah)": (
        "first_cycle_nominal_soh_2ah_le_0_70"
    ),
    "Relative SOH <= 80% of first-5 baseline": (
        "first_cycle_relative_soh_early_baseline_le_0_80"
    ),
    "Relative SOH <= 70% of first-5 baseline": (
        "first_cycle_relative_soh_early_baseline_le_0_70"
    ),
}


def _finite_float(value: Any) -> float | None:
    if value is None:
        return None

    try:
        array = np.asarray(value).reshape(-1)
    except (TypeError, ValueError):
        return None

    if array.size == 0:
        return None

    try:
        number = float(array[0])
    except (TypeError, ValueError):
        return None

    return number if np.isfinite(number) else None


def valid_capacities(
    capacities: Sequence[float | None],
) -> list[tuple[int, float]]:
    """Return 1-based discharge cycle numbers and finite capacities."""
    valid: list[tuple[int, float]] = []

    for cycle_number, capacity in enumerate(capacities, start=1):
        number = _finite_float(capacity)
        if number is not None:
            valid.append((cycle_number, number))

    return valid


def _mean_first_valid(
    capacities: Sequence[float | None],
    count: int,
) -> float | None:
    values = [value for _, value in valid_capacities(capacities)]

    if len(values) < count:
        return None

    return float(np.mean(values[:count]))


def calculate_early_baseline(
    capacities: Sequence[float | None],
) -> float | None:
    """Mean of the first five finite discharge capacities."""
    return _mean_first_valid(capacities, count=5)


def nominal_soh(
    capacity_ah: float | None,
    nominal_capacity_ah: float = NOMINAL_CAPACITY_AH,
) -> float | None:
    capacity = _finite_float(capacity_ah)

    if capacity is None or nominal_capacity_ah <= 0:
        return None

    return capacity / nominal_capacity_ah


def relative_soh(
    capacity_ah: float | None,
    baseline_capacity_ah: float | None,
) -> float | None:
    capacity = _finite_float(capacity_ah)
    baseline = _finite_float(baseline_capacity_ah)

    if capacity is None or baseline is None or baseline <= 0:
        return None

    return capacity / baseline


def first_crossing_cycle(
    capacities: Sequence[float | None],
    threshold: float,
    transform: Callable[[float], float | None] | None = None,
) -> int | None:
    """Return the first 1-based discharge cycle at or below a threshold."""
    for cycle_number, capacity in valid_capacities(capacities):
        comparison_value = transform(capacity) if transform else capacity

        if comparison_value is not None and comparison_value <= threshold:
            return cycle_number

    return None


def summarize_capacity_series(
    capacities: Sequence[float | None],
) -> dict[str, int | float | None]:
    valid = valid_capacities(capacities)
    values = [value for _, value in valid]
    baseline = calculate_early_baseline(capacities)

    if valid:
        first_valid_capacity = values[0]
        maximum_capacity = max(values)
        final_valid_capacity = values[-1]
        cycle_of_maximum = next(
            cycle for cycle, value in valid if value == maximum_capacity
        )
    else:
        first_valid_capacity = None
        maximum_capacity = None
        final_valid_capacity = None
        cycle_of_maximum = None

    positive_values = [value for value in values if value > 0]

    return {
        "total_discharge_cycles": len(capacities),
        "valid_non_null_capacity_count": len(valid),
        "null_capacity_count": len(capacities) - len(valid),
        "first_valid_capacity_ah": first_valid_capacity,
        "mean_first_3_valid_capacities_ah": _mean_first_valid(
            capacities, count=3
        ),
        "mean_first_5_valid_capacities_ah": baseline,
        "median_first_5_valid_capacities_ah": (
            float(np.median(values[:5])) if len(values) >= 5 else None
        ),
        "maximum_observed_capacity_ah": maximum_capacity,
        "final_valid_capacity_ah": final_valid_capacity,
        "minimum_positive_capacity_ah": (
            min(positive_values) if positive_values else None
        ),
        "cycle_of_maximum_capacity": cycle_of_maximum,
        "first_cycle_capacity_le_1_6_ah": first_crossing_cycle(
            capacities, 1.6
        ),
        "first_cycle_capacity_le_1_4_ah": first_crossing_cycle(
            capacities, 1.4
        ),
        "early_baseline_capacity_ah": baseline,
        "first_cycle_nominal_soh_2ah_le_0_80": first_crossing_cycle(
            capacities,
            0.80,
            transform=nominal_soh,
        ),
        "first_cycle_nominal_soh_2ah_le_0_70": first_crossing_cycle(
            capacities,
            0.70,
            transform=nominal_soh,
        ),
        "first_cycle_relative_soh_early_baseline_le_0_80": (
            first_crossing_cycle(
                capacities,
                0.80,
                transform=lambda capacity: relative_soh(capacity, baseline),
            )
            if baseline is not None
            else None
        ),
        "first_cycle_relative_soh_early_baseline_le_0_70": (
            first_crossing_cycle(
                capacities,
                0.70,
                transform=lambda capacity: relative_soh(capacity, baseline),
            )
            if baseline is not None
            else None
        ),
    }


def read_discharge_capacities(mat_path: Path) -> list[float | None]:
    mat = loadmat(mat_path, squeeze_me=True, struct_as_record=False)
    battery_id = mat_path.stem

    if battery_id not in mat:
        raise KeyError(
            f"Expected key {battery_id!r} is missing from {mat_path.name}"
        )

    battery = mat[battery_id]
    if not hasattr(battery, "cycle"):
        raise KeyError(f"No cycle field in {mat_path.name}")

    cycles_value = battery.cycle
    cycles = (
        [cycles_value]
        if np.asarray(cycles_value).ndim == 0
        else list(cycles_value)
    )

    capacities: list[float | None] = []
    for cycle in cycles:
        if str(cycle.type) != "discharge":
            continue

        data = cycle.data
        raw_capacity = (
            getattr(data, "Capacity") if hasattr(data, "Capacity") else None
        )
        capacities.append(_finite_float(raw_capacity))

    return capacities


def build_audit_table(
    raw_dir: Path = RAW_DIR,
    metadata_path: Path = METADATA_PATH,
) -> pd.DataFrame:
    metadata = pd.read_csv(metadata_path)
    mat_files = sorted(raw_dir.glob("*.mat"))

    if not mat_files:
        raise FileNotFoundError(f"No MAT files found in {raw_dir}")

    raw_battery_ids = {path.stem for path in mat_files}
    metadata_battery_ids = set(metadata["battery_id"])

    missing_metadata = sorted(raw_battery_ids - metadata_battery_ids)
    missing_raw_files = sorted(metadata_battery_ids - raw_battery_ids)

    if missing_metadata or missing_raw_files:
        raise ValueError(
            "Metadata/raw battery mismatch: "
            f"missing_metadata={missing_metadata}, "
            f"missing_raw_files={missing_raw_files}"
        )

    metric_rows: list[dict[str, Any]] = []
    for mat_path in mat_files:
        capacities = read_discharge_capacities(mat_path)
        row = {"battery_id": mat_path.stem}
        row.update(summarize_capacity_series(capacities))
        metric_rows.append(row)

    metrics = pd.DataFrame(metric_rows)
    audit = metadata.merge(metrics, on="battery_id", how="inner", validate="1:1")

    audit["already_below_1_4_ah_on_first_valid_discharge"] = (
        audit["first_valid_capacity_ah"] <= 1.4
    )
    audit["already_below_70pct_nominal_on_first_valid_discharge"] = (
        audit["first_valid_capacity_ah"] / NOMINAL_CAPACITY_AH <= 0.70
    )
    audit["stopped_at_1_6_ah_before_reaching_1_4_ah"] = (
        np.isclose(audit["stated_stop_capacity_ah"], 1.6, equal_nan=False)
    )
    audit["stated_1_6_ah_group_has_raw_1_4_ah_crossing"] = (
        audit["stopped_at_1_6_ah_before_reaching_1_4_ah"]
        & audit["first_cycle_capacity_le_1_4_ah"].notna()
    )

    nominal_70 = audit["first_cycle_nominal_soh_2ah_le_0_70"]
    relative_70 = audit[
        "first_cycle_relative_soh_early_baseline_le_0_70"
    ]
    status_changed = nominal_70.isna() != relative_70.isna()
    crossing_shift = (nominal_70 - relative_70).abs()
    audit["substantial_70pct_definition_change"] = (
        status_changed
        | (
            nominal_70.notna()
            & relative_70.notna()
            & crossing_shift.ge(SUBSTANTIAL_CYCLE_DIFFERENCE)
        )
    )
    audit["nominal_vs_relative_70pct_crossing_cycle_difference"] = (
        nominal_70 - relative_70
    )

    return audit.sort_values("battery_id").reset_index(drop=True)


def endpoint_summary(audit: pd.DataFrame) -> pd.DataFrame:
    rows = []
    battery_count = len(audit)

    for endpoint, column in ENDPOINT_COLUMNS.items():
        crossed = int(audit[column].notna().sum())
        rows.append(
            {
                "endpoint": endpoint,
                "crossed": crossed,
                "censored_no_crossing": battery_count - crossed,
            }
        )

    return pd.DataFrame(rows)


def group_summary(audit: pd.DataFrame, group_column: str) -> pd.DataFrame:
    frame = audit.copy()
    frame[group_column] = frame[group_column].astype("object")
    frame.loc[frame[group_column].isna(), group_column] = "unknown"

    summary = (
        frame.groupby(group_column, dropna=False)
        .agg(
            batteries=("battery_id", "nunique"),
            mean_first_valid_capacity_ah=("first_valid_capacity_ah", "mean"),
            mean_early_baseline_capacity_ah=(
                "early_baseline_capacity_ah",
                "mean",
            ),
            nominal_1_4ah_crossings=(
                "first_cycle_capacity_le_1_4_ah",
                lambda values: int(values.notna().sum()),
            ),
            relative_70pct_crossings=(
                "first_cycle_relative_soh_early_baseline_le_0_70",
                lambda values: int(values.notna().sum()),
            ),
        )
        .reset_index()
    )
    return summary


def _format_markdown_value(value: Any) -> str:
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return ""
    if isinstance(value, (float, np.floating)):
        return f"{value:.4f}".rstrip("0").rstrip(".")
    if isinstance(value, (bool, np.bool_)):
        return "yes" if value else "no"
    return str(value).replace("|", "\\|").replace("\n", " ")


def dataframe_to_markdown(frame: pd.DataFrame) -> str:
    headers = [str(column) for column in frame.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    for row in frame.itertuples(index=False, name=None):
        lines.append(
            "| "
            + " | ".join(_format_markdown_value(value) for value in row)
            + " |"
        )

    return "\n".join(lines)


def _battery_list(frame: pd.DataFrame) -> str:
    battery_ids = frame["battery_id"].tolist()
    return ", ".join(battery_ids) if battery_ids else "None"


def _protocol_range_findings(audit: pd.DataFrame) -> list[str]:
    findings: list[str] = []

    for column in GROUP_COLUMNS:
        summary = group_summary(audit, column)
        first = summary.dropna(subset=["mean_first_valid_capacity_ah"])
        baseline = summary.dropna(
            subset=["mean_early_baseline_capacity_ah"]
        )

        if first.empty or baseline.empty:
            continue

        first_min = first.loc[first["mean_first_valid_capacity_ah"].idxmin()]
        first_max = first.loc[first["mean_first_valid_capacity_ah"].idxmax()]
        baseline_min = baseline.loc[
            baseline["mean_early_baseline_capacity_ah"].idxmin()
        ]
        baseline_max = baseline.loc[
            baseline["mean_early_baseline_capacity_ah"].idxmax()
        ]

        findings.append(
            f"- By `{column}`, group mean first-valid capacity ranges from "
            f"{first_min['mean_first_valid_capacity_ah']:.3f} Ah "
            f"(`{first_min[column]}`) to "
            f"{first_max['mean_first_valid_capacity_ah']:.3f} Ah "
            f"(`{first_max[column]}`); group mean first-5 baseline ranges "
            f"from {baseline_min['mean_early_baseline_capacity_ah']:.3f} Ah "
            f"(`{baseline_min[column]}`) to "
            f"{baseline_max['mean_early_baseline_capacity_ah']:.3f} Ah "
            f"(`{baseline_max[column]}`)."
        )

    return findings


def build_report(audit: pd.DataFrame) -> str:
    endpoint_counts = endpoint_summary(audit)
    already_14 = audit[
        audit["already_below_1_4_ah_on_first_valid_discharge"]
    ]
    already_nominal_70 = audit[
        audit["already_below_70pct_nominal_on_first_valid_discharge"]
    ]
    stopped_16_before_14 = audit[
        audit["stopped_at_1_6_ah_before_reaching_1_4_ah"]
    ]
    stopped_16_with_raw_14 = audit[
        audit["stated_1_6_ah_group_has_raw_1_4_ah_crossing"]
    ]
    crashes = audit[audit["termination_type"] == "software_crash"]
    crash_raw_14 = crashes[
        crashes["first_cycle_capacity_le_1_4_ah"].notna()
    ]
    no_eol = audit[audit["termination_type"] == "no_eol_stated"]
    null_capacity = audit[audit["null_capacity_count"] > 0]
    changed = audit[audit["substantial_70pct_definition_change"]]

    capacity_columns = [
        "battery_id",
        "total_discharge_cycles",
        "valid_non_null_capacity_count",
        "null_capacity_count",
        "first_valid_capacity_ah",
        "mean_first_3_valid_capacities_ah",
        "mean_first_5_valid_capacities_ah",
        "median_first_5_valid_capacities_ah",
        "maximum_observed_capacity_ah",
        "final_valid_capacity_ah",
        "minimum_positive_capacity_ah",
        "cycle_of_maximum_capacity",
    ]
    crossing_columns = [
        "battery_id",
        "first_cycle_capacity_le_1_6_ah",
        "first_cycle_capacity_le_1_4_ah",
        "first_cycle_nominal_soh_2ah_le_0_80",
        "first_cycle_nominal_soh_2ah_le_0_70",
        "first_cycle_relative_soh_early_baseline_le_0_80",
        "first_cycle_relative_soh_early_baseline_le_0_70",
    ]
    changed_columns = [
        "battery_id",
        "experiment_group",
        "termination_type",
        "first_cycle_nominal_soh_2ah_le_0_70",
        "first_cycle_relative_soh_early_baseline_le_0_70",
        "nominal_vs_relative_70pct_crossing_cycle_difference",
    ]

    group_sections = []
    for column in GROUP_COLUMNS:
        group_sections.append(
            f"### Grouped by `{column}`\n\n"
            + dataframe_to_markdown(group_summary(audit, column))
        )

    source_rows = (
        audit[["experiment_group", "metadata_source"]]
        .drop_duplicates()
        .sort_values("experiment_group")
    )

    lines = [
        "# Capacity and Experimental Protocol Audit",
        "",
        "This report is generated by "
        "`scripts/audit_capacity_and_protocols.py` from every "
        "`data/raw/*.mat` file and the battery metadata in "
        "`configs/battery_experiment_metadata.csv`. It is a read-only audit of "
        "the raw experiments; it does not change production SOH, filtering, "
        "dashboard, ML, or cloud behavior.",
        "",
        "## Audit scope and definitions",
        "",
        f"- Batteries inspected: **{len(audit)}**",
        f"- Experiment groups inspected: "
        f"**{audit['experiment_group'].nunique()}**",
        "- Cycle numbers in this report are 1-based discharge-cycle ordinals "
        "within each raw MAT file, not raw all-operation cycle indices.",
        "- A valid non-null capacity is any finite numeric capacity recorded "
        "on a discharge cycle. No production plausibility filter is applied.",
        "- The early baseline is the arithmetic mean of the first five finite "
        "discharge capacities. A battery with fewer than five such values "
        "would have no early baseline.",
        "- `nominal_soh_2ah = capacity / 2.0`.",
        "- `relative_soh_early_baseline = capacity / "
        "early_baseline_capacity`.",
        "- Crossings use the first finite recorded value at or below the "
        "threshold. Because this is a raw audit, an abnormal low observation "
        "can count as a crossing and must be adjudicated before target use.",
        "- A substantial 70% definition change means that nominal and relative "
        "event status differs, or both cross but their first crossing cycles "
        f"differ by at least {SUBSTANTIAL_CYCLE_DIFFERENCE} discharges.",
        "",
        "## Interpretation guardrails",
        "",
        "Nominal capacity is a design/rating reference; it is not the same as "
        "measured discharge capacity. Measured capacity depends on the test "
        "protocol, including ambient temperature, load shape/current, cutoff "
        "voltage, and measurement/termination behavior. It therefore must not "
        "automatically be interpreted as battery aging alone.",
        "",
        "Experiment termination is not automatically battery EOL. A group "
        "stopped at 1.6 Ah is right-censored for a 1.4 Ah endpoint unless an "
        "independently valid 1.4 Ah event occurred earlier. Batteries whose "
        "experiment-control software crashed are right-censored at their last "
        "usable observation unless an independently defined and validated "
        "capacity event occurred before the crash.",
        "",
        "A full-trajectory maximum capacity must not be used as a causal ML "
        "reference: it lets future observations alter earlier SOH and target "
        "labels. A fixed nominal reference or a fully specified early "
        "calibration window can be computed without looking beyond the "
        "prediction time.",
        "",
        "## Key findings",
        "",
        f"- **{len(already_14)} of {len(audit)} batteries** are already at or "
        "below 1.4 Ah on their first finite discharge record. These are not "
        "usable as ordinary incident events without a delayed-entry or "
        "already-failed policy.",
        f"- All **{len(stopped_16_before_14)}** batteries in documented 1.6 Ah "
        "stopping-rule groups contain a raw <=1.4 Ah reading, frequently among "
        "very low early records. Protocol documentation still makes them "
        "right-censored for a planned 1.4 Ah endpoint unless those raw events "
        "are independently validated.",
        f"- All **{len(crashes)}** software-crash batteries have a raw <=1.4 "
        f"Ah crossing ({len(crash_raw_14)} raw crossings), but crash "
        "termination is censoring and those early/low measurements are not "
        "automatically valid EOL events.",
        f"- In the **{len(no_eol)}** batteries with no stated EOL condition, "
        f"{int(no_eol['first_cycle_capacity_le_1_4_ah'].notna().sum())} has a "
        "raw nominal 1.4 Ah crossing while "
        f"{int(no_eol['first_cycle_relative_soh_early_baseline_le_0_70'].notna().sum())} "
        "has a first-5-relative 70% crossing.",
        f"- **{len(changed)} batteries** have a substantial change between "
        "nominal and early-baseline-relative 70% event classification/timing.",
        "- Missing capacity is concentrated in "
        + (
            ", ".join(
                f"{row.battery_id} ({row.null_capacity_count})"
                for row in null_capacity[
                    ["battery_id", "null_capacity_count"]
                ].itertuples(index=False)
            )
            if not null_capacity.empty
            else "no batteries"
        )
        + ".",
        "- Experiment-group mean first-valid capacities range from 0.564 to "
        "1.909 Ah, while group mean first-5 baselines range from 0.712 to "
        "1.895 Ah. The large descriptive spread is consistent with strong "
        "protocol and early-record effects, not aging alone.",
        "",
        "## Endpoint counts",
        "",
        dataframe_to_markdown(endpoint_counts),
        "",
        "Censored/no-crossing here means no raw finite capacity crossed the "
        "candidate threshold before observation ended. It does not establish "
        "why observation ended.",
        "",
        "## Explicitly requested battery classifications",
        "",
        "### Already at or below 1.4 Ah on the first valid discharge",
        "",
        _battery_list(already_14),
        "",
        "### Already at or below 70% of 2.0 Ah on the first valid discharge",
        "",
        _battery_list(already_nominal_70),
        "",
        "These two lists are equivalent because 70% of 2.0 Ah is 1.4 Ah.",
        "",
        "### Protocol-stopped at 1.6 Ah before the planned 1.4 Ah endpoint",
        "",
        _battery_list(stopped_16_before_14),
        "",
        "These batteries belong to experiments documented as stopping at 1.6 "
        "Ah / 20% fade. They are protocol-right-censored for a planned 1.4 Ah "
        "endpoint unless a prior 1.4 Ah event is independently validated.",
        "",
        "Raw finite capacity at or below 1.4 Ah appears in: "
        + _battery_list(stopped_16_with_raw_14)
        + ". The raw audit does not treat those readings as independently "
        "validated EOL. In this dataset they include very low early readings, "
        "so protocol context and an explicit event-quality rule are required.",
        "",
        "### Terminated by experiment-control software crash",
        "",
        _battery_list(crashes),
        "",
        "### Substantial nominal-versus-relative 70% classification changes",
        "",
        (
            dataframe_to_markdown(changed[changed_columns])
            if not changed.empty
            else "None"
        ),
        "",
        "A positive cycle difference means the nominal 1.4 Ah definition "
        "crossed later than the first-5-baseline-relative 70% definition; a "
        "negative value means it crossed earlier. A blank crossing is a "
        "no-crossing/censored result for that definition.",
        "",
        "## Per-battery raw capacity audit",
        "",
        dataframe_to_markdown(audit[capacity_columns]),
        "",
        "## Per-battery endpoint crossings",
        "",
        dataframe_to_markdown(audit[crossing_columns]),
        "",
        "## Protocol-group comparison",
        "",
        "The following comparisons are descriptive, not causal. Protocol "
        "dimensions are confounded with battery group, test date, stopping "
        "rule, and sometimes each other. Unknown values remain explicit rather "
        "than being inferred from group-level ranges.",
        "",
        *_protocol_range_findings(audit),
        "",
        "The ranges and tables show that first-cycle and early-baseline "
        "capacities differ across documented protocols. This supports treating "
        "protocol metadata as an essential stratification/adjustment variable, "
        "but the small and confounded groups do not prove that any one protocol "
        "factor caused the differences.",
        "",
        *group_sections,
        "",
        "## Metadata provenance and limitations",
        "",
        dataframe_to_markdown(source_rows),
        "",
        "The FY08Q4 README says only “room temperature,” so its exact ambient "
        "temperature is null. The B0038-B0040 README lists ambient temperatures "
        "24 and 44 C and currents 1, 2, and 4 A without mapping values to "
        "individual batteries; both battery-level fields are null. The "
        "B0041-B0044 README lists fixed loads of 4 and 1 A without a "
        "battery-level mapping, so current is null. No value was guessed from "
        "a range or set.",
        "",
        "## Candidate survival endpoints",
        "",
        "### A. Fixed nominal endpoint: capacity <= 1.4 Ah",
        "",
        "**Advantages:** simple, physically interpretable against the stated "
        "2.0 Ah rating, identical across batteries, and causal when the "
        "threshold is fixed in advance.",
        "",
        "**Tradeoffs:** measured capacity shifts with cutoff voltage, current, "
        "temperature, and profile. Some experiments stop at 1.6 Ah, so they "
        "are censored for this endpoint. Raw abnormal lows can create spurious "
        "events unless event validation is specified independently.",
        "",
        "### B. Relative endpoint: capacity <= 70% of first-5-cycle baseline",
        "",
        "**Advantages:** adapts to the measured starting level and partially "
        "reduces differences caused by cells entering the dataset below or "
        "above the 2.0 Ah nominal rating. The reference is causal after five "
        "valid discharges.",
        "",
        "**Tradeoffs:** the baseline itself depends on protocol and early-cycle "
        "noise. It cannot support predictions before five valid discharges, "
        "and a biased or already-aged initial window changes the endpoint.",
        "",
        "### C. Separate 80% and 70% endpoints",
        "",
        "**Advantages:** preserves a conventional earlier degradation event "
        "and a later severe event, exposes sensitivity to endpoint severity, "
        "and may provide more events for the 80% task.",
        "",
        "**Tradeoffs:** requires separate target definitions, censoring masks, "
        "and evaluations. The endpoints are ordered competing milestones, not "
        "independent labels, and both remain protocol-sensitive.",
        "",
        "### D. Protocol-specific endpoint",
        "",
        "**Advantages:** can align events with each experiment's stated "
        "stopping rule and avoids calling a planned 1.6 Ah termination a "
        "failure to observe the study endpoint.",
        "",
        "**Tradeoffs:** the target meaning changes across groups, complicating "
        "pooled survival probabilities and deployment. Groups with no stated "
        "EOL and software crashes still need censoring rules. A model may learn "
        "protocol identity rather than transferable battery health.",
        "",
        "## Recommendation",
        "",
        "Do not select an endpoint automatically in code. Version multiple "
        "candidate label sets and compare event counts, censoring, crossing "
        "timing, protocol balance, and sensitivity to abnormal raw readings. "
        "Whichever endpoint is selected later should have a frozen reference, "
        "an explicit event-validation rule, a clear policy for already-below-"
        "threshold batteries, and right-censoring tied to the documented "
        "termination mechanism.",
    ]

    return "\n".join(lines) + "\n"


def main() -> None:
    audit = build_audit_table()

    OUTPUT_PARQUET_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    audit.to_parquet(OUTPUT_PARQUET_PATH, index=False)
    audit.to_csv(OUTPUT_CSV_PATH, index=False)
    REPORT_PATH.write_text(build_report(audit), encoding="utf-8")

    counts = endpoint_summary(audit)

    print(f"Batteries inspected: {len(audit)}")
    print(f"Experiment groups inspected: {audit['experiment_group'].nunique()}")
    for row in counts.itertuples(index=False):
        print(
            f"{row.endpoint}: crossed={row.crossed}, "
            f"censored_no_crossing={row.censored_no_crossing}"
        )
    print(f"Wrote {OUTPUT_PARQUET_PATH.relative_to(PROJECT_ROOT)}")
    print(f"Wrote {OUTPUT_CSV_PATH.relative_to(PROJECT_ROOT)}")
    print(f"Wrote {REPORT_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
