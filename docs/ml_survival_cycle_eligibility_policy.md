# Survival cycle-eligibility policy

## Authoritative ML policy

`ml_health_filtered_usable_cycles_v1` is the authoritative cycle policy for
survival cohort construction, target validation, landmark construction,
training, and inference. Target diagnostics use the same timeline.

The policy requires:

- a present, nonblank `battery_id`;
- a present, finite, positive integer
  `original_discharge_cycle_number`;
- finite, positive `capacity_ah`;
- `excluded_from_health_analytics != True` when that column is present;
- one row per battery/original-cycle key; and
- deterministic sorting by battery and original discharge cycle.

Duplicate eligible keys are an error rather than an arbitrary keep-first
choice. The helper adds no numeric capacity-plausibility threshold. Physical
plausibility remains the responsibility of the upstream health transform.
Consequently, the helper accepts either a full health table containing marked
excluded rows or the already-filtered health-cycle output and produces the
same usable timeline for the current project data.

## Independent raw audit policy

`raw_event_quality_audit_policy` is an independent,
anomaly-sensitive audit over raw discharge-cycle candidates. It reconstructs
bad-cycle flags in raw order and tests how event evidence responds to those
anomalies. It is a sensitivity and lineage audit, not the authoritative ML
target timeline, and it must not silently replace cohort targets.

The fold-4 diagnostic compares these policies with baseline capacities, event
cycles, and event-cycle eligibility flags. A policy disagreement is recorded
when event cycles differ, baselines differ beyond absolute tolerance
`1e-12 Ah` plus relative tolerance `1e-9`, or event-cycle eligibility differs.
The diagnostic's manual-review baseline rule is separately triggered when the
absolute baseline difference exceeds 5% of the cohort baseline.

## Why the policies can disagree

For B0045, the authoritative ML event remains cycle 21 while the raw audit
event is cycle 22. The raw audit sees the preceding abnormal zero-capacity
cycle and therefore flags the following cycle as a capacity jump. The
health-filtered ML timeline removes the abnormal cycle before applying the
persistent-event rule, so cycle 21 is eligible and persistently confirmed.
This is a visible policy difference, not automatically a target bug.

For B0051, the policies disagree about which early cycles are suitable for
baseline construction. Their resulting baselines produce different event
dates. That difference is retained in the diagnostic as target uncertainty;
it is not resolved by changing the stored target after observing test error.

## Refactor invariance

Regeneration is gated against the existing cohort and landmark artifacts.
Battery membership, statuses, event labels/dates, baselines, thresholds,
landmark keys and targets, weights, and all 11 feature values must match.
Categorical and integer fields use strict equality. Numeric fields use
absolute tolerance `1e-12` and zero relative tolerance. A mismatch raises an
error before diagnostic artifacts are overwritten.
