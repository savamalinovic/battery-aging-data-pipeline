# Survival cohort eligibility audit

This is a read-only cohort audit. It does not modify production SOH calculations, health rules, dashboards, AWS code, or build an ML feature dataset or neural network.

## Selected target and entry rule

- Endpoint: `relative_capacity_le_80pct_early_baseline`
- Validation: `rule_two_of_next_three`
- Early causal baseline: mean of the first five observations that already passed the repository's health-quality rules.
- Model entry: the original discharge-cycle number of the fifth plausible baseline observation. Follow-up must occur strictly after that cycle.
- Timeline: all entry, event, censoring, and duration values use `original_discharge_cycle_number`; the renumbered health-table cycle index is not used.
- Event validation: the candidate crossing and at least two of its next three usable observations must be at or below 80% of the early baseline.

Experiment termination never creates an event. Software crashes, `no_eol_stated`, and documented 1.4 Ah or 1.6 Ah stopping rules only describe observation termination. A measured event is counted only when the selected relative endpoint independently validates.

## Cohort totals

- Total batteries: **34**
- Final eligible cohort: **27**
- Incident events: **10**
- Right-censored batteries: **17**
- Event-to-censor ratio: **0.588:1**
- Median follow-up duration on the original cycle timeline: **40 cycles**

| cohort_status | battery_count |
| --- | --- |
| incident_event | 10 |
| right_censored | 17 |
| prevalent_at_entry | 0 |
| excluded_health_quality | 7 |
| excluded_insufficient_baseline | 0 |
| excluded_no_followup | 0 |

## Counts by experiment group

| experiment_group | incident_event | right_censored | prevalent_at_entry | excluded_health_quality | excluded_insufficient_baseline | excluded_no_followup |
| --- | --- | --- | --- | --- | --- | --- |
| fy08q4_05_06_07_18 | 4 | 0 | 0 | 0 | 0 | 0 |
| group_25_26_27_28 | 0 | 4 | 0 | 0 | 0 | 0 |
| group_29_30_31_32 | 0 | 4 | 0 | 0 | 0 | 0 |
| group_33_34_36 | 0 | 3 | 0 | 0 | 0 | 0 |
| group_38_39_40 | 0 | 2 | 0 | 1 | 0 | 0 |
| group_41_42_43_44 | 0 | 0 | 0 | 4 | 0 | 0 |
| group_45_46_47_48 | 4 | 0 | 0 | 0 | 0 | 0 |
| group_49_50_51_52 | 2 | 0 | 0 | 2 | 0 | 0 |
| group_53_54_55_56 | 0 | 4 | 0 | 0 | 0 | 0 |

## Counts by termination type

| termination_type | incident_event | right_censored | prevalent_at_entry | excluded_health_quality | excluded_insufficient_baseline | excluded_no_followup |
| --- | --- | --- | --- | --- | --- | --- |
| capacity_threshold | 8 | 9 | 0 | 5 | 0 | 0 |
| no_eol_stated | 0 | 8 | 0 | 0 | 0 | 0 |
| software_crash | 2 | 0 | 0 | 2 | 0 | 0 |

## Eligible battery IDs

Incident-event batteries:

`B0005`, `B0006`, `B0007`, `B0018`, `B0045`, `B0046`, `B0047`, `B0048`, `B0049`, `B0051`

Right-censored batteries:

`B0025`, `B0026`, `B0027`, `B0028`, `B0029`, `B0030`, `B0031`, `B0032`, `B0033`, `B0034`, `B0036`, `B0038`, `B0040`, `B0053`, `B0054`, `B0055`, `B0056`

## Reduction from the previous raw event audit

The supplied prior audit contains 14 selected raw events, matching the documented count of 14.

The entry-aware, health-eligible cohort has 10 incident events, a reduction of 4 from the previous raw count of 14. Every removed raw event is accounted for below:

| battery_id | final_status | reason_for_reduction |
| --- | --- | --- |
| B0041 | excluded_health_quality | too_many_implausible_discharge_cycles |
| B0042 | excluded_health_quality | too_many_implausible_discharge_cycles |
| B0043 | excluded_health_quality | too_many_implausible_discharge_cycles |
| B0044 | excluded_health_quality | too_many_implausible_discharge_cycles |

The reduction is an eligibility reduction, not a reinterpretation of termination. Batteries removed for health quality cannot enter this cohort even if the earlier raw audit found a persistent measurement crossing. No software crash, `no_eol_stated` record, or documented absolute stopping threshold was promoted to an event.

## Modeling sufficiency and recommendation

The remaining cohort has 27 batteries and 10 events. That is realistically enough only for a small, transparent baseline survival analysis (for example Kaplan–Meier and a very low-dimensional or penalized baseline model) used as exploratory work. It is not enough for stable multivariable inference.

It is **not realistically large enough for a PyTorch neural survival model**. Ten events cannot support the parameter count, validation split, or reliable generalization assessment expected for even a small neural model.

Recommendation: continue with this endpoint as the first target for a transparent baseline survival model and label-sensitivity checks, but do not proceed to neural survival modeling without materially more independent batteries and events.

## Field interpretation

`observed_duration_from_entry` is event cycle minus model-entry cycle for incident events and last usable cycle minus model-entry cycle for censoring. `usable_cycles_before_event_or_censoring` counts usable at-risk observations strictly after entry through and including the event or final censoring observation.
