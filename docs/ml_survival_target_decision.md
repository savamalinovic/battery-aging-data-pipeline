# ML survival target decision

## Decision

The first survival-model target will use:

```text
endpoint_definition = relative_capacity_le_80pct_early_baseline
validation_rule = rule_two_of_next_three
```

This target represents a persistent decline to at most 80% of the battery's
early causal capacity baseline. The baseline is derived from plausible early
discharge cycles.

For `rule_two_of_next_three`, the crossing cycle must be at or below the
threshold, and at least 2 of the next 3 usable cycles must also be at or below
the threshold.

This is a **degradation-warning survival model**, not a model of final NASA EOL.
Its event indicates a sustained, relative capacity-degradation warning point.
It must not be interpreted as predicting the final end of a battery's useful
life or reproducing every experiment's documented stopping criterion.

## Audit evidence

The protocol and EOL event-quality audits produced the following results for
the persistent two-of-next-three validation rule:

| endpoint_definition | validation_rule | observed events | censored | first-plausible-below |
| --- | --- | ---: | ---: | ---: |
| `fixed_capacity_le_1_4_ah` | `rule_two_of_next_three` | 23 | 11 | 15 |
| `relative_capacity_le_70pct_early_baseline` | `rule_two_of_next_three` | 4 | 30 | 6 |
| `relative_capacity_le_80pct_early_baseline` | `rule_two_of_next_three` | 14 | 20 | 8 |

The 80% relative endpoint provides the best first-model compromise in this
dataset. It expresses degradation relative to each battery's own early
plausible capacity, retains 14 observed events for survival modeling, and uses
persistence confirmation to reduce sensitivity to isolated low readings.

## Why fixed 1.4 Ah is not the first cross-group target

A fixed 1.4 Ah endpoint is not suitable as the first ML target across all
experiment groups:

- Fifteen batteries are already at or below 1.4 Ah on their first plausible
  cycle. Those events provide little or no pre-event history and indicate that
  a common absolute threshold does not represent a comparable degradation
  stage for every battery.
- Measured discharge capacity depends on experimental protocol, including
  discharge conditions and cutoff voltage. A fixed capacity threshold can
  therefore encode protocol differences rather than degradation alone.
- Some experiment groups ended because of software crashes. These
  crash-terminated trajectories require explicit right-censoring care and
  cannot be treated as EOL events merely because observation stopped.
- An isolated raw low-capacity reading can be noise or a bad cycle and can
  create a false event under a single-crossing rule. The two-of-next-three rule
  requires the crossing cycle and at least 2 of the next 3 usable cycles to be
  at or below the threshold.

Although the fixed endpoint has more observed events, that count does not
outweigh its limited comparability and the prevalence of events at the first
plausible cycle.

## Secondary experimental target

Keep `relative_capacity_le_70pct_early_baseline` with
`rule_two_of_next_three` as a secondary experimental target. It represents a
later and more severe relative degradation point, but the current audit finds
only 4 observed events and 30 censored batteries. That event count is too small
for it to serve as the main first-model target. It can be revisited for
sensitivity analysis or after additional event-bearing data are available.

## Modeling boundary

This decision formalizes the target only. It does not authorize neural-network
implementation or any change to the production pipeline, dashboard, AWS
components, SOH calculations, or health filtering.
