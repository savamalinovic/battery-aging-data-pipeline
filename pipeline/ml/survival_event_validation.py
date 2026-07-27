"""Pure endpoint validation shared by audits and causal inference."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np


RULE_TWO_OF_NEXT_THREE = "rule_two_of_next_three"


def event_position(
    capacities: Iterable[float],
    threshold: float,
    rule: str,
) -> int | None:
    """Return the first zero-based validated event position.

    This is the existing event-quality audit policy, factored without changing
    its semantics.  In particular, ``two_of_next_three`` requires a candidate
    below threshold and at least two below-threshold observations among the
    next three usable observations; the event is stored at the candidate
    crossing, not at the later confirmation observation.
    """
    values = np.asarray(list(capacities), dtype=float)
    if len(values) == 0 or not np.isfinite(threshold):
        return None
    below = values <= threshold
    if rule == "rule_single_crossing":
        matches = np.flatnonzero(below)
    elif rule == RULE_TWO_OF_NEXT_THREE:
        matches = np.asarray(
            [
                index
                for index in range(len(values))
                if below[index] and below[index + 1 : index + 4].sum() >= 2
            ],
            dtype=int,
        )
    elif rule == "rule_three_consecutive":
        matches = np.asarray(
            [
                index
                for index in range(max(0, len(values) - 2))
                if below[index : index + 3].all()
            ],
            dtype=int,
        )
    elif rule == "rule_rolling_median_3":
        matches = np.asarray(
            [
                index
                for index in range(2, len(values))
                if float(np.median(values[index - 2 : index + 1])) <= threshold
            ],
            dtype=int,
        )
    else:
        raise ValueError(f"Unknown event-validation rule: {rule}")
    return int(matches[0]) if len(matches) else None
