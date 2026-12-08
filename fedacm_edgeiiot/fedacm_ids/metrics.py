from __future__ import annotations

from collections import defaultdict
from typing import List, Tuple


def weighted_average(metrics: List[Tuple[int, dict]]) -> dict[str, float]:
    """Aggregate scalar metrics, tolerating keys missing on some clients."""
    totals: dict[str, float] = defaultdict(float)
    weights: dict[str, int] = defaultdict(int)

    for num_examples, client_metrics in metrics:
        for key, value in client_metrics.items():
            if isinstance(value, bool):
                numeric_value = float(value)
            elif isinstance(value, (int, float)):
                numeric_value = float(value)
            else:
                continue

            totals[key] += num_examples * numeric_value
            weights[key] += num_examples

    return {
        key: totals[key] / weights[key]
        for key in totals
        if weights[key] > 0
    }
