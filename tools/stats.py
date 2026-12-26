"""Statistics for paired evaluations, and what counts in one episode (standard library only)."""

from __future__ import annotations

import math


def wilson(successes: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95 % Wilson score interval of a success rate."""
    if n == 0:
        return 0.0, 1.0
    p = successes / n
    centre, half = (p + z**2 / (2 * n)) / (1 + z**2 / n), z / (1 + z**2 / n) * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return max(0.0, centre - half), min(1.0, centre + half)


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Two-sided exact McNemar test: the probability of discordant pairs at least this uneven when A and B are equally good."""
    n, k = only_a + only_b, min(only_a, only_b)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


def fisher_exact(good_a: int, n_a: int, good_b: int, n_b: int) -> float:
    """Two-sided exact Fisher test: the probability of tables at most as likely as this one when both groups have the same rate."""
    good, n = good_a + good_b, n_a + n_b
    weights = {k: math.comb(n_a, k) * math.comb(n_b, good - k) for k in range(max(0, good - n_b), min(n_a, good) + 1)}
    return min(1.0, sum(w for w in weights.values() if w <= weights[good_a]) / math.comb(n, good))


def goal_reached(episode: dict) -> bool | None:
    """Whether the mug was delivered in this episode of a rollout log, whatever way it took; None when the log does not say.

    Every item of the scene has a transport record of its own, and all of them have to agree.
    """
    records = [t for by_item in episode["factors"].get("transport", {}).values() for t in by_item.values()]
    return all(t["goal_reached"] is True for t in records) if records else None


def paired_table(a: dict, b: dict) -> dict[str, int]:
    """Counts of the four outcomes over the keys that both dictionaries (key -> success) have."""
    keys = a.keys() & b.keys()
    return {
        "both": sum(a[k] and b[k] for k in keys), "only_a": sum(a[k] and not b[k] for k in keys),
        "only_b": sum(b[k] and not a[k] for k in keys), "neither": sum(not a[k] and not b[k] for k in keys),
    }
