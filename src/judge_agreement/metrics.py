"""Inter-rater agreement metrics, standard library only.

Every function takes ratings and returns a float. No NumPy, no SciPy, so the
package can be dropped into a CI job without a dependency discussion.

Terminology used throughout:
  items   the things being rated (answers, drafts, tickets)
  raters  the ones doing the rating (a human, an LLM judge, a second judge)
  ratings a mapping rater -> list of labels, aligned by item index;
          None marks a missing rating
"""

from __future__ import annotations

import itertools
import math
import random
from collections import Counter

__all__ = [
    "percent_agreement",
    "cohen_kappa",
    "weighted_kappa",
    "scott_pi",
    "krippendorff_alpha",
    "fleiss_kappa",
    "bootstrap_ci",
    "interpret",
]


def _paired(a: list, b: list) -> list[tuple]:
    if len(a) != len(b):
        raise ValueError(f"rating lists differ in length: {len(a)} vs {len(b)}")
    # strict=True documents the invariant the check above just enforced
    return [(x, y) for x, y in zip(a, b, strict=True) if x is not None and y is not None]


def percent_agreement(a: list, b: list) -> float:
    """Share of items both raters labelled identically.

    Reported on its own this number flatters every judge: with two labels and
    coin flips it sits near 0.5 and looks like partial skill.
    """
    pairs = _paired(a, b)
    if not pairs:
        raise ValueError("no overlapping ratings")
    return sum(x == y for x, y in pairs) / len(pairs)


def cohen_kappa(a: list, b: list) -> float:
    """Cohen's kappa for two raters and nominal labels.

    Corrects observed agreement by the agreement expected from each rater's own
    marginal distribution. 0 means no better than chance, 1 means identical.
    Negative values happen and mean systematically worse than chance.
    """
    pairs = _paired(a, b)
    n = len(pairs)
    if not n:
        raise ValueError("no overlapping ratings")
    po = sum(x == y for x, y in pairs) / n
    ca, cb = Counter(x for x, _ in pairs), Counter(y for _, y in pairs)
    pe = sum((ca[k] / n) * (cb[k] / n) for k in set(ca) | set(cb))
    if pe == 1.0:
        return 1.0 if po == 1.0 else 0.0
    return (po - pe) / (1 - pe)


def weighted_kappa(a: list, b: list, weights: str = "quadratic",
                   categories: list | None = None) -> float:
    """Weighted kappa for ordered categories (1..5 quality scores, say).

    Disagreement by one step costs less than disagreement by four. Use
    "linear" when the cost grows with the distance, "quadratic" when large
    misses matter disproportionately. Categories are ordered by sort order
    unless an explicit order is given.
    """
    if weights not in ("linear", "quadratic"):
        raise ValueError("weights must be 'linear' or 'quadratic'")
    pairs = _paired(a, b)
    n = len(pairs)
    if not n:
        raise ValueError("no overlapping ratings")
    cats = categories or sorted({x for x, _ in pairs} | {y for _, y in pairs})
    pos = {c: i for i, c in enumerate(cats)}
    k = len(cats)
    if k < 2:
        return 1.0
    power = 1 if weights == "linear" else 2
    denom = (k - 1) ** power

    def w(i: int, j: int) -> float:
        return (abs(i - j) ** power) / denom

    ca, cb = Counter(x for x, _ in pairs), Counter(y for _, y in pairs)
    observed = expected = 0.0
    for (x, y) in pairs:
        observed += w(pos[x], pos[y])
    observed /= n
    for cx, cy in itertools.product(cats, repeat=2):
        expected += w(pos[cx], pos[cy]) * (ca[cx] / n) * (cb[cy] / n)
    if expected == 0:
        return 1.0 if observed == 0 else 0.0
    return 1 - observed / expected


def scott_pi(a: list, b: list) -> float:
    """Scott's pi: like Cohen's kappa, but chance is computed from the pooled
    distribution of both raters instead of each rater's own marginals.

    Less sensitive to one rater using a label far more often than the other,
    which is the usual shape of an LLM judge that says "pass" too much.
    """
    pairs = _paired(a, b)
    n = len(pairs)
    if not n:
        raise ValueError("no overlapping ratings")
    po = sum(x == y for x, y in pairs) / n
    pooled = Counter()
    for x, y in pairs:
        pooled[x] += 1
        pooled[y] += 1
    total = 2 * n
    pe = sum((c / total) ** 2 for c in pooled.values())
    if pe == 1.0:
        return 1.0 if po == 1.0 else 0.0
    return (po - pe) / (1 - pe)


def fleiss_kappa(ratings: dict[str, list]) -> float:
    """Fleiss' kappa for three or more raters, nominal labels, equal coverage.

    Items where fewer than two raters gave a label are skipped.
    """
    names = list(ratings)
    if len(names) < 2:
        raise ValueError("need at least two raters")
    length = {len(v) for v in ratings.values()}
    if len(length) != 1:
        raise ValueError("rating lists differ in length")
    cats = sorted({v for vs in ratings.values() for v in vs if v is not None})
    rows = []
    for i in range(length.pop()):
        counts = Counter(ratings[r][i] for r in names if ratings[r][i] is not None)
        if sum(counts.values()) >= 2:
            rows.append([counts.get(c, 0) for c in cats])
    if not rows:
        raise ValueError("no item has two or more ratings")
    n_items = len(rows)
    p_j = [sum(row[j] for row in rows) / sum(sum(r) for r in rows) for j in range(len(cats))]
    p_i = []
    for row in rows:
        n = sum(row)
        p_i.append((sum(c * c for c in row) - n) / (n * (n - 1)))
    p_bar = sum(p_i) / n_items
    pe = sum(p * p for p in p_j)
    if pe == 1.0:
        return 1.0 if p_bar == 1.0 else 0.0
    return (p_bar - pe) / (1 - pe)


def krippendorff_alpha(ratings: dict[str, list], level: str = "nominal") -> float:
    """Krippendorff's alpha: any number of raters, missing values allowed.

    level="nominal" for unordered labels, "ordinal" for ranked categories,
    "interval" for numeric scores. This is the metric to reach for when the
    judge rated every item but the humans only rated a sample.
    """
    if level not in ("nominal", "ordinal", "interval"):
        raise ValueError("level must be nominal, ordinal or interval")
    names = list(ratings)
    if len(names) < 2:
        raise ValueError("need at least two raters")
    length = {len(v) for v in ratings.values()}
    if len(length) != 1:
        raise ValueError("rating lists differ in length")

    units = []
    for i in range(length.pop()):
        vals = [ratings[r][i] for r in names if ratings[r][i] is not None]
        if len(vals) >= 2:
            units.append(vals)
    if not units:
        raise ValueError("no item has two or more ratings")

    values = sorted({v for u in units for v in u})
    if level == "ordinal":
        freq = Counter(v for u in units for v in u)
        rank = {}
        running = 0
        for v in values:
            rank[v] = running + (freq[v] + 1) / 2
            running += freq[v]

    def delta(x, y) -> float:
        if level == "nominal":
            return 0.0 if x == y else 1.0
        if level == "interval":
            return (float(x) - float(y)) ** 2
        # Krippendorff's ordinal metric: the squared number of ranks between the
        # two categories, counting half of each end category. The rank offsets
        # built above make (rank[x] - rank[y])**2 equal to that definition.
        return (rank[x] - rank[y]) ** 2

    # Observed disagreement, Krippendorff's definition:
    #   Do = (1 / n_pairable) * sum_u [ sum_{i != j} delta(v_i, v_j) / (m_u - 1) ]
    # with n_pairable the total number of pairable values, not the number of
    # units. Dividing by the unit count instead inflates Do by the average
    # number of ratings per unit, which drives alpha far below zero on data
    # that is merely random. Checked by the random-input test.
    n_pairable = sum(len(u) for u in units)
    do_num = 0.0
    for u in units:
        m = len(u)
        pair_sum = sum(delta(x, y) for x, y in itertools.permutations(u, 2))
        do_num += pair_sum / (m - 1)
    observed = do_num / n_pairable if n_pairable else 0.0

    flat = [v for u in units for v in u]
    n = len(flat)
    de_num = sum(delta(x, y) for x, y in itertools.permutations(flat, 2))
    expected = de_num / (n * (n - 1)) if n > 1 else 0.0
    if expected == 0:
        return 1.0 if observed == 0 else 0.0
    return 1 - observed / expected


def bootstrap_ci(fn, *args, n: int = 2000, level: float = 0.95,
                 seed: int = 0, **kwargs) -> tuple[float, float]:
    """Percentile bootstrap interval for any of the pairwise metrics above.

    Resamples items, not ratings, which is the unit that actually varies.
    A point estimate of kappa on 40 items without an interval is a number
    pretending to be a measurement.
    """
    lists = [a for a in args if isinstance(a, list)]
    if len(lists) != 2:
        raise ValueError("bootstrap_ci supports the two-rater metrics")
    a, b = lists
    idx = range(len(a))
    rng = random.Random(seed)
    stats = []
    for _ in range(n):
        pick = [rng.choice(idx) for _ in idx]
        try:
            stats.append(fn([a[i] for i in pick], [b[i] for i in pick], **kwargs))
        except ValueError:
            continue
    if not stats:
        raise ValueError("every bootstrap sample was degenerate")
    stats.sort()
    lo = stats[max(0, math.floor((1 - level) / 2 * len(stats)))]
    hi = stats[min(len(stats) - 1, math.ceil((1 - (1 - level) / 2) * len(stats)) - 1)]
    return lo, hi


def interpret(value: float) -> str:
    """Landis and Koch labels, with the caveat that matters.

    These cut-offs are a convention from 1977 medical statistics, not a law.
    Decide the threshold your decision needs, then measure against it.
    """
    if value < 0:
        return "worse than chance"
    for bound, label in ((0.20, "slight"), (0.40, "fair"), (0.60, "moderate"),
                         (0.80, "substantial")):
        if value < bound:
            return label
    return "almost perfect"
