from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
from numpy.typing import NDArray

FloatVector = NDArray[np.float64]
IntVector = NDArray[np.int64]


class Undefined(ValueError):
    """The supplied sample does not identify the requested statistic."""


def vector(values: Sequence[float] | np.ndarray) -> FloatVector:
    data = np.asarray(values, dtype=np.float64)
    if data.ndim != 1 or len(data) == 0 or not np.isfinite(data).all():
        raise ValueError("expected a finite nonempty vector")
    return data


def binary(values: Sequence[float] | np.ndarray) -> IntVector:
    data = vector(values)
    if not np.isin(data, [0, 1]).all():
        raise ValueError("outcome must contain only zero or one")
    return data.astype(np.int64)


def probabilities(values: Sequence[float] | np.ndarray) -> FloatVector:
    data = vector(values)
    if (data < 0).any() or (data > 1).any():
        raise ValueError("score outside the probability scale")
    return data


def paired_arrays(
    labels: Sequence[float] | np.ndarray, scores: Sequence[float] | np.ndarray
) -> tuple[IntVector, FloatVector]:
    y = binary(labels)
    s = probabilities(scores)
    if y.shape != s.shape:
        raise ValueError("unequal score and outcome lengths")
    return y, s


@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float


def z_level(confidence: float) -> float:
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie between zero and one")
    return NormalDist().inv_cdf((1 + confidence) / 2)


def ratio(numerator: float, denominator: float) -> float:
    if denominator <= 0:
        raise Undefined("zero denominator")
    return numerator / denominator


def wilson(events: int, observed: int, confidence: float = 0.95) -> Interval:
    if observed < 0 or not 0 <= events <= observed:
        raise ValueError("impossible binomial counts")
    p = ratio(events, observed)
    z = z_level(confidence)
    denominator = 1 + z * z / observed
    center = (p + z * z / (2 * observed)) / denominator
    half = z * math.sqrt(p * (1 - p) / observed + z * z / (4 * observed**2)) / denominator
    return Interval(p, max(0, center - half), min(1, center + half))


def placements(y: IntVector, scores: FloatVector) -> tuple[FloatVector, FloatVector]:
    pos = scores[y == 1]
    neg = scores[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        raise Undefined("AUROC needs events and non-events")

    def rank_against(values: FloatVector, reference: FloatVector) -> FloatVector:
        sorted_ref = np.sort(reference)
        left = np.searchsorted(sorted_ref, values, side="left")
        right = np.searchsorted(sorted_ref, values, side="right")
        return (left + right) / (2 * len(sorted_ref))

    return rank_against(pos, neg), 1 - rank_against(neg, pos)


def auc(labels: Sequence[float] | np.ndarray, scores: Sequence[float] | np.ndarray) -> float:
    y, s = paired_arrays(labels, scores)
    event_rank, _ = placements(y, s)
    return float(event_rank.mean())


def delong(
    labels: Sequence[float] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    confidence: float = 0.95,
) -> Interval:
    y, s = paired_arrays(labels, scores)
    pos, neg = placements(y, s)
    if min(len(pos), len(neg)) < 2:
        raise Undefined("DeLong variance needs two observations in each class")
    estimate = float(pos.mean())
    variance = float(pos.var(ddof=1) / len(pos) + neg.var(ddof=1) / len(neg))
    half = z_level(confidence) * math.sqrt(variance)
    return Interval(estimate, max(0, estimate - half), min(1, estimate + half))


@dataclass(frozen=True)
class Counts:
    tp: int
    fp: int
    tn: int
    fn: int

    def __post_init__(self) -> None:
        if min(self.tp, self.fp, self.tn, self.fn) < 0:
            raise ValueError("negative classification count")

    @property
    def n(self) -> int:
        return self.tp + self.fp + self.tn + self.fn

    def sensitivity(self) -> float:
        return ratio(self.tp, self.tp + self.fn)

    def specificity(self) -> float:
        return ratio(self.tn, self.tn + self.fp)

    def ppv(self) -> float:
        return ratio(self.tp, self.tp + self.fp)

    def npv(self) -> float:
        return ratio(self.tn, self.tn + self.fn)

    def alerts(self) -> float:
        return ratio(self.tp + self.fp, self.n)

    def benefit(self, threshold: float) -> float:
        if not 0 < threshold < 1:
            raise ValueError("net benefit needs an interior threshold")
        return ratio(self.tp - self.fp * threshold / (1 - threshold), self.n)

    def add(self, other: Counts) -> Counts:
        return Counts(
            self.tp + other.tp, self.fp + other.fp, self.tn + other.tn, self.fn + other.fn
        )


def confusion(
    labels: Sequence[float] | np.ndarray, scores: Sequence[float] | np.ndarray, threshold: float
) -> Counts:
    if not 0 <= threshold <= 1:
        raise ValueError("risk threshold outside unit interval")
    y, s = paired_arrays(labels, scores)
    alert = s >= threshold
    event = y == 1
    return Counts(
        int((alert & event).sum()),
        int((alert & ~event).sum()),
        int((~alert & ~event).sum()),
        int((~alert & event).sum()),
    )


@dataclass(frozen=True)
class CurvePoint:
    threshold: float
    model: float
    all: float
    none: float
    alerts_per_thousand: float


def decision_curve(
    labels: Sequence[float] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    thresholds: Sequence[float],
) -> list[CurvePoint]:
    y, s = paired_arrays(labels, scores)
    baseline = Counts(int(y.sum()), int(len(y) - y.sum()), 0, 0)
    points = []
    for threshold in thresholds:
        table = confusion(y, s, threshold)
        points.append(
            CurvePoint(
                threshold,
                table.benefit(threshold),
                baseline.benefit(threshold),
                0.0,
                1000 * table.alerts(),
            )
        )
    return points


@dataclass(frozen=True)
class Cut:
    threshold: float | None
    counts: Counts


def operating_points(
    labels: Sequence[float] | np.ndarray, scores: Sequence[float] | np.ndarray
) -> list[Cut]:
    y, s = paired_arrays(labels, scores)
    order = np.argsort(-s, kind="stable")
    y, s = y[order], s[order]
    events = int(y.sum())
    controls = len(y) - events
    tp = fp = 0
    points = [Cut(None, Counts(0, 0, controls, events))]
    boundaries = np.flatnonzero(np.diff(s)) + 1
    start = 0
    for stop in [*boundaries, len(y)]:
        observed = int(y[start:stop].sum())
        tp += observed
        fp += stop - start - observed
        points.append(
            Cut(float(s[start]), Counts(int(tp), int(fp), int(controls - fp), int(events - tp)))
        )
        start = stop
    return points


def fixed_workload(
    labels: Sequence[float] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    maximum_fraction: float,
) -> Cut:
    if not 0 <= maximum_fraction <= 1:
        raise ValueError("invalid maximum recall")
    points = operating_points(labels, scores)
    return max(
        (p for p in points if p.counts.alerts() <= maximum_fraction),
        key=lambda p: p.counts.tp + p.counts.fp,
    )


def fixed_specificity(
    labels: Sequence[float] | np.ndarray, scores: Sequence[float] | np.ndarray, minimum: float
) -> Cut:
    if not 0 <= minimum <= 1:
        raise ValueError("invalid minimum specificity")
    candidates = [p for p in operating_points(labels, scores) if p.counts.specificity() >= minimum]
    return max(candidates, key=lambda p: (p.counts.tp, -p.counts.fp))


@dataclass(frozen=True)
class Difference:
    interval: Interval
    requested: int
    usable: int
    skipped: int


def stratified_difference(
    labels: Sequence[float] | np.ndarray,
    first: Sequence[float] | np.ndarray,
    second: Sequence[float] | np.ndarray,
    sites: Sequence[str],
    replicates: int = 2000,
    seed: int = 0,
    confidence: float = 0.95,
) -> Difference:
    y, a = paired_arrays(labels, first)
    _, b = paired_arrays(labels, second)
    if len(sites) != len(y) or replicates < 2:
        raise ValueError("invalid paired bootstrap design")
    z_level(confidence)
    groups = defaultdict(list)
    for i, site in enumerate(sites):
        groups[site].append(i)
    strata = [np.asarray(groups[site]) for site in sorted(groups)]
    estimate = auc(y, a) - auc(y, b)
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(replicates):
        indices = np.concatenate([rng.choice(ids, size=len(ids), replace=True) for ids in strata])
        if np.unique(y[indices]).size < 2:
            continue
        samples.append(auc(y[indices], a[indices]) - auc(y[indices], b[indices]))
    if len(samples) < 2:
        raise Undefined("insufficient paired bootstrap replicates with both classes")
    alpha = (1 - confidence) / 2
    low, high = np.quantile(samples, [alpha, 1 - alpha])
    return Difference(
        Interval(estimate, float(low), float(high)),
        replicates,
        len(samples),
        replicates - len(samples),
    )


def kappa(first: Sequence[str], second: Sequence[str]) -> float:
    if len(first) != len(second) or not first:
        raise ValueError("ratings must be paired and nonempty")
    a, b = Counter(first), Counter(second)
    chance = sum(n * b[level] for level, n in a.items()) / len(first) ** 2
    observed = sum(x == y for x, y in zip(first, second, strict=True)) / len(first)
    return ratio(observed - chance, 1 - chance)


def site_spread(values: Mapping[str, float]) -> float:
    if len(values) < 2 or not all(math.isfinite(x) and 0 <= x <= 1 for x in values.values()):
        raise Undefined("site spread needs at least two valid AUROCs")
    return 100 * (max(values.values()) - min(values.values()))


def interaction(
    full: float, clock_removed: float, density_removed: float, both_removed: float
) -> float:
    values = probabilities([full, clock_removed, density_removed, both_removed])
    loss_clock, loss_density, loss_both = values[0] - values[1:]
    return ratio(float(loss_both), float(loss_clock + loss_density))
