from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from .discrimination import FloatVector, Interval, Undefined, z_level


@dataclass(frozen=True)
class Candidate:
    site: str
    number: int
    subject: int
    day: int
    age: int
    density: str
    priors: int
    label: int
    drift: float
    volume: float

    def __post_init__(self) -> None:
        if self.label not in (0, 1) or self.priors < 1:
            raise ValueError("matching needs labelled rounds with history")
        if not math.isfinite(self.drift) or not math.isfinite(self.volume):
            raise ValueError("matching variables must be finite")

    def stratum(self, age_band: int) -> tuple[str, int, str, int]:
        return self.site, self.age // age_band, self.density, self.priors


@dataclass(frozen=True)
class Match:
    case: Candidate
    controls: tuple[Candidate, ...]


@dataclass(frozen=True)
class Sampling:
    sets: tuple[Match, ...]
    unmatched: tuple[tuple[str, int], ...]


def match_controls(
    rows: Sequence[Candidate], age_band: int, seed: int, controls_per_case: int = 4
) -> Sampling:
    if age_band < 1 or controls_per_case < 1:
        raise ValueError("invalid matching design")
    if len({(r.site, r.number) for r in rows}) != len(rows):
        raise ValueError("rounds must be unique")
    rng = np.random.default_rng(seed)
    controls: dict[tuple[str, int, str, int], list[Candidate]] = defaultdict(list)
    cases = []
    for item in sorted(rows, key=lambda r: (r.site, r.day, r.number)):
        if item.label:
            cases.append(item)
        else:
            controls[item.stratum(age_band)].append(item)
    used = set()
    sets = []
    missing = []
    for case in cases:
        pool = controls[case.stratum(age_band)]
        candidates: dict[int, list[Candidate]] = defaultdict(list)
        for control in pool:
            if control.subject != case.subject and control.subject not in used:
                candidates[control.subject].append(control)
        if len(candidates) < controls_per_case:
            missing.append((case.site, case.number))
            continue
        selected = rng.choice(sorted(candidates), controls_per_case, replace=False)
        group = []
        for subject in selected:
            choices = candidates[int(subject)]
            group.append(choices[int(rng.integers(len(choices)))])
            used.add(int(subject))
        sets.append(Match(case, tuple(group)))
    return Sampling(tuple(sets), tuple(missing))


@dataclass(frozen=True)
class ConditionalFit:
    names: tuple[str, ...]
    odds_ratios: tuple[Interval, ...]
    center: tuple[float, ...]
    scales: tuple[float, ...]
    log_likelihood: float
    sets: int


def matched_matrix(
    sets: Sequence[Match], names: Sequence[str]
) -> tuple[list[FloatVector], FloatVector, FloatVector]:
    if not sets or not names or set(names) - {"drift", "volume"} or len(names) != len(set(names)):
        raise ValueError("invalid matched regression input")
    matrices = []
    for group in sets:
        members = (group.case, *group.controls)
        if group.case.label != 1 or not group.controls or any(r.label for r in group.controls):
            raise ValueError("each set needs one case and event-free controls")
        if len({r.subject for r in members}) != len(members):
            raise ValueError("repeated participant within a matched set")
        matrices.append(
            np.array([[getattr(r, n) for n in names] for r in members], dtype=np.float64)
        )
    pooled = np.concatenate(matrices)
    center = pooled.mean(axis=0)
    scale = pooled.std(axis=0, ddof=1)
    if np.any(scale < 1e-12):
        raise Undefined("a predictor has zero sample standard deviation")
    return [(m - center) / scale for m in matrices], center, scale


def conditional_terms(
    matrices: Sequence[FloatVector], beta: FloatVector
) -> tuple[float, FloatVector, FloatVector]:
    value = 0.0
    gradient = np.zeros(len(beta))
    information = np.zeros((len(beta), len(beta)))
    for x in matrices:
        eta = x @ beta
        weight = softmax(eta)
        mean = weight @ x
        centered = x - mean
        value += float(logsumexp(eta) - eta[0])
        gradient += mean - x[0]
        information += centered.T @ (centered * weight[:, None])
    return value, gradient, information


def conditional_fit(
    sets: Sequence[Match], names: Sequence[str], confidence: float = 0.95
) -> ConditionalFit:
    matrices, center, scale = matched_matrix(sets, names)

    def objective(beta: FloatVector) -> tuple[float, FloatVector]:
        value, gradient, _ = conditional_terms(matrices, beta)
        return value, gradient

    fit = minimize(objective, np.zeros(len(names)), jac=True, method="BFGS", options={"gtol": 1e-8})
    value, grad, information = conditional_terms(matrices, fit.x)
    if not fit.success and max(abs(grad)) > 1e-6:
        raise Undefined("conditional logistic regression did not converge")
    eig = np.linalg.eigvalsh(information)
    if eig.min() < 1e-7 or not np.isfinite(fit.x).all():
        raise Undefined("matched regression information is singular or separated")
    se = np.sqrt(np.diag(np.linalg.inv(information)))
    half = z_level(confidence) * se
    intervals = []
    for coefficient, margin in zip(fit.x, half, strict=True):
        if max(abs(coefficient - margin), abs(coefficient + margin)) > 700:
            raise Undefined("unbounded odds interval")
        intervals.append(
            Interval(
                math.exp(coefficient),
                math.exp(coefficient - margin),
                math.exp(coefficient + margin),
            )
        )
    return ConditionalFit(
        tuple(names),
        tuple(intervals),
        tuple(center.tolist()),
        tuple(scale.tolist()),
        -value,
        len(sets),
    )
