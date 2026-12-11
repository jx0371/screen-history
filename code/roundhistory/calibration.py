from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .discrimination import FloatVector, Interval, Undefined, paired_arrays, wilson, z_level


@dataclass(frozen=True)
class ReliabilityBin:
    ordinal: int
    size: int
    events: int
    minimum: float
    maximum: float
    predicted: float
    observed: Interval


def reliability(
    labels: Sequence[float] | np.ndarray, scores: Sequence[float] | np.ndarray, bins: int = 10
) -> list[ReliabilityBin]:
    y, s = paired_arrays(labels, scores)
    if bins < 1:
        raise ValueError("bin count must be positive")
    edges = np.unique(np.quantile(s, np.arange(1, bins) / bins))
    groups = np.searchsorted(edges, s, side="left")
    result: list[ReliabilityBin] = []
    for group in np.unique(groups):
        keep = groups == group
        pred = s[keep]
        events = int(y[keep].sum())
        result.append(
            ReliabilityBin(
                len(result) + 1,
                len(pred),
                events,
                float(pred.min()),
                float(pred.max()),
                float(pred.mean()),
                wilson(events, len(pred)),
            )
        )
    return result


def mean_absolute_gap(bins: Sequence[ReliabilityBin]) -> float:
    if not bins:
        raise Undefined("empty reliability table")
    gaps = [abs(item.observed.estimate - item.predicted) for item in bins]
    return float(np.mean(gaps))


@dataclass(frozen=True)
class Recalibration:
    intercept: Interval
    slope: Interval
    log_likelihood: float
    used: int
    boundary_clipped: int


def mle_calibration(
    labels: Sequence[float] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    epsilon: float = 1e-7,
    confidence: float = 0.95,
) -> Recalibration:
    y, s = paired_arrays(labels, scores)
    if not 0 < epsilon < 0.5:
        raise ValueError("invalid boundary correction")
    if len(np.unique(y)) < 2:
        raise Undefined("calibration regression requires both outcomes")
    x = np.clip(s, epsilon, 1 - epsilon)
    predictor = np.log(x) - np.log1p(-x)
    if np.ptp(predictor) == 0:
        raise Undefined("constant scores cannot identify a slope")
    positive, negative = predictor[y == 1], predictor[y == 0]
    if positive.min() >= negative.max() or negative.min() >= positive.max():
        raise Undefined("separation in calibration regression")
    design = np.column_stack((np.ones(len(x)), predictor))

    def objective(beta: FloatVector) -> tuple[float, FloatVector]:
        eta = design @ beta
        value = np.logaddexp(0, eta) - y * eta
        return float(value.sum()), design.T @ (expit(eta) - y)

    fit = minimize(objective, [0.0, 1.0], jac=True, method="BFGS", options={"gtol": 1e-7})
    if not fit.success and max(abs(fit.jac)) > 1e-5:
        raise Undefined("calibration regression did not converge")
    risk = expit(design @ fit.x)
    fisher = design.T @ (design * (risk * (1 - risk))[:, None])
    if np.linalg.matrix_rank(fisher) < 2:
        raise Undefined("singular calibration information")
    error = np.sqrt(np.diag(np.linalg.inv(fisher))) * z_level(confidence)

    def band(i: int) -> Interval:
        estimate = float(fit.x[i])
        return Interval(estimate, estimate - float(error[i]), estimate + float(error[i]))

    return Recalibration(band(0), band(1), -float(fit.fun), len(y), int((x != s).sum()))


@dataclass(frozen=True)
class BrierParts:
    overall: float
    reliability: float
    resolution: float
    uncertainty: float
    grouping_residual: float


def brier_parts(
    labels: Sequence[float] | np.ndarray, scores: Sequence[float] | np.ndarray, bins: int = 10
) -> BrierParts:
    y, s = paired_arrays(labels, scores)
    table = reliability(y, s, bins)
    prevalence = float(y.mean())
    overall = float(np.mean((y - s) ** 2))
    rel = sum(b.size * (b.predicted - b.observed.estimate) ** 2 for b in table) / len(s)
    res = sum(b.size * (b.observed.estimate - prevalence) ** 2 for b in table) / len(s)
    unc = prevalence * (1 - prevalence)
    return BrierParts(overall, rel, res, unc, overall - (rel - res + unc))
