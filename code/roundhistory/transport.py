from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .discrimination import Undefined, auc, confusion, delong, wilson
from .records import Arm, RecordError
from .scorebook import Score, identified


@dataclass(frozen=True)
class SiteProfile:
    site: str
    rounds: int
    participants: int
    rounds_per_participant: float
    events: int
    density_d: int
    at_least_two_priors: int
    age_quartiles: tuple[float, float, float]
    first_year: int
    last_year: int
    scanner_counts: dict[int, int]


def profiles(records: Sequence[Score]) -> list[SiteProfile]:
    if len({r.key for r in records}) != len(records):
        raise RecordError("cohort profile requires one row per round")
    local = defaultdict(list)
    for r in records:
        local[r.site].append(r)
    result = []
    for site, group in sorted(local.items()):
        seen = {r.subject for r in group}
        years = [date.fromordinal(r.day).year for r in group]
        q1, q2, q3 = np.quantile([r.age for r in group], [0.25, 0.5, 0.75])
        result.append(
            SiteProfile(
                site,
                len(group),
                len(seen),
                len(group) / len(seen),
                sum(r.event for r in group),
                sum(r.density == "d" for r in group),
                sum(r.priors >= 2 for r in group),
                (float(q1), float(q2), float(q3)),
                min(years),
                max(years),
                dict(Counter(r.scanner for r in group)),
            )
        )
    return result


@dataclass(frozen=True)
class DensityAgeFit:
    age_mean: float
    age_sd: float
    volume_mean: float
    volume_sd: float
    intercept: float
    age_coefficient: float
    volume_coefficient: float
    used: int
    missing_volume: int


def fit_density_age(records: Sequence[Score]) -> DensityAgeFit:
    if any(r.arm is not Arm.DEVELOPMENT for r in records):
        raise RecordError("clinical baseline fits only development rounds")
    if len({r.key for r in records}) != len(records):
        raise RecordError("duplicate development round in clinical baseline")
    available = [r for r in records if r.volume is not None]
    if len(available) < 4 or len({r.event for r in available}) != 2:
        raise Undefined("insufficient resolved development outcomes")
    age = np.asarray([r.age for r in available], dtype=np.float64)
    volume = np.asarray([r.volume for r in available], dtype=np.float64)
    y = np.array([r.event for r in available])
    mean_age, sd_age = float(age.mean()), float(age.std(ddof=1))
    mean_volume, sd_volume = float(volume.mean()), float(volume.std(ddof=1))
    if min(sd_age, sd_volume) <= 0 or not np.isfinite(volume).all():
        raise Undefined("constant or missing clinical covariate")
    design = np.column_stack(
        [np.ones(len(y)), (age - mean_age) / sd_age, (volume - mean_volume) / sd_volume]
    )
    if np.linalg.matrix_rank(design) < 3:
        raise Undefined("age and volumetric density are collinear")

    def loss(beta: np.ndarray) -> tuple[float, np.ndarray]:
        value = design @ beta
        log_likelihood = y * value - np.logaddexp(0, value)
        gradient = design.T @ (expit(value) - y)
        return -float(log_likelihood.sum()), gradient

    fit = minimize(loss, np.zeros(3), method="BFGS", jac=True, options={"gtol": 1e-8})
    eta = design @ fit.x
    fitted = expit(eta)
    if not fit.success and np.max(np.abs(fit.jac)) > 1e-6:
        raise Undefined("density and age baseline did not converge")
    fisher = design.T @ (design * (fitted * (1 - fitted))[:, None])
    if np.linalg.eigvalsh(fisher).min() < 1e-7 or np.min(eta[y == 1]) >= np.max(eta[y == 0]):
        raise Undefined("density and age model is separated")
    return DensityAgeFit(
        mean_age,
        sd_age,
        mean_volume,
        sd_volume,
        float(fit.x[0]),
        float(fit.x[1]),
        float(fit.x[2]),
        len(y),
        len(records) - len(y),
    )


def clinical_comparison(fit: DensityAgeFit, records: Sequence[Score]) -> dict[str, Any]:
    from dataclasses import replace

    if any(r.arm is Arm.DEVELOPMENT for r in records):
        raise RecordError("clinical comparison requires an assessment block")
    predicted = []
    for r in records:
        if r.volume is None:
            continue
        age = (r.age - fit.age_mean) / fit.age_sd
        volume = (r.volume - fit.volume_mean) / fit.volume_sd
        estimate = float(
            expit(fit.intercept + age * fit.age_coefficient + volume * fit.volume_coefficient)
        )
        predicted.append(replace(r, risk=estimate, method="density_age"))
    values = [r.risk for r in predicted]
    outcomes = [r.event for r in predicted]
    return {
        "available": len(records),
        "scored": len(values),
        "missing_volume": len(records) - len(values),
        "auc": identified(lambda: auc(outcomes, values)) if values else None,
        "interval": identified(lambda: delong(outcomes, values)) if values else None,
    }


def threshold_perturbation(
    records: Sequence[Score], reference: float, alternatives: Sequence[float]
) -> list[dict[str, Any]]:
    if not records:
        raise Undefined("threshold comparison needs resolved outcomes")
    y = [r.event for r in records]
    risk = [r.risk for r in records]
    baseline = confusion(y, risk, reference)
    comparisons = []
    for value in alternatives:
        alt = confusion(y, risk, value)
        transitions = Counter((a >= reference, a >= value) for a in risk)
        sensitivity = identified(alt.sensitivity)
        baseline_sens = identified(baseline.sensitivity)
        comparisons.append(
            {
                "threshold": value,
                "unchanged_positive": transitions[True, True],
                "new_alerts": transitions[False, True],
                "withdrawn_alerts": transitions[True, False],
                "additional_alerts_per_thousand": 1000 * (alt.alerts() - baseline.alerts()),
                "sensitivity_change_pp": (
                    100 * (sensitivity - baseline_sens)
                    if sensitivity is not None and baseline_sens is not None
                    else None
                ),
                "net_benefit": alt.benefit(value),
            }
        )
    return comparisons


def leave_site_out_figures(records: Sequence[Score], threshold: float) -> list[dict[str, Any]]:
    groups = sorted({r.site for r in records})
    if len(groups) < 2:
        return []
    summaries = []
    for site in groups:
        remaining = [r for r in records if r.site != site]
        y = [r.event for r in remaining]
        scores = [r.risk for r in remaining]
        table = confusion(y, scores, threshold)
        summaries.append(
            {
                "omitted_site": site,
                "remaining_rounds": len(remaining),
                "remaining_events": sum(y),
                "auc": identified(lambda: auc(y, scores)),
                "sensitivity": identified(table.sensitivity),
                "alert_fraction": table.alerts(),
            }
        )
    return summaries


def era_comparison(group: Sequence[Score], split_year: int, threshold: float) -> dict[str, Any]:
    if not 1900 <= split_year <= 2200:
        raise ValueError("invalid evaluation era boundary")
    periods: dict[str, list[Score]] = {"earlier": [], "later": []}
    for r in group:
        period = "earlier" if date.fromordinal(r.day).year < split_year else "later"
        periods[period].append(r)
    measured: dict[str, Any] = {}
    for period, rows in periods.items():
        if not rows:
            measured[period] = None
            continue
        y = [r.event for r in rows]
        s = [r.risk for r in rows]
        table = confusion(y, s, threshold)
        measured[period] = {
            "n": len(rows),
            "prevalence": wilson(sum(y), len(y)),
            "auc": identified(lambda: auc(y, s)),
            "sensitivity": identified(table.sensitivity),
            "alerts": table.tp + table.fp,
        }
    return measured


def transport_report(
    records: Sequence[Score], reference: str, threshold: float, split_year: int
) -> dict[str, Any]:
    selected = [r for r in records if r.method == reference]
    if not selected:
        raise Undefined("reference method absent from score table")
    groups: dict[Arm, list[Score]] = defaultdict(list)
    for item in selected:
        groups[item.arm].append(item)
    development = groups.get(Arm.DEVELOPMENT, [])
    clinical = identified(lambda: fit_density_age(development))
    per_block = {}
    for arm, group in sorted(groups.items()):
        comparisons = (
            None
            if clinical is None or arm is Arm.DEVELOPMENT
            else clinical_comparison(clinical, group)
        )
        per_block[arm] = {
            "clinical_baseline": comparisons,
            "cohort": profiles(group),
            "threshold_perturbation": threshold_perturbation(group, threshold, [0.015, 0.02]),
            "omit_evaluation_site": leave_site_out_figures(group, threshold),
            "era_counts": era_comparison(group, split_year, threshold),
        }
    return {
        "reference": reference,
        "era_boundary": split_year,
        "density_age_development": clinical,
        "blocks": per_block,
    }
