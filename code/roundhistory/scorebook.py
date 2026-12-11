from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

from .calibration import brier_parts, mean_absolute_gap, mle_calibration, reliability
from .discrimination import (
    Undefined,
    auc,
    confusion,
    decision_curve,
    delong,
    fixed_specificity,
    interaction,
    site_spread,
    stratified_difference,
    wilson,
)
from .matching import Candidate, conditional_fit, match_controls
from .readback import finite_number
from .records import Arm, RecordError, day_value, flag, integer, rows

SCORE_FIELDS = (
    "site",
    "round",
    "subject",
    "arm",
    "method",
    "index_day",
    "age",
    "density",
    "priors",
    "event",
    "event_days",
    "risk",
    "change",
    "volume",
    "scanner",
)
T = TypeVar("T")


def identified(fn: Callable[[], T]) -> T | None:
    try:
        return fn()
    except Undefined:
        return None


@dataclass(frozen=True)
class Score:
    site: str
    number: int
    subject: int
    arm: Arm
    method: str
    day: int
    age: int
    density: str
    priors: int
    event: int
    event_days: int | None
    risk: float
    change: float | None
    volume: float | None
    scanner: int

    @property
    def key(self) -> tuple[str, int]:
        return self.site, self.number

    def descriptor(self) -> tuple[Any, ...]:
        return (
            self.subject,
            self.arm,
            self.day,
            self.age,
            self.density,
            self.priors,
            self.event,
            self.event_days,
            self.scanner,
        )


def load_scores(path: Path) -> list[Score]:
    result = []
    identities: dict[tuple[str, int], tuple[Any, ...]] = {}
    methods = set()
    for row in rows(path, SCORE_FIELDS):
        site = row["site"]
        arm = Arm(row["arm"])
        risk = finite_number(row["risk"], "risk")
        event = int(flag(row["event"], "event"))
        days = integer(row["event_days"], "event days", 1) if row["event_days"] else None
        if (event == 1) != (days is not None):
            raise RecordError("diagnostic delay required only for events")
        if days is not None and days > 731:
            raise RecordError("event falls outside the 24-month endpoint")
        if site not in set("ABCDEF") or row["density"] not in set("abcd") or not 0 <= risk <= 1:
            raise RecordError("invalid score metadata")
        if arm is Arm.OUTSIDE or not row["method"].strip():
            raise RecordError("missing evaluation arm or method")
        if arm in {Arm.DEVELOPMENT, Arm.VALIDATION, Arm.TEMPORAL} and site not in set("ABCD"):
            raise RecordError("development role reserved for internal sites")
        if arm is Arm.EXTERNAL and site not in set("EF"):
            raise RecordError("external role reserved for external sites")
        if arm is Arm.FORWARD and site not in set("ABDF"):
            raise RecordError("forward site outside protocol")
        item = Score(
            site,
            integer(row["round"], "round"),
            integer(row["subject"], "subject"),
            arm,
            row["method"],
            day_value(row["index_day"], "index day").toordinal(),
            integer(row["age"], "age"),
            row["density"],
            integer(row["priors"], "priors"),
            event,
            days,
            risk,
            finite_number(row["change"], "change") if row["change"] else None,
            finite_number(row["volume"], "volume") if row["volume"] else None,
            integer(row["scanner"], "scanner"),
        )
        if identities.setdefault(item.key, item.descriptor()) != item.descriptor():
            raise RecordError("round metadata differs between model arms")
        identity = item.key, item.method
        if identity in methods:
            raise RecordError("duplicate model score for round")
        methods.add(identity)
        result.append(item)
    return result


def summary(group: Sequence[Score], threshold: float) -> dict[str, Any]:
    y = [item.event for item in group]
    s = [item.risk for item in group]
    if not group:
        raise Undefined("empty assessment block")
    counts = confusion(y, s, threshold)
    deciles = reliability(y, s)
    return {
        "rounds": len(group),
        "events": sum(y),
        "prevalence": wilson(sum(y), len(y)),
        "auc": identified(lambda: auc(y, s)),
        "delong": identified(lambda: delong(y, s)),
        "operating_point": threshold,
        "counts": counts,
        "sensitivity": identified(lambda: wilson(counts.tp, counts.tp + counts.fn)),
        "specificity": identified(lambda: wilson(counts.tn, counts.tn + counts.fp)),
        "ppv": identified(lambda: wilson(counts.tp, counts.tp + counts.fp)),
        "npv": identified(lambda: wilson(counts.tn, counts.tn + counts.fn)),
        "alerts_per_thousand": 1000 * counts.alerts(),
        "calibration": identified(lambda: mle_calibration(y, s)),
        "deciles": deciles,
        "mean_absolute_decile_error": mean_absolute_gap(deciles),
        "brier_components": brier_parts(y, s),
        "decision_curve": decision_curve(y, s, [0.01, 0.015, threshold, 0.02, 0.03, 0.04, 0.05]),
    }


def arm_reports(records: Sequence[Score], threshold: float) -> list[dict[str, Any]]:
    groups: dict[tuple[Arm, str], list[Score]] = defaultdict(list)
    for r in records:
        groups[r.arm, r.method].append(r)
    result = []
    for (arm, method), group in sorted(groups.items()):
        sites: dict[str, list[Score]] = defaultdict(list)
        for r in group:
            sites[r.site].append(r)
        local = {site: summary(sample, threshold) for site, sample in sorted(sites.items())}
        values = {s: v["auc"] for s, v in local.items() if v["auc"] is not None}
        spread = identified(lambda: site_spread(values)) if len(values) == len(sites) else None
        result.append(
            {
                "block": arm,
                "method": method,
                "overall": summary(group, threshold),
                "sites": local,
                "spread_pp": spread,
            }
        )
    return result


def align(reference: Sequence[Score], other: Sequence[Score]) -> list[tuple[Score, Score]]:
    first = {s.key: s for s in reference}
    second = {s.key: s for s in other}
    if (
        not first
        or first.keys() != second.keys()
        or len(first) != len(reference)
        or len(second) != len(other)
    ):
        raise RecordError("paired comparison requires identical unique round keys")
    pairs = []
    for key in sorted(first):
        a, b = first[key], second[key]
        if a.descriptor() != b.descriptor():
            raise RecordError("paired scores disagree on case metadata")
        pairs.append((a, b))
    return pairs


def comparison(
    reference: Sequence[Score],
    other: Sequence[Score],
    threshold: float,
    repeats: int,
    seed: int,
    margin: float,
) -> dict[str, Any]:
    pairs = align(reference, other)
    y = [a.event for a, _ in pairs]
    first = [a.risk for a, _ in pairs]
    second = [b.risk for _, b in pairs]
    sites = [a.site for a, _ in pairs]
    ref = confusion(y, first, threshold)
    diff = stratified_difference(y, first, second, sites, repeats, seed)
    matched = fixed_specificity(y, second, ref.specificity())
    return {
        "reference": reference[0].method,
        "comparator": other[0].method,
        "paired_rounds": len(pairs),
        "auc_difference": diff,
        "absolute_point_difference_at_least_margin": abs(diff.interval.estimate) >= margin,
        "reference_specificity": ref.specificity(),
        "reference_sensitivity": ref.sensitivity(),
        "comparator_specificity": matched.counts.specificity(),
        "comparator_sensitivity": matched.counts.sensitivity(),
    }


def subgroup_areas(group: Sequence[Score]) -> dict[str, Any]:
    groups: dict[str, list[Score]] = defaultdict(list)
    for item in group:
        groups[f"density_{item.density}"].append(item)
        groups["age_under_55" if item.age < 55 else "age_at_least_55"].append(item)
        groups["at_least_two_priors" if item.priors >= 2 else "one_or_fewer_priors"].append(item)
        groups[f"scanner_{item.scanner}"].append(item)
    return {
        key: {
            "rounds": len(g),
            "events": sum(r.event for r in g),
            "auc": identified(lambda: auc([s.event for s in g], [s.risk for s in g])),
        }
        for key, g in sorted(groups.items())
    }


def horizon_profile(group: Sequence[Score]) -> list[dict[str, Any]]:
    from datetime import date

    from .records import calendar_shift

    output = []
    for start in (0, 6, 12, 18):
        selected = []
        for row in group:
            day = date.fromordinal(row.day)
            low = (calendar_shift(day, start) - day).days
            high = (calendar_shift(day, start + 6) - day).days
            if row.event == 0 or (row.event_days is not None and low < row.event_days <= high):
                selected.append(row)
        y = [r.event for r in selected]
        s = [r.risk for r in selected]
        output.append(
            {
                "start_month": start,
                "end_month": start + 6,
                "events": sum(y),
                "controls": len(y) - sum(y),
                "auc": identified(lambda: auc(y, s)) if selected else None,
            }
        )
    return output


def association(group: Sequence[Score], age_band: int, controls: int, seed: int) -> dict[str, Any]:
    candidates = []
    identities = set()
    for r in group:
        if r.arm is not Arm.DEVELOPMENT:
            raise RecordError("nested case-control sampling requires development rounds")
        if r.key in identities:
            raise RecordError("association needs one exposure per round")
        identities.add(r.key)
        if r.change is not None and r.volume is not None:
            candidates.append(
                Candidate(
                    r.site,
                    r.number,
                    r.subject,
                    r.day,
                    r.age,
                    r.density,
                    r.priors,
                    r.event,
                    r.change,
                    r.volume,
                )
            )
    matched = match_controls(candidates, age_band, seed, controls)
    fits = {}
    for names in (("drift",), ("volume",), ("drift", "volume")):
        fits["+".join(names)] = (
            identified(lambda: conditional_fit(matched.sets, names)) if matched.sets else None
        )
    return {
        "available": len(group),
        "complete_covariates": len(candidates),
        "matched_cases": len(matched.sets),
        "unmatched_cases": len(matched.unmatched),
        "conditional_models": fits,
    }


def ablation_table(records: Sequence[Score], reference: str, margin: float) -> dict[str, Any]:
    arms: dict[str, list[Score]] = defaultdict(list)
    for r in records:
        if r.arm is Arm.TEMPORAL:
            arms[r.method].append(r)
    if reference not in arms:
        raise Undefined("temporal reference scores absent")
    areas = {}
    slopes = {}
    for method, group in sorted(arms.items()):
        align(arms[reference], group)
        y = [r.event for r in group]
        s = [r.risk for r in group]
        areas[method] = auc(y, s)
        cal = identified(lambda: mle_calibration(y, s))
        slopes[method] = cal.slope.estimate if cal else None
    rows_out = []
    for method, value in areas.items():
        difference = value - areas[reference]
        rows_out.append(
            {
                "method": method,
                "auc": value,
                "change_pp": 100 * difference,
                "slope": slopes[method],
                "absolute_change_at_least_margin": abs(difference) >= margin,
            }
        )
    variants = [reference, "fixed_step", "one_tissue", "fixed_step_one_tissue"]
    synergy = (
        identified(lambda: interaction(*(areas[m] for m in variants)))
        if all(m in areas for m in variants)
        else None
    )
    return {"temporal": rows_out, "joint_over_additive_loss": synergy}
