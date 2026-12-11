from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path

import numpy as np

from .discrimination import Counts, Interval, Undefined, confusion, wilson
from .records import FORWARD_SITES, RecordError, flag, integer, rows


class Retrieval(StrEnum):
    SCORED = "scored"
    MISSING_PRIOR = "missing_prior"
    LINK_FAILURE = "link_failure"


LOG_FIELDS = (
    "site",
    "round",
    "density",
    "retrieved",
    "stored",
    "version",
    "risk",
    "alert",
    "retrieval",
    "event",
)
REVIEW_FIELDS = (
    "site",
    "round",
    "reviewer_1",
    "reviewer_2",
    "opened",
    "under_review",
    "original",
    "adjudicated",
    "delay_days",
    "additional_seconds",
    "ultrasounds",
    "biopsies",
)


def timestamp(text: str) -> datetime:
    value = datetime.fromisoformat(text)
    if value.tzinfo is None or value.utcoffset() is None:
        raise RecordError("timestamp must specify a timezone")
    return value


def finite_number(text: str, field: str) -> float:
    try:
        value = float(text)
    except ValueError as error:
        raise RecordError(f"{field} must be numeric") from error
    if not math.isfinite(value):
        raise RecordError(f"{field} must be finite")
    return value


@dataclass(frozen=True)
class Entry:
    site: str
    number: int
    density: str
    retrieved: datetime
    stored: datetime | None
    version: str
    risk: float | None
    alert: bool | None
    retrieval: Retrieval
    event: int | None

    @property
    def key(self) -> tuple[str, int]:
        return self.site, self.number

    @property
    def latency(self) -> float | None:
        if self.stored is None:
            return None
        return (self.stored - self.retrieved).total_seconds()

    def validate(self, threshold: float) -> None:
        if (
            self.site not in FORWARD_SITES
            or self.density not in {"c", "d"}
            or self.event not in {0, 1, None}
        ):
            raise RecordError("invalid forward cohort entry")
        if self.retrieval is not Retrieval.SCORED:
            if any(v is not None for v in (self.stored, self.risk, self.alert)) or self.version:
                raise RecordError("unscored round contains score fields")
            return
        if self.risk is None or not 0 <= self.risk <= 1 or self.alert is None:
            raise RecordError("missing or invalid stored probability")
        if not self.version or self.latency is None or self.latency < 0:
            raise RecordError("invalid model version or timestamp order")
        if self.alert != (self.risk >= threshold):
            raise RecordError("logged flag differs from fixed threshold")


def load_log(path: Path, threshold: float) -> list[Entry]:
    if not 0 < threshold < 1:
        raise ValueError("threshold must lie inside the probability scale")
    entries = []
    keys = set()
    for row in rows(path, LOG_FIELDS):
        entry = Entry(
            row["site"],
            integer(row["round"], "round"),
            row["density"],
            timestamp(row["retrieved"]),
            timestamp(row["stored"]) if row["stored"] else None,
            row["version"],
            finite_number(row["risk"], "risk") if row["risk"] else None,
            flag(row["alert"], "alert") if row["alert"] else None,
            Retrieval(row["retrieval"]),
            int(flag(row["event"], "event")) if row["event"] else None,
        )
        entry.validate(threshold)
        if entry.key in keys:
            raise RecordError("duplicate forward round")
        keys.add(entry.key)
        entries.append(entry)
    return sorted(entries, key=lambda e: (e.retrieved, e.site, e.number))


@dataclass(frozen=True)
class Coverage:
    offered: int
    scored: int
    missing_prior: int
    link_failure: int
    evaluable: int
    censored_scored: int
    alerts: int
    unseen_events: int
    interval: Interval
    alert_rate: Interval | None
    alert_table: Counts
    median_seconds: float | None
    p95_seconds: float | None


def coverage(entries: Sequence[Entry], threshold: float) -> Coverage:
    if not entries:
        raise Undefined("coverage requires offered rounds")
    for entry in entries:
        entry.validate(threshold)
    if len({e.key for e in entries}) != len(entries):
        raise RecordError("duplicate round in coverage denominator")
    retrieval = Counter(e.retrieval for e in entries)
    scored = [e for e in entries if e.retrieval is Retrieval.SCORED]
    alerts = sum(bool(e.alert) for e in scored)
    evaluated = [e for e in scored if e.event is not None]
    times = [e.latency for e in scored if e.latency is not None]
    table = Counts(0, 0, 0, 0)
    if evaluated:
        table = confusion(
            [int(e.event) for e in evaluated if e.event is not None],
            [float(e.risk) for e in evaluated if e.risk is not None],
            threshold,
        )
    outside = sum(e.event == 1 for e in entries if e.retrieval is not Retrieval.SCORED)
    return Coverage(
        len(entries),
        len(scored),
        retrieval[Retrieval.MISSING_PRIOR],
        retrieval[Retrieval.LINK_FAILURE],
        len(evaluated),
        len(scored) - len(evaluated),
        alerts,
        outside,
        wilson(len(scored), len(entries)),
        wilson(alerts, len(scored)) if scored else None,
        table,
        float(np.median(times)) if times else None,
        float(np.quantile(times, 0.95)) if times else None,
    )


def hist_distance(first: Sequence[float], second: Sequence[float], edges: Sequence[float]) -> float:
    grid = np.asarray(edges, dtype=np.float64)
    if len(grid) < 2 or grid[0] != 0 or grid[-1] != 1 or not np.all(np.diff(grid) > 0):
        raise ValueError("histogram edges must increase from zero to one")

    def frequencies(samples: Sequence[float]) -> np.ndarray:
        data = np.asarray(samples, dtype=np.float64)
        if data.ndim != 1 or not len(data) or not np.all((data >= 0) & (data <= 1)):
            raise ValueError("invalid score distribution")
        counts, _ = np.histogram(data, grid)
        return counts / len(data)

    return float(np.abs(frequencies(first) - frequencies(second)).sum() / 2)


@dataclass(frozen=True)
class DriftWindow:
    site: str
    first: int
    last: int
    distance: float
    over_trigger: bool


def drift_windows(
    entries: Sequence[Entry], width: int, edges: Sequence[float], trigger: float, stride: int = 1
) -> Iterator[DriftWindow]:
    if width < 1 or stride < 1 or not 0 <= trigger <= 1:
        raise ValueError("invalid monitoring window settings")
    groups: dict[str, list[Entry]] = defaultdict(list)
    for entry in entries:
        if entry.risk is not None:
            groups[entry.site].append(entry)
    for site, local in sorted(groups.items()):
        local.sort(key=lambda e: (e.stored, e.number))
        risks = [e.risk for e in local if e.risk is not None]
        for start in range(0, len(risks) - 2 * width + 1, stride):
            mid = start + width
            stop = mid + width
            distance = hist_distance(risks[start:mid], risks[mid:stop], edges)
            yield DriftWindow(
                site, local[mid].number, local[stop - 1].number, distance, distance > trigger
            )


class Plan(StrEnum):
    ROUTINE = "routine"
    SHORT = "short"
    IMMEDIATE = "immediate"


@dataclass(frozen=True)
class Review:
    site: str
    number: int
    reviewer_pair: tuple[int, int]
    opened: bool
    under_review: bool
    original: Plan
    adjudicated: Plan
    delay_days: float | None
    extra_seconds: float
    ultrasounds: int
    biopsies: int

    @property
    def key(self) -> tuple[str, int]:
        return self.site, self.number


def load_reviews(path: Path) -> list[Review]:
    result = []
    for row in rows(path, REVIEW_FIELDS):
        reviewers = integer(row["reviewer_1"], "reviewer"), integer(row["reviewer_2"], "reviewer")
        if reviewers[0] == reviewers[1]:
            raise RecordError("two independent review codes required")
        seconds = finite_number(row["additional_seconds"], "additional seconds")
        delay = finite_number(row["delay_days"], "delay days") if row["delay_days"] else None
        if seconds < 0 or (delay is not None and delay < 0):
            raise RecordError("negative read-back duration")
        result.append(
            Review(
                row["site"],
                integer(row["round"], "round"),
                reviewers,
                flag(row["opened"], "opened"),
                flag(row["under_review"], "under review"),
                Plan(row["original"]),
                Plan(row["adjudicated"]),
                delay,
                seconds,
                integer(row["ultrasounds"], "ultrasound count"),
                integer(row["biopsies"], "biopsy count"),
            )
        )
    return result


@dataclass(frozen=True)
class Audit:
    scored: int
    alerts: int
    reviewed: int
    missing_reviews: int
    opened_fraction: float
    already_followed_fraction: float
    changed_fraction: float
    short_per_thousand: float
    immediate_per_thousand: float
    ultrasound_per_thousand: float
    biopsy_per_thousand: float
    minutes_per_alert_reviewed: float
    observed_minutes_per_thousand: float
    median_change_days: float | None


def readback(entries: Sequence[Entry], reviews: Sequence[Review]) -> Audit:
    alerts = {e.key for e in entries if e.alert}
    scored = sum(e.retrieval is Retrieval.SCORED for e in entries)
    if not reviews or not scored:
        raise Undefined("read-back requires reviewed alerts and scored rounds")
    keys = {r.key for r in reviews}
    if len(keys) != len(reviews) or keys - alerts:
        raise RecordError("reviews must be unique adjudications of logged alerts")
    counts = Counter((r.original, r.adjudicated) for r in reviews)
    changed = sum(n for (a, b), n in counts.items() if a != b)
    delays = [
        r.delay_days for r in reviews if r.original != r.adjudicated and r.delay_days is not None
    ]
    minutes = sum(r.extra_seconds for r in reviews) / 60
    scale = 1000 / scored
    return Audit(
        scored,
        len(alerts),
        len(reviews),
        len(alerts - keys),
        sum(r.opened for r in reviews) / len(reviews),
        sum(r.under_review for r in reviews) / len(reviews),
        changed / len(reviews),
        counts[Plan.ROUTINE, Plan.SHORT] * scale,
        counts[Plan.ROUTINE, Plan.IMMEDIATE] * scale,
        sum(r.ultrasounds for r in reviews) * scale,
        sum(r.biopsies for r in reviews) * scale,
        minutes / len(reviews),
        minutes * scale,
        float(np.median(delays)) if delays else None,
    )


@dataclass(frozen=True)
class Budget:
    annual_scored: int
    annual_hours: float
    annual_reading_cost: float
    cost_per_scored: float
    annual_short_visits: float


def reading_budget(audit: Audit, annual_scored: int, cost_per_minute: float) -> Budget:
    if annual_scored < 1 or not math.isfinite(cost_per_minute) or cost_per_minute < 0:
        raise ValueError("invalid annual volume or local unit cost")
    if audit.missing_reviews:
        raise Undefined("complete adjudication required to project reading time")
    minutes = audit.observed_minutes_per_thousand * annual_scored / 1000
    cost = minutes * cost_per_minute
    return Budget(
        annual_scored,
        minutes / 60,
        cost,
        cost / annual_scored,
        audit.short_per_thousand * annual_scored / 1000,
    )


@dataclass(frozen=True)
class SafetyComparison:
    recall: float
    ppv: float | None
    recall_above_limit: bool
    ppv_below_limit: bool | None


def compare_limits(summary: Coverage, max_recall: float, min_ppv: float) -> SafetyComparison:
    if not 0 <= max_recall <= 1 or not 0 <= min_ppv <= 1:
        raise ValueError("invalid audit limits")
    if summary.alert_rate is None:
        raise Undefined("no scored rounds")
    table = summary.alert_table
    recall = summary.alert_rate.estimate
    ppv = table.ppv() if table.tp + table.fp else None
    return SafetyComparison(
        recall, ppv, recall > max_recall, ppv < min_ppv if ppv is not None else None
    )
