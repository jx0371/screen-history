from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import numpy as np

from .discrimination import Interval, Undefined, auc, fixed_workload, kappa
from .readback import finite_number
from .records import RecordError, flag, integer, rows


class Reading(StrEnum):
    UNAIDED = "unaided"
    AIDED = "aided"
    MODEL = "model"


FIELDS = ("reader", "case", "site", "arm", "experienced", "event", "risk", "seconds", "density")


@dataclass(frozen=True)
class Observation:
    reader: int
    case: int
    site: str
    arm: Reading
    experienced: bool
    event: int
    risk: float
    seconds: float
    density: str


def load_readings(path: Path) -> list[Observation]:
    records = []
    for row in rows(path, FIELDS):
        risk = finite_number(row["risk"], "risk")
        seconds = finite_number(row["seconds"], "seconds")
        if not 0 <= risk <= 1 or seconds < 0:
            raise RecordError("invalid read score or duration")
        if row["density"] not in {"a", "b", "c", "d"} or row["site"] not in set("ABCDEF"):
            raise RecordError("invalid case descriptor")
        records.append(
            Observation(
                integer(row["reader"], "reader"),
                integer(row["case"], "case"),
                row["site"],
                Reading(row["arm"]),
                flag(row["experienced"], "experience"),
                int(flag(row["event"], "event")),
                risk,
                seconds,
                row["density"],
            )
        )
    return records


@dataclass(frozen=True)
class Crossed:
    readers: int
    cases: int
    events: int
    experienced: int
    missing_cells: int
    reader_imbalance: int
    case_imbalance: int
    model_disagreements: int


def crossed_design(records: Sequence[Observation]) -> Crossed:
    if not records:
        raise Undefined("no reader observations")
    cells = set()
    by_reader: dict[int, Counter[Reading]] = defaultdict(Counter)
    by_case: dict[int, Counter[Reading]] = defaultdict(Counter)
    outcomes: dict[int, tuple[str, int]] = {}
    experience: dict[int, bool] = {}
    model = defaultdict(set)
    for r in records:
        if (r.reader, r.case) in cells:
            raise RecordError("reader saw a case more than once")
        cells.add((r.reader, r.case))
        if outcomes.setdefault(r.case, (r.site, r.event)) != (r.site, r.event):
            raise RecordError("case descriptor differs across readers")
        if experience.setdefault(r.reader, r.experienced) != r.experienced:
            raise RecordError("experience changes within reader")
        by_reader[r.reader][r.arm] += 1
        by_case[r.case][r.arm] += 1
        if r.arm is Reading.MODEL:
            model[r.case].add(r.risk)

    def imbalance(groups: Sequence[Counter[Reading]]) -> int:
        return max(max(g[a] for a in Reading) - min(g[a] for a in Reading) for g in groups)

    return Crossed(
        len(by_reader),
        len(by_case),
        sum(e for _, e in outcomes.values()),
        sum(experience.values()),
        len(by_reader) * len(by_case) - len(cells),
        imbalance(list(by_reader.values())),
        imbalance(list(by_case.values())),
        sum(len(s) > 1 for s in model.values()),
    )


@dataclass(frozen=True)
class ReadSummary:
    reader: int
    arm: Reading
    cases: int
    events: int
    area: float | None
    sensitivity: float | None
    recall: float
    seconds: float


def reader_summaries(records: Sequence[Observation], recall: float = 0.035) -> list[ReadSummary]:
    crossed_design(records)
    groups = defaultdict(list)
    for record in records:
        groups[record.reader, record.arm].append(record)
    result = []
    for (reader, arm), group in sorted(groups.items()):
        labels = [r.event for r in group]
        scores = [r.risk for r in group]
        cut = fixed_workload(labels, scores, recall)
        area = auc(labels, scores) if len(set(labels)) == 2 else None
        sensitivity = cut.counts.sensitivity() if any(labels) else None
        result.append(
            ReadSummary(
                reader,
                arm,
                len(group),
                sum(labels),
                area,
                sensitivity,
                cut.counts.alerts(),
                float(np.mean([r.seconds for r in group])),
            )
        )
    return result


def reader_agreement(records: Sequence[Observation]) -> dict[tuple[int, int], float | None]:
    crossed_design(records)
    ratings: dict[int, dict[int, str]] = defaultdict(dict)
    for r in records:
        if r.arm is not Reading.MODEL:
            ratings[r.reader][r.case] = r.density
    pairs = {}
    for i, first in enumerate(sorted(ratings)):
        for second in sorted(ratings)[i + 1 :]:
            common = sorted(ratings[first].keys() & ratings[second].keys())
            try:
                agreement = (
                    kappa([ratings[first][n] for n in common], [ratings[second][n] for n in common])
                    if common
                    else None
                )
            except Undefined:
                agreement = None
            pairs[first, second] = agreement
    return pairs


@dataclass(frozen=True)
class ReaderContrast:
    difference: Interval
    paired_readers: int
    usable_resamples: int
    requested: int


def paired_reader_contrast(
    records: Sequence[Observation],
    first: Reading,
    second: Reading,
    repeats: int,
    seed: int,
    confidence: float = 0.95,
) -> ReaderContrast:
    crossed_design(records)
    if first == second or repeats < 2 or not 0 < confidence < 1:
        raise ValueError("invalid reader contrast settings")
    by_reader: dict[int, dict[Reading, list[Observation]]] = defaultdict(lambda: defaultdict(list))
    by_site: dict[str, set[int]] = defaultdict(set)
    for r in records:
        by_reader[r.reader][r.arm].append(r)
        by_site[r.site].add(r.case)
    base = {case: 1 for group in by_site.values() for case in group}

    def area(group: Sequence[Observation], counts: dict[int, int]) -> float:
        y = np.repeat([r.event for r in group], [counts.get(r.case, 0) for r in group])
        s = np.repeat([r.risk for r in group], [counts.get(r.case, 0) for r in group])
        if len(np.unique(y)) < 2:
            raise Undefined("resample lacks an outcome class")
        return auc(y, s)

    eligible = []
    for reader, arms in sorted(by_reader.items()):
        if all(len({r.event for r in arms[arm]}) == 2 for arm in (first, second)):
            eligible.append(reader)
    if not eligible:
        raise Undefined("no reader has paired, estimable arms")

    def difference(counts: dict[int, int]) -> float:
        effects = []
        for reader in eligible:
            arms = by_reader[reader]
            effects.append(area(arms[first], counts) - area(arms[second], counts))
        return float(np.mean(effects))

    point = difference(base)
    random = np.random.default_rng(seed)
    samples = []
    strata = [sorted(group) for _, group in sorted(by_site.items())]
    for _ in range(repeats):
        weights: Counter[int] = Counter()
        for cases in strata:
            weights.update(random.choice(cases, len(cases), replace=True).tolist())
        try:
            samples.append(difference(weights))
        except Undefined:
            continue
    if len(samples) < 2:
        raise Undefined("reader bootstrap has too few identifiable resamples")
    tail = (1 - confidence) / 2
    low, high = np.quantile(samples, [tail, 1 - tail])
    return ReaderContrast(
        Interval(point, float(low), float(high)), len(eligible), len(samples), repeats
    )
