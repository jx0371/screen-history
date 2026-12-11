from __future__ import annotations

import calendar
import csv
import hashlib
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from pathlib import Path


class RecordError(ValueError):
    """Input records violate the study schema."""


class Status(StrEnum):
    CASE = "event"
    CONTROL = "event_free"
    CENSORED = "censored"


class Arm(StrEnum):
    DEVELOPMENT = "development"
    VALIDATION = "validation"
    TEMPORAL = "temporal"
    EXTERNAL = "external"
    FORWARD = "forward"
    OUTSIDE = "outside"


def calendar_shift(day: date, months: int) -> date:
    year, offset = divmod(day.year * 12 + day.month - 1 + months, 12)
    month = offset + 1
    return date(year, month, min(day.day, calendar.monthrange(year, month)[1]))


def age_on(birth: date, screen: date) -> int:
    if birth > screen:
        raise RecordError("birth date follows screening date")
    return screen.year - birth.year - ((screen.month, screen.day) < (birth.month, birth.day))


def integer(text: str, field: str, minimum: int = 0) -> int:
    if not text.isascii() or not text.isdecimal():
        raise RecordError(f"{field} must be a non-negative integer")
    number = int(text)
    if number < minimum:
        raise RecordError(f"{field} falls below its minimum")
    return number


def flag(text: str, field: str) -> bool:
    if text not in {"0", "1"}:
        raise RecordError(f"{field} requires 0 or 1")
    return text == "1"


def day_value(text: str, field: str) -> date:
    try:
        result = date.fromisoformat(text)
    except ValueError as error:
        raise RecordError(f"{field} requires an ISO date") from error
    if result.isoformat() != text:
        raise RecordError(f"{field} requires YYYY-MM-DD")
    return result


def rows(path: Path, fields: Sequence[str]) -> Iterator[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader, [])
        if len(header) != len(set(header)) or set(header) != set(fields):
            raise RecordError("CSV header differs from the required fields")
        for line, values in enumerate(reader, 2):
            if len(values) != len(header):
                raise RecordError(f"incorrect column count at row {line}")
            yield dict(zip(header, values, strict=True))


SITES = frozenset("ABCDEF")
DEVELOPMENT_SITES = frozenset("ABCD")
EXTERNAL_SITES = frozenset("EF")
FORWARD_SITES = frozenset("ABDF")
ROUND_FIELDS = (
    "site",
    "subject",
    "round",
    "day",
    "age",
    "density",
    "negative",
    "previous_cancer",
    "available",
    "valid_link",
    "scanner",
)
OUTCOME_FIELDS = ("site", "round", "last_contact", "next_invitation", "diagnosis")


@dataclass(frozen=True, slots=True)
class Round:
    site: str
    subject: int
    number: int
    day: date
    age: int
    density: str
    negative: bool
    previous_cancer: bool
    available: bool
    valid_link: bool
    scanner: int

    @classmethod
    def read(cls, row: Mapping[str, str]) -> Round:
        site = row["site"]
        if site not in SITES:
            raise RecordError("unrecognised site code")
        density = row["density"]
        if density not in {"a", "b", "c", "d"}:
            raise RecordError("unrecognised density category")
        age = integer(row["age"], "age")
        if age > 120:
            raise RecordError("age outside schema range")
        return cls(
            site,
            integer(row["subject"], "subject"),
            integer(row["round"], "round"),
            day_value(row["day"], "day"),
            age,
            density,
            flag(row["negative"], "negative"),
            flag(row["previous_cancer"], "previous cancer"),
            flag(row["available"], "available"),
            flag(row["valid_link"], "valid link"),
            integer(row["scanner"], "scanner"),
        )

    @property
    def key(self) -> tuple[str, int]:
        return self.site, self.number


@dataclass(frozen=True, slots=True)
class Followup:
    last_contact: date
    invitation: date | None
    diagnosis: date | None

    @classmethod
    def read(cls, row: Mapping[str, str]) -> Followup:
        def optional(field: str) -> date | None:
            return day_value(row[field], field) if row[field] else None

        return cls(
            day_value(row["last_contact"], "last contact"),
            optional("next_invitation"),
            optional("diagnosis"),
        )


@dataclass(frozen=True, slots=True)
class Endpoint:
    status: Status
    through: date
    cutoff: date

    @property
    def label(self) -> int | None:
        if self.status is Status.CENSORED:
            return None
        return int(self.status is Status.CASE)


def endpoint(index: Round, followup: Followup, freeze: date) -> Endpoint:
    if not index.negative:
        raise RecordError("endpoint requires a negative index screen")
    if min(freeze, followup.last_contact) < index.day:
        raise RecordError("observation closes before the index screen")
    horizon = calendar_shift(index.day, 24)
    invitation = followup.invitation
    if invitation is not None and invitation <= index.day:
        raise RecordError("next invitation must follow the index screen")
    cutoff = min(invitation or horizon, horizon)
    through = min(freeze, followup.last_contact, cutoff)
    event = followup.diagnosis
    if event is not None:
        if event <= index.day or event > followup.last_contact:
            raise RecordError("diagnosis outside the observable follow-up")
        before_invitation = invitation is None or event < invitation
        if event <= through and before_invitation:
            return Endpoint(Status.CASE, event, cutoff)
    status = Status.CONTROL if through == cutoff else Status.CENSORED
    return Endpoint(status, through, cutoff)


@dataclass(frozen=True, slots=True)
class History:
    prior: tuple[Round, ...]
    index: Round

    @property
    def sequence(self) -> tuple[Round, ...]:
        return (*self.prior, self.index)


def exclusion(index: Round, earlier: Sequence[Round]) -> str | None:
    if not index.valid_link:
        return "invalid_link"
    if not index.available:
        return "unavailable_index"
    if not 50 <= index.age <= 69:
        return "age"
    if index.density not in {"c", "d"}:
        return "density"
    if not index.negative:
        return "positive_index"
    if index.previous_cancer:
        return "previous_cancer"
    if not earlier:
        return "first_screen"
    if not any(item.available and item.valid_link for item in earlier):
        return "unretrievable_prior"
    return None


@dataclass(frozen=True)
class Accrual:
    histories: tuple[History, ...]
    exclusions: Mapping[str, int]
    offered: int


class Archive:
    def __init__(
        self, rounds: Iterable[Round], outcomes: Mapping[tuple[str, int], Followup]
    ) -> None:
        by_person: dict[tuple[str, int], list[Round]] = defaultdict(list)
        self.index: dict[tuple[str, int], Round] = {}
        for item in rounds:
            if item.key in self.index:
                raise RecordError("duplicate round within site")
            self.index[item.key] = item
            by_person[item.site, item.subject].append(item)
        self.timelines = {}
        for person, exams in by_person.items():
            exams.sort(key=lambda exam: exam.day)
            if len({exam.day for exam in exams}) != len(exams):
                raise RecordError("ambiguous order of same-day screens")
            self.timelines[person] = tuple(exams)
        missing = outcomes.keys() - self.index.keys()
        if missing:
            raise RecordError("follow-up references unknown screening round")
        self.outcomes = dict(outcomes)

    @classmethod
    def open(cls, root: Path) -> Archive:
        followups = {}
        for row in rows(root / "followup.csv", OUTCOME_FIELDS):
            key = row["site"], integer(row["round"], "round")
            if key in followups:
                raise RecordError("duplicate outcome record")
            followups[key] = Followup.read(row)
        exams = (Round.read(row) for row in rows(root / "rounds.csv", ROUND_FIELDS))
        return cls(exams, followups)

    def accrue(self) -> Accrual:
        histories = []
        counts: Counter[str] = Counter()
        for timeline in self.timelines.values():
            for offset, index in enumerate(timeline):
                if index.key not in self.outcomes:
                    continue
                earlier = timeline[:offset]
                reason = exclusion(index, earlier)
                if reason:
                    counts[reason] += 1
                else:
                    prior = tuple(item for item in earlier if item.available and item.valid_link)
                    histories.append(History(prior, index))
        histories.sort(key=lambda item: (item.index.site, item.index.day, item.index.number))
        return Accrual(tuple(histories), dict(counts), len(self.outcomes))


@dataclass(frozen=True)
class Boundaries:
    temporal_start: date
    forward_start: date
    forward_end: date
    validation_fraction: float
    seed: int

    def __post_init__(self) -> None:
        if calendar_shift(self.temporal_start, 18) > self.forward_start:
            raise RecordError("temporal and prospective blocks overlap")
        if self.forward_end < self.forward_start:
            raise RecordError("end precedes accrual start")
        if not 0 < self.validation_fraction < 1:
            raise RecordError("validation fraction must lie between zero and one")

    def assign(self, index: Round) -> Arm:
        if index.day < date(2016, 1, 1):
            return Arm.OUTSIDE
        if self.forward_start <= index.day <= self.forward_end:
            return Arm.FORWARD if index.site in FORWARD_SITES else Arm.OUTSIDE
        if index.day >= self.forward_start:
            return Arm.OUTSIDE
        if index.site in EXTERNAL_SITES:
            return Arm.EXTERNAL
        if index.day >= self.temporal_start:
            return (
                Arm.TEMPORAL if index.day < calendar_shift(self.temporal_start, 18) else Arm.OUTSIDE
            )
        return Arm.DEVELOPMENT


def partitions(histories: Sequence[History], bounds: Boundaries) -> dict[Arm, tuple[History, ...]]:
    prospective = {h.index.subject for h in histories if bounds.assign(h.index) is Arm.FORWARD}
    external = {h.index.subject for h in histories if bounds.assign(h.index) is Arm.EXTERNAL}
    temporal = {h.index.subject for h in histories if bounds.assign(h.index) is Arm.TEMPORAL}
    reserved = prospective | external | temporal
    strata: dict[tuple[str, int], set[int]] = defaultdict(set)
    first: dict[int, Round] = {}
    for history in histories:
        exam = history.index
        if bounds.assign(exam) is Arm.DEVELOPMENT and exam.subject not in reserved:
            if exam.subject not in first or exam.day < first[exam.subject].day:
                first[exam.subject] = exam
    for exam in first.values():
        strata[exam.site, exam.day.year].add(exam.subject)
    validation = set()
    for (site, year), subjects in strata.items():

        def rank(subject: int) -> bytes:
            return hashlib.sha256(f"{bounds.seed}|{site}|{year}|{subject}".encode()).digest()

        count = min(len(subjects) - 1, round(len(subjects) * bounds.validation_fraction))
        validation.update(sorted(subjects, key=rank)[:count])
    groups: dict[Arm, list[History]] = {arm: [] for arm in Arm}
    for history in histories:
        exam = history.index
        arm = bounds.assign(exam)
        if arm is Arm.DEVELOPMENT and exam.subject in reserved:
            arm = Arm.OUTSIDE
        if arm is Arm.TEMPORAL and exam.subject in external:
            arm = Arm.OUTSIDE
        if arm in {Arm.TEMPORAL, Arm.EXTERNAL} and exam.subject in prospective:
            arm = Arm.OUTSIDE
        if arm is Arm.DEVELOPMENT and exam.subject in validation:
            arm = Arm.VALIDATION
        groups[arm].append(history)
    return {arm: tuple(group) for arm, group in groups.items()}
