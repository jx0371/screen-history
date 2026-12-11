from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from decimal import ROUND_FLOOR, ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Quantity:
    relationship: str
    location: str
    reported: str
    derived: str
    unit: str
    compatible: bool
    assumption: str


def decimal(text: object) -> Decimal:
    number = Decimal(str(text))
    if not number.is_finite():
        raise ValueError("nonfinite printed quantity")
    return number


def rounded(
    relationship: str, location: str, reported: str, calculated: Decimal, unit: str, assumption: str
) -> Quantity:
    printed_value = decimal(reported)
    unit_in_last_place = Decimal(1).scaleb(int(printed_value.as_tuple().exponent))
    comparison = calculated.quantize(unit_in_last_place, rounding=ROUND_HALF_UP)
    return Quantity(
        relationship,
        location,
        reported,
        str(calculated),
        unit,
        comparison == printed_value,
        assumption,
    )


def ceiling(
    relationship: str, location: str, reported: str, upper: Decimal, unit: str, assumption: str
) -> Quantity:
    value = decimal(reported)
    resolution = Decimal(1).scaleb(int(value.as_tuple().exponent))
    lowest = value - resolution / 2
    return Quantity(relationship, location, reported, str(upper), unit, lowest <= upper, assumption)


def operating_arithmetic(held: dict[str, Any], operating: dict[str, Any]) -> list[Quantity]:
    n = decimal(held["rounds"])
    events = decimal(held["events"])
    if not 0 < events < n:
        raise ValueError("invalid held-out prevalence")
    prevalence = events / n
    sensitivity = decimal(operating["sensitivity"])
    specificity = decimal(operating["specificity"])
    threshold = decimal(operating["risk"])
    if (
        not 0 < threshold < 1
        or not 0 <= min(sensitivity, specificity) <= max(sensitivity, specificity) <= 1
    ):
        raise ValueError("invalid operating point")
    tp = prevalence * sensitivity
    fp = (1 - prevalence) * (1 - specificity)
    where = "Table 1 and section 2.5"
    return [
        ceiling(
            "net benefit cannot exceed event prevalence",
            where,
            operating["net_benefit"],
            prevalence,
            "per scored round",
            "One unweighted outcome per round, identical population and positive threshold.",
        ),
        rounded(
            "predictive value from prevalence, sensitivity and specificity",
            where,
            operating["ppv"],
            tp / (tp + fp),
            "fraction",
            "The three operating summaries refer to the same observed rounds.",
        ),
        rounded(
            "net benefit from operating sensitivity and specificity",
            where,
            operating["net_benefit"],
            tp - fp * threshold / (1 - threshold),
            "per scored round",
            "The printed sensitivity and specificity are used as point inputs.",
        ),
    ]


def reader_arithmetic(reader: dict[str, Any]) -> list[Quantity]:
    cases = decimal(reader["cases"])
    events = decimal(reader["events"])
    fraction = decimal(reader["recall"])
    if not 0 < events <= cases or not 0 <= fraction <= 1:
        raise ValueError("invalid recall denominator")
    allowed = (cases * fraction).to_integral_value(rounding=ROUND_FLOOR)
    max_sensitivity = min(Decimal(1), allowed / events)
    checks = []
    for arm in ("unaided", "model", "aided"):
        checks.append(
            ceiling(
                f"{arm} sensitivity at fixed recall",
                "Table 5",
                reader[arm],
                max_sensitivity,
                "fraction",
                "Recall denotes the fraction of the stated enriched case set flagged, without prevalence weights.",
            )
        )
    return checks


def forward_arithmetic(values: dict[str, Any], costs: dict[str, Any]) -> list[Quantity]:
    offered = decimal(values["offered"])
    scored = decimal(values["scored"])
    alerts = decimal(values["alerts"])
    tp = decimal(values["flagged_events"])
    if not 0 < tp <= alerts <= scored <= offered:
        raise ValueError("incompatible prospective denominators")
    minutes = alerts * decimal(costs["minutes_per_alert"])
    return [
        rounded(
            "fraction of offers scored",
            "Table 4",
            values["coverage"],
            scored / offered,
            "fraction",
            "Denominator is offered rounds.",
        ),
        rounded(
            "alerts per thousand",
            "Table 4",
            values["alerts_per_thousand"],
            alerts * 1000 / scored,
            "per thousand",
            "Denominator is scored rounds.",
        ),
        rounded(
            "prospective predictive value",
            "Table 4",
            values["ppv"],
            tp / alerts,
            "fraction",
            "All flagged encounters have known outcomes.",
        ),
        rounded(
            "additional reading time",
            "Section 2.6",
            costs["minutes_per_thousand"],
            1000 * minutes / scored,
            "minutes per thousand",
            "Minutes per alert used as printed.",
        ),
        rounded(
            "cost of reading",
            "Section 2.6",
            costs["cost_per_round"],
            minutes * decimal(costs["minute_cost"]) / scored,
            "currency per round",
            "Local cost per minute used as printed.",
        ),
    ]


def reported_arithmetic(path: Path) -> dict[str, object]:
    data = json.loads(path.read_text())
    checks = operating_arithmetic(data["held"], data["operating"])
    checks.extend(reader_arithmetic(data["reader"]))
    checks.extend(forward_arithmetic(data["forward"], data["readback"]))
    density = data["density"]
    if set(density["eligible_categories"]) != {"c", "d"}:
        raise ValueError("eligibility transcription differs")
    checks.append(
        rounded(
            "dense fraction after dense-only eligibility",
            "Sections 2.1 and 4.2",
            density["reported_dense_fraction"],
            Decimal(1),
            "fraction",
            "The eligibility rule and the density statistic use the same analysed population.",
        )
    )
    a = data["ablation"]
    full = decimal(a["full"])
    denominator = 2 * full - decimal(a["fixed_step"]) - decimal(a["one_tissue"])
    if denominator <= 0:
        raise ValueError("interaction lacks separate losses")
    checks.append(
        rounded(
            "joint loss over sum of separate losses",
            "Table 3",
            a["joint_ratio"],
            (full - decimal(a["both"])) / denominator,
            "ratio",
            "AUROC used on the unit scale.",
        )
    )
    comm = data["communication"]
    byte_count = (
        comm["parameter_count"] * comm["bytes_per_parameter"] * comm["rounds"] * comm["directions"]
    )
    checks.append(
        rounded(
            "full parameter transfer in decimal GB",
            "Section 4.6",
            comm["reported_gigabytes"],
            decimal(byte_count) / 10**9,
            "GB",
            "One participant, no compression or protocol overhead.",
        )
    )
    return {
        "input_class": "manuscript table entries",
        "checks": [{**asdict(c), "status": "PASS" if c.compatible else "FAIL"} for c in checks],
        "round_trip_bytes_per_participant": byte_count,
        "binary_gibibytes": byte_count / (2**30),
        "compatible": sum(c.compatible for c in checks),
        "incompatible": sum(not c.compatible for c in checks),
    }
