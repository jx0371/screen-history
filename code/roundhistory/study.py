from __future__ import annotations

import argparse
import dataclasses
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .consistency import reported_arithmetic
from .experiment import Cohort, Protocol, Variant, configuration, train
from .federation import atomic_text
from .heldout import evaluate_saved, pooled_assessment, robustness, tune
from .readback import (
    compare_limits,
    coverage,
    drift_windows,
    load_log,
    load_reviews,
    readback,
    reading_budget,
)
from .readers import (
    Reading,
    crossed_design,
    load_readings,
    paired_reader_contrast,
    reader_agreement,
    reader_summaries,
)
from .records import Arm
from .scorebook import (
    ablation_table,
    arm_reports,
    association,
    comparison,
    horizon_profile,
    identified,
    load_scores,
    subgroup_areas,
)
from .sitegroup import launch_sites
from .transport import transport_report


def serial(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.asdict(value)
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError("cannot serialise research result")


def risk_analysis(path: Path, protocol: Protocol, reference: str) -> dict[str, Any]:
    records = load_scores(path)
    groups = defaultdict(list)
    for item in records:
        groups[item.arm, item.method].append(item)
    contrasts = []
    for (block, method), group in sorted(groups.items()):
        if method == reference or block is Arm.DEVELOPMENT:
            continue
        if (block, reference) in groups:
            contrasts.append(
                {
                    "block": block,
                    "result": identified(
                        lambda: comparison(
                            groups[block, reference],
                            group,
                            protocol.threshold,
                            protocol.resamples,
                            protocol.schedule.seed,
                            protocol.difference,
                        )
                    ),
                }
            )
    strata = {}
    time_profile = {}
    for (block, method), group in sorted(groups.items()):
        key = f"{block}/{method}"
        strata[key] = subgroup_areas(group)
        time_profile[key] = horizon_profile(group)
    dev = groups.get((Arm.DEVELOPMENT, reference), [])
    return {
        "methods": arm_reports(records, protocol.threshold),
        "contrasts": contrasts,
        "strata": strata,
        "six_month_windows": time_profile,
        "ablation": identified(lambda: ablation_table(records, reference, protocol.difference)),
        "matched_association": (
            association(dev, protocol.age_band, protocol.matched_controls, protocol.schedule.seed)
            if dev
            else None
        ),
    }


def workload_analysis(
    path: Path,
    protocol: Protocol,
    reviews: Path | None,
    annual: int | None,
    unit_cost: float | None,
) -> dict[str, Any]:
    entries = load_log(path, protocol.threshold)
    groups = defaultdict(list)
    for item in entries:
        groups[item.site].append(item)
    sites = {}
    for site, group in sorted(groups.items()):
        result = coverage(group, protocol.threshold)
        sites[site] = {
            "coverage": result,
            "limits": identified(
                lambda: compare_limits(result, protocol.recall_limit, protocol.ppv_floor)
            ),
        }
    grid = np.linspace(0, 1, protocol.drift_bins + 1).tolist()
    windows = list(drift_windows(entries, protocol.window, grid, protocol.drift_trigger))
    all_sites = coverage(entries, protocol.threshold)
    output: dict[str, Any] = {
        "offered": all_sites,
        "sites": sites,
        "score_distribution_windows": windows,
    }
    if reviews is not None:
        audit = readback(entries, load_reviews(reviews))
        output["adjudication"] = audit
        if annual is not None and unit_cost is not None:
            output["reading_budget"] = reading_budget(audit, annual, unit_cost)
    elif annual is not None or unit_cost is not None:
        raise ValueError("reading budget requires a completed read-back audit")
    if (annual is None) != (unit_cost is None):
        raise ValueError("annual volume and local cost must be supplied together")
    return output


def reader_analysis(path: Path, protocol: Protocol) -> dict[str, Any]:
    records = load_readings(path)
    design = crossed_design(records)
    rater = reader_summaries(records, protocol.recall)
    contrasts = {}
    for other in (Reading.UNAIDED, Reading.MODEL):
        contrasts[other] = identified(
            lambda: paired_reader_contrast(
                records, Reading.AIDED, other, protocol.resamples, protocol.schedule.seed
            )
        )
    agreement = [
        {"first": a, "second": b, "kappa": v} for (a, b), v in reader_agreement(records).items()
    ]
    return {
        "crossed_design": design,
        "readers": rater,
        "aided_minus_comparator": contrasts,
        "density_agreement": agreement,
    }


def parser() -> argparse.ArgumentParser:
    main = argparse.ArgumentParser(prog="roundhistory")
    main.add_argument("--protocol", type=Path, default=Path("protocol/history.yaml"))
    main.add_argument("--set", action="append", default=[], metavar="SECTION.FIELD=VALUE")
    commands = main.add_subparsers(dest="command", required=True)
    intake = commands.add_parser("accrual")
    intake.add_argument("archive", type=Path)
    fit = commands.add_parser("fit")
    fit.add_argument("archive", type=Path)
    fit.add_argument("weights", type=Path)
    fit.add_argument("--resume", type=Path)
    fit.add_argument("--variant", type=Variant, choices=list(Variant), default=Variant.PERSONAL)
    risk = commands.add_parser("risk-audit")
    risk.add_argument("scores", type=Path)
    risk.add_argument("--reference", default="interval")
    read = commands.add_parser("read-back")
    read.add_argument("log", type=Path)
    read.add_argument("--reviews", type=Path)
    read.add_argument("--annual-scored", type=int)
    read.add_argument("--minute-cost", type=float)
    reader = commands.add_parser("reader-study")
    reader.add_argument("observations", type=Path)
    evaluate = commands.add_parser("assess-weights")
    pooled = commands.add_parser("pooled-comparison")
    stress = commands.add_parser("prior-stress")
    grid = commands.add_parser("validation-grid")
    grid.add_argument("grid", type=Path)
    for task in (evaluate, pooled, stress, grid):
        task.add_argument("archive", type=Path)
        task.add_argument(
            "--variant", type=Variant, choices=list(Variant), default=Variant.PERSONAL
        )
    for task in (evaluate, stress):
        task.add_argument("weights", type=Path)
    for task in (evaluate, pooled, stress):
        task.add_argument(
            "--arm",
            type=Arm,
            required=True,
            choices=[Arm.DEVELOPMENT, Arm.VALIDATION, Arm.TEMPORAL, Arm.EXTERNAL, Arm.FORWARD],
        )
    for task in (evaluate, pooled):
        task.add_argument("--score-table", type=Path, required=True)
    distributed = commands.add_parser("site-fit")
    distributed.add_argument("archives", type=Path)
    distributed.add_argument("weights", type=Path)
    distributed.add_argument("--resume-round", type=int, default=0)
    distributed.add_argument(
        "--variant", type=Variant, choices=list(Variant), default=Variant.PERSONAL
    )
    arithmetic = commands.add_parser("paper-arithmetic")
    arithmetic.add_argument("printed", type=Path)
    transfer = commands.add_parser("cohort-comparison")
    transfer.add_argument("scores", type=Path)
    transfer.add_argument("--reference", default="interval")
    transfer.add_argument("--split-year", type=int, required=True)
    for p in (
        intake,
        fit,
        risk,
        read,
        reader,
        evaluate,
        pooled,
        stress,
        grid,
        arithmetic,
        distributed,
        transfer,
    ):
        p.add_argument("--output", type=Path, required=True)
    return main


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    protocol = configuration(args.protocol, getattr(args, "variant", Variant.PERSONAL), args.set)
    if args.command == "accrual":
        result = Cohort.from_root(args.archive, protocol).inventory(protocol)
    elif args.command == "fit":
        result = train(args.archive, args.weights, protocol, args.resume)
    elif args.command == "assess-weights":
        result = evaluate_saved(
            args.archive, args.weights, protocol, args.variant.value, args.arm, args.score_table
        )
    elif args.command == "pooled-comparison":
        result = pooled_assessment(args.archive, protocol, args.arm, args.score_table)
    elif args.command == "validation-grid":
        result = tune(args.archive, args.protocol, args.set, args.variant, args.grid)
    elif args.command == "prior-stress":
        result = robustness(args.archive, args.weights, protocol, args.arm)
    elif args.command == "site-fit":
        result = launch_sites(args.archives, args.weights, protocol, args.resume_round)
        args.output = args.output / str(result["site"]) / "summary.json"
    elif args.command == "paper-arithmetic":
        result = reported_arithmetic(args.printed)
    elif args.command == "cohort-comparison":
        result = transport_report(
            load_scores(args.scores), args.reference, protocol.threshold, args.split_year
        )
    elif args.command == "risk-audit":
        result = risk_analysis(args.scores, protocol, args.reference)
    elif args.command == "read-back":
        result = workload_analysis(
            args.log, protocol, args.reviews, args.annual_scored, args.minute_cost
        )
    else:
        result = reader_analysis(args.observations, protocol)
    atomic_text(args.output, json.dumps(result, default=serial, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
