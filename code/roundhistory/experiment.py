from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Any

import torch
from omegaconf import OmegaConf

from .evolution import Design, Scan
from .federation import Exchange, Federation, Schedule, file_digest
from .images import ImagePolicy, LocalImages, image_path, observable
from .records import Archive, Arm, Boundaries, History, RecordError, partitions


class Variant(StrEnum):
    PERSONAL = "interval"
    FIXED_STEP = "fixed_step"
    ONE_TISSUE = "one_tissue"
    CURRENT = "current_only"
    NO_CHANGE = "no_change"
    FIXED_SHARED = "fixed_step_one_tissue"
    ATTENTION = "attention"
    GATED = "lstm"
    FULL = "full_average"
    PROXIMAL = "proximal"


@dataclass(frozen=True)
class Protocol:
    bounds: Boundaries
    freeze: date
    pixels: ImagePolicy
    design: Design
    schedule: Schedule
    sites: tuple[str, ...]
    accelerator: str
    threshold: float
    resamples: int
    recall: float
    confidence: float
    window: int
    drift_trigger: float
    recall_limit: float
    ppv_floor: float
    drift_bins: int
    age_band: int
    matched_controls: int
    difference: float


def configuration(path: Path, variant: Variant, overrides: Sequence[str] = ()) -> Protocol:
    settings = OmegaConf.load(path)
    OmegaConf.set_struct(settings, True)
    settings = OmegaConf.merge(settings, OmegaConf.from_dotlist(list(overrides)))
    p = settings.paper
    e = settings.engineering
    if (p.horizon_months, p.held_months) != (24, 18):
        raise ValueError("study endpoints require 24-month risk and an 18-month holdout")
    if (set(p.external_sites), set(p.forward_sites)) != (set("EF"), set("ABDF")):
        raise ValueError("site roles differ from the study design")
    if (e.optimizer, e.objective, e.precision) != (
        "AdamW",
        "complete_outcome_binary_cross_entropy",
        "float32",
    ):
        raise ValueError("unsupported training method")
    scan = {Variant.GATED: Scan.GATED, Variant.ATTENTION: Scan.ATTENTION}.get(
        variant, Scan.INTERVAL
    )
    design = Design(
        e.width,
        e.state,
        e.head,
        scan,
        variant not in {Variant.FIXED_STEP, Variant.FIXED_SHARED},
        variant not in {Variant.ONE_TISSUE, Variant.FIXED_SHARED},
        variant is not Variant.CURRENT,
        variant is not Variant.NO_CHANGE,
        e.expansion_factor,
    )
    exchange = {Variant.FULL: Exchange.FULL, Variant.PROXIMAL: Exchange.PROXIMAL}.get(
        variant, Exchange.PERSONAL
    )
    schedule = Schedule(
        p.rounds,
        p.epochs,
        e.batch,
        e.learning_rate,
        e.weight_decay,
        e.proximal_weight,
        e.seed,
        exchange,
    )
    bounds = Boundaries(
        date.fromisoformat(e.temporal_start),
        date.fromisoformat(p.forward_start),
        date.fromisoformat(p.forward_end),
        e.validation_fraction,
        e.seed,
    )
    if not 0 < p.operating_point < 1 or not 0 < p.confidence < 1 or p.bootstrap_resamples < 2:
        raise ValueError("invalid analysis protocol")
    return Protocol(
        bounds,
        date.fromisoformat(p.outcome_close),
        ImagePolicy(e.image_side, e.lower_quantile, e.upper_quantile),
        design,
        schedule,
        tuple(p.development_sites),
        e.accelerator,
        p.operating_point,
        p.bootstrap_resamples,
        p.reader_recall,
        p.confidence,
        p.stability_window,
        p.stability_trigger,
        p.recall_limit,
        p.ppv_floor,
        e.drift_bins,
        e.matching_age_band,
        p.matched_controls,
        p.clinically_important_difference,
    )


@dataclass(frozen=True)
class Cohort:
    archive: Archive
    groups: dict[Arm, tuple[History, ...]]
    exclusions: Mapping[str, int]
    offered: int

    @classmethod
    def from_root(cls, root: Path, protocol: Protocol) -> Cohort:
        archive = Archive.open(root)
        intake = archive.accrue()
        groups = partitions(intake.histories, protocol.bounds)
        return cls(archive, groups, intake.exclusions, intake.offered)

    def close_for(self, arm: Arm, protocol: Protocol) -> date:
        if arm in {Arm.DEVELOPMENT, Arm.VALIDATION}:
            return protocol.bounds.temporal_start - timedelta(days=1)
        return protocol.freeze

    def inventory(self, protocol: Protocol) -> dict[str, Any]:
        counts = {}
        for arm, group in self.groups.items():
            if arm is Arm.OUTSIDE:
                continue
            complete, censored = observable(self.archive, group, self.close_for(arm, protocol))
            counts[arm.value] = {
                "eligible": len(group),
                "participants": len({h.index.subject for h in group}),
                "events": sum(r.outcome.label == 1 for r in complete),
                "controls": sum(r.outcome.label == 0 for r in complete),
                "censored": censored,
                "sites": dict(Counter(h.index.site for h in group)),
            }
        return {
            "offered": self.offered,
            "excluded": dict(self.exclusions),
            "outside": len(self.groups[Arm.OUTSIDE]),
            "arms": counts,
        }

    def local_data(self, root: Path, arm: Arm, protocol: Protocol) -> dict[str, LocalImages]:
        group = self.groups[arm]
        complete, _ = observable(self.archive, group, self.close_for(arm, protocol))
        sites = sorted({r.history.index.site for r in complete})
        return {
            site: LocalImages(
                root, [r for r in complete if r.history.index.site == site], protocol.pixels
            )
            for site in sites
        }


def training_fingerprint(datasets: Mapping[str, LocalImages]) -> str:
    import hashlib
    import json

    digest = hashlib.sha256()
    pixels = {}
    for site, data in sorted(datasets.items()):
        digest.update(json.dumps(asdict(data.policy), sort_keys=True).encode())
        for record in data.records:
            for exam in record.history.sequence:
                digest.update(json.dumps(asdict(exam), sort_keys=True, default=str).encode())
                if exam.key not in pixels:
                    pixels[exam.key] = file_digest(image_path(data.root, exam))
                digest.update(pixels[exam.key].encode())
            digest.update(json.dumps(asdict(record.outcome), sort_keys=True, default=str).encode())
    return digest.hexdigest()


def train(
    root: Path, output: Path, protocol: Protocol, resume: Path | None = None
) -> dict[str, Any]:
    cohort = Cohort.from_root(root, protocol)
    datasets = cohort.local_data(root, Arm.DEVELOPMENT, protocol)
    if set(datasets) != set(protocol.sites):
        raise RecordError("every declared training site needs observable development rounds")
    signature = training_fingerprint(datasets)
    network = Federation(
        protocol.design, protocol.schedule, protocol.sites, torch.device(protocol.accelerator)
    )
    if resume is not None:
        network.restore(resume, signature)
    receipts = []
    for _ in range(network.round, protocol.schedule.rounds):
        local = network.advance(datasets)
        folder = network.persist(output, signature)
        receipts.append(
            {"round": network.round, "directory": folder.name, "sites": [asdict(r) for r in local]}
        )
    return {
        "completed_round": network.round,
        "cohort_digest": signature,
        "model_parameters": network.model.parameter_counts(),
        "committed": receipts,
    }
