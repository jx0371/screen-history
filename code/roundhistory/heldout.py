from __future__ import annotations

import csv
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import torch

from .discrimination import Undefined, auc
from .evolution import ScreeningModel
from .experiment import Cohort, Protocol, Variant, configuration, training_fingerprint
from .federation import Exchange, Federation, atomic_text
from .images import Labelled, LocalImages, collate
from .records import Arm, History, RecordError
from .scorebook import SCORE_FIELDS, Score


@dataclass(frozen=True)
class Assessment:
    arm: Arm
    method: str
    observed: tuple[Score, ...]
    censored: int
    heads: dict[str, str]


def select_head(fit: Federation, site: str) -> tuple[dict[str, torch.Tensor], str]:
    if site in fit.heads:
        return fit.heads[site], "trained_site_readout"
    if fit.schedule.exchange is not Exchange.PERSONAL:
        return fit.heads[fit.sites[0]], "shared_trained_readout"
    raise Undefined("no fitted personal readout for this external site")


def observed_scores(
    model: ScreeningModel,
    local: LocalImages,
    method: str,
    arm: Arm,
    device: torch.device,
    size: int,
) -> list[Score]:
    if size < 1:
        raise ValueError("evaluation batch must be positive")
    model.eval()
    output = []
    with torch.no_grad():
        for start in range(0, len(local), size):
            stop = min(start + size, len(local))
            batch = collate([local[i] for i in range(start, stop)]).to(device)
            path = model.shared(batch)
            risk = torch.sigmoid(model.readout(path))
            last = path.valid.sum(1) - 1
            drift = path.rates[torch.arange(len(last), device=device), last]
            for i in range(stop - start):
                labelled = local.records[start + i]
                h = labelled.history
                current = h.index
                label = labelled.outcome.label
                if label is None:
                    raise RecordError("evaluation requires a resolved outcome")
                days = (labelled.outcome.through - current.day).days if label else None
                output.append(
                    Score(
                        current.site,
                        current.number,
                        current.subject,
                        arm,
                        method,
                        current.day.toordinal(),
                        current.age,
                        current.density,
                        len(h.prior),
                        label,
                        days,
                        float(risk[i]),
                        float(drift[i]),
                        None,
                        current.scanner,
                    )
                )
    return output


def assess_sites(
    fit: Federation, cohort: Cohort, root: Path, arm: Arm, protocol: Protocol, method: str
) -> Assessment:
    if fit.round == 0:
        raise ValueError("evaluation requires fitted weights")
    if arm not in {Arm.VALIDATION, Arm.TEMPORAL, Arm.EXTERNAL, Arm.FORWARD, Arm.DEVELOPMENT}:
        raise ValueError("outside rounds cannot enter evaluation")
    local = cohort.local_data(root, arm, protocol)
    model = ScreeningModel(protocol.design).to(fit.device)
    model.shared.load_state_dict(fit.shared)
    head_roles = {}
    observed = []
    for site, dataset in sorted(local.items()):
        head, role = select_head(fit, site)
        model.readout.load_state_dict(head)
        head_roles[site] = role
        observed.extend(
            observed_scores(model, dataset, method, arm, fit.device, protocol.schedule.batch)
        )
    censored = len(cohort.groups[arm]) - len(observed)
    return Assessment(arm, method, tuple(observed), censored, head_roles)


def write_scores(output: Path, scores: Iterable[Score]) -> None:
    import io

    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(SCORE_FIELDS)
    for row in scores:
        writer.writerow(
            (
                row.site,
                row.number,
                row.subject,
                row.arm,
                row.method,
                date.fromordinal(row.day).isoformat(),
                row.age,
                row.density,
                row.priors,
                row.event,
                row.event_days,
                row.risk,
                row.change,
                row.volume,
                row.scanner,
            )
        )
    atomic_text(output, stream.getvalue())


def evaluate_saved(
    root: Path, weights: Path, protocol: Protocol, method: str, arm: Arm, output: Path
) -> dict[str, object]:
    cohort = Cohort.from_root(root, protocol)
    dev = cohort.local_data(root, Arm.DEVELOPMENT, protocol)
    signature = training_fingerprint(dev)
    fed = Federation(
        protocol.design, protocol.schedule, protocol.sites, torch.device(protocol.accelerator)
    )
    fed.restore(weights, signature)
    evaluation = assess_sites(fed, cohort, root, arm, protocol, method)
    write_scores(output, evaluation.observed)
    return {
        "arm": arm,
        "evaluable": len(evaluation.observed),
        "censored": evaluation.censored,
        "readout_source": evaluation.heads,
        "training_round": fed.round,
    }


@dataclass(frozen=True)
class CandidateResult:
    ordinal: int
    design: tuple[str, ...]
    auc: float
    sites: tuple[str, ...]
    validation_rounds: int
    epochs: int


def supplied_grid(path: Path, required: int = 24) -> list[tuple[str, ...]]:
    import json

    payload = json.loads(path.read_text())
    if not isinstance(payload, list) or len(payload) != required:
        raise ValueError("grid size differs from tuning protocol")
    accepted = {
        "engineering.state",
        "engineering.expansion_factor",
        "engineering.learning_rate",
        "paper.epochs",
        "engineering.proximal_weight",
    }
    seen = set()
    configs = []
    for settings in payload:
        if not isinstance(settings, dict) or set(settings) != accepted:
            raise ValueError("grid must specify all five engineering axes")
        if any(type(v) not in (int, float) or not np.isfinite(v) for v in settings.values()):
            raise ValueError("grid values must be finite numbers")
        choice = tuple(f"{k}={v}" for k, v in sorted(settings.items()))
        numeric = tuple(settings[k] for k in sorted(settings))
        if numeric in seen:
            raise ValueError("grid contains a repeated configuration")
        seen.add(numeric)
        configs.append(choice)
    return configs


def tune(
    root: Path, protocol_path: Path, overrides: Sequence[str], variant: Variant, grid: Path
) -> dict[str, object]:
    import dataclasses

    designs = supplied_grid(grid)
    ranked = []
    for ordinal, axes in enumerate(designs):
        protocol = configuration(protocol_path, variant, [*overrides, *axes])
        cohort = Cohort.from_root(root, protocol)
        local = cohort.local_data(root, Arm.DEVELOPMENT, protocol)
        model = Federation(
            protocol.design, protocol.schedule, protocol.sites, torch.device(protocol.accelerator)
        )
        for _ in range(protocol.schedule.rounds):
            model.advance(local)
        scored = assess_sites(model, cohort, root, Arm.VALIDATION, protocol, variant.value)
        rows = scored.observed
        if len({r.event for r in rows}) < 2:
            raise Undefined("validation block lacks events or controls")
        area = auc([r.event for r in rows], [r.risk for r in rows])
        ranked.append(
            CandidateResult(
                ordinal,
                axes,
                area,
                tuple(sorted(scored.heads)),
                len(rows),
                protocol.schedule.epochs,
            )
        )
    best = max(ranked, key=lambda r: (r.auc, -r.ordinal))
    return {
        "selection": "validation_auc",
        "winner": dataclasses.asdict(best),
        "evaluated": [dataclasses.asdict(r) for r in ranked],
    }


@dataclass(frozen=True)
class PooledFit:
    model: ScreeningModel
    local_rounds: dict[str, int]
    steps: int
    final_epoch_objective: float


def pooled_reference(local: Mapping[str, LocalImages], protocol: Protocol) -> PooledFit:
    from .evolution import binary_objective
    from .federation import set_seed

    if set(local) != set(protocol.sites) or any(len(v) < 1 for v in local.values()):
        raise ValueError("pooled comparison needs data from every development site")
    set_seed(protocol.schedule.seed)
    model = ScreeningModel(protocol.design).to(protocol.accelerator)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=protocol.schedule.learning_rate,
        weight_decay=protocol.schedule.weight_decay,
    )
    roster = [(site, i) for site, data in sorted(local.items()) for i in range(len(data))]
    steps = 0
    totals = []
    for epoch in range(protocol.schedule.rounds * protocol.schedule.epochs):
        generator = torch.Generator().manual_seed(protocol.schedule.seed + epoch)
        order = torch.randperm(len(roster), generator=generator).tolist()
        loss_sum = 0.0
        for start in range(0, len(order), protocol.schedule.batch):
            selections = [roster[i] for i in order[start : start + protocol.schedule.batch]]
            batch = collate([local[s][i] for s, i in selections]).to(
                torch.device(protocol.accelerator)
            )
            optimizer.zero_grad(set_to_none=True)
            loss = binary_objective(model(batch), batch.target)
            torch.autograd.backward(loss)
            optimizer.step()
            loss_sum += float(loss.detach()) * len(selections)
            steps += 1
        totals.append(loss_sum / len(roster))
    return PooledFit(model, {s: len(d) for s, d in local.items()}, steps, totals[-1])


def pooled_assessment(root: Path, protocol: Protocol, arm: Arm, output: Path) -> dict[str, object]:
    cohort = Cohort.from_root(root, protocol)
    fitted = pooled_reference(cohort.local_data(root, Arm.DEVELOPMENT, protocol), protocol)
    data = cohort.local_data(root, arm, protocol)
    scores = []
    for site, dataset in sorted(data.items()):
        scores.extend(
            observed_scores(
                fitted.model,
                dataset,
                f"pooled_{protocol.design.scan}",
                arm,
                torch.device(protocol.accelerator),
                protocol.schedule.batch,
            )
        )
    write_scores(output, scores)
    return {
        "centralised_comparison": True,
        "steps": fitted.steps,
        "last_epoch_loss": fitted.final_epoch_objective,
        "source_counts": fitted.local_rounds,
        "assessment_rounds": len(scores),
    }


def withhold_priors(dataset: LocalImages, fraction: float, seed: int) -> tuple[LocalImages, int]:
    if not 0 <= fraction <= 1:
        raise ValueError("withheld prior fraction outside unit interval")
    universe = sorted({p.key for r in dataset.records for p in r.history.prior})
    rng = np.random.default_rng(seed)
    count = round(len(universe) * fraction)
    omitted = {universe[i] for i in rng.choice(len(universe), count, replace=False)}
    kept = []
    abstained = 0
    for record in dataset.records:
        prior = tuple(p for p in record.history.prior if p.key not in omitted)
        if not prior:
            abstained += 1
        else:
            kept.append(Labelled(History(prior, record.history.index), record.outcome))
    return LocalImages(dataset.root, kept, dataset.policy), abstained


def robustness(root: Path, weights: Path, protocol: Protocol, arm: Arm) -> dict[str, object]:
    from .scorebook import identified

    cohort = Cohort.from_root(root, protocol)
    local = cohort.local_data(root, Arm.DEVELOPMENT, protocol)
    fed = Federation(
        protocol.design, protocol.schedule, protocol.sites, torch.device(protocol.accelerator)
    )
    fed.restore(weights, training_fingerprint(local))
    data = cohort.local_data(root, arm, protocol)
    all_sites = []
    for site, base in sorted(data.items()):
        removed, abstained = withhold_priors(base, 0.30, protocol.schedule.seed)
        minimum = LocalImages(
            root, [r for r in base.records if len(r.history.prior) >= 2], base.policy
        )
        variants = {"intact": base, "withhold_30_percent": removed, "at_least_two_priors": minimum}
        network = ScreeningModel(protocol.design).to(fed.device)
        network.shared.load_state_dict(fed.shared)
        head, role = select_head(fed, site)
        network.readout.load_state_dict(head)
        for name, sample in variants.items():
            assessed = observed_scores(
                network, sample, name, arm, fed.device, protocol.schedule.batch
            )
            y = [r.event for r in assessed]
            scores = [r.risk for r in assessed]
            all_sites.append(
                {
                    "stress": name,
                    "site": site,
                    "head": role,
                    "available": len(base),
                    "evaluable": len(sample),
                    "lost_all_priors": abstained if name == "withhold_30_percent" else 0,
                    "events": sum(y),
                    "auc": identified(lambda: auc(y, scores)) if y else None,
                }
            )
    return {"arm": arm, "prior_stress": all_sites}
