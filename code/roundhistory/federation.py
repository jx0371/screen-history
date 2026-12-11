from __future__ import annotations

import hashlib
import json
import math
import os
import random
import tempfile
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from .evolution import Design, ScreeningModel, binary_objective, proximal_penalty
from .images import LocalImages, minibatches


class Exchange(StrEnum):
    PERSONAL = "personal"
    FULL = "full"
    PROXIMAL = "proximal"


State = dict[str, Tensor]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def snapshot(module: nn.Module) -> State:
    return {
        name: tensor.detach().to("cpu", copy=True) for name, tensor in module.state_dict().items()
    }


def state_size(state: State) -> int:
    return sum(tensor.numel() * tensor.element_size() for tensor in state.values())


def common_state(items: Sequence[tuple[int, State]]) -> State:
    if not items or any(weight < 1 for weight, _ in items):
        raise ValueError("aggregation requires positive site round counts")
    total = sum(weight for weight, _ in items)
    ref = items[0][1]
    if not ref or any(ref.keys() != state.keys() for _, state in items):
        raise ValueError("site blocks have different parameter names")
    result = {}
    for key, template in ref.items():
        buffer = torch.zeros_like(template, dtype=torch.float64)
        for weight, state in items:
            value = state[key]
            if value.shape != template.shape or value.dtype != template.dtype:
                raise ValueError("site tensor schemas differ")
            if not value.is_floating_point() or not torch.isfinite(value).all():
                raise ValueError("exchange requires finite floating point tensors")
            buffer.add_(value, alpha=weight / total)
        result[key] = buffer.to(template.dtype)
    return result


@dataclass(frozen=True)
class Schedule:
    rounds: int
    epochs: int
    batch: int
    learning_rate: float
    weight_decay: float
    proximal_weight: float
    seed: int
    exchange: Exchange

    def __post_init__(self) -> None:
        if min(self.rounds, self.epochs, self.batch) < 1:
            raise ValueError("training counts must be positive")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("invalid learning rate")
        if any(not math.isfinite(x) or x < 0 for x in (self.proximal_weight, self.weight_decay)):
            raise ValueError("invalid regularisation")
        if self.exchange is Exchange.PROXIMAL and self.proximal_weight <= 0:
            raise ValueError("proximal comparison needs a positive coefficient")


@dataclass(frozen=True)
class Receipt:
    site: str
    rounds: int
    steps: int
    observations: int
    loss_sum: float
    sent: int
    received: int


@dataclass
class LocalUpdate:
    shared: State
    readout: State
    receipt: Receipt


def atomic_torch(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        pending = Path(stream.name)
    try:
        with pending.open("wb") as output:
            torch.save(value, output)
            output.flush()
            os.fsync(output.fileno())
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def atomic_text(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as stream:
        pending = Path(stream.name)
        try:
            stream.write(body)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            pending.unlink(missing_ok=True)
            raise
    try:
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def file_digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


class Federation:
    def __init__(
        self, design: Design, schedule: Schedule, sites: Sequence[str], device: torch.device
    ) -> None:
        if not sites or len(set(sites)) != len(sites) or set(sites) - set("ABCD"):
            raise ValueError("development sites must be distinct members of A to D")
        self.design = design
        self.schedule = schedule
        self.sites = tuple(sorted(sites))
        self.device = device
        set_seed(schedule.seed)
        self.model = ScreeningModel(design).to(device)
        self.shared = snapshot(self.model.shared)
        starts = [(1, snapshot(ScreeningModel(design).readout)) for _ in self.sites]
        self.initial = common_state(starts)
        self.heads = {site: deepcopy(self.initial) for site in self.sites}
        self.round = 0

    def local_fit(self, site: str, dataset: LocalImages) -> LocalUpdate:
        if not len(dataset) or any(item.history.index.site != site for item in dataset.records):
            raise ValueError("empty or misrouted site dataset")
        model = deepcopy(self.model)
        model.shared.load_state_dict(self.shared)
        model.readout.load_state_dict(self.heads[site])
        model.train()
        schedule = self.schedule
        generator = torch.Generator().manual_seed(
            schedule.seed + self.round * len(self.sites) + self.sites.index(site)
        )
        optimiser = torch.optim.AdamW(
            model.parameters(), lr=schedule.learning_rate, weight_decay=schedule.weight_decay
        )
        steps = 0
        seen = 0
        total = 0.0
        for _ in range(schedule.epochs):
            for raw in minibatches(dataset, schedule.batch, generator):
                batch = raw.to(self.device)
                optimiser.zero_grad(set_to_none=True)
                logits = model(batch)
                objective = binary_objective(logits, batch.target)
                if schedule.proximal_weight:
                    penalty = proximal_penalty(model.shared, self.shared)
                    if schedule.exchange is Exchange.PROXIMAL:
                        penalty = penalty + proximal_penalty(model.readout, self.heads[site])
                    objective = objective + schedule.proximal_weight * penalty
                torch.autograd.backward(objective)
                if any(
                    p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()
                ):
                    raise FloatingPointError("missing or non-finite local gradient")
                optimiser.step()
                seen += len(logits)
                steps += 1
                total += float(objective.detach()) * len(logits)
        shared = snapshot(model.shared)
        readout = snapshot(model.readout)
        if not all(torch.isfinite(x).all() for x in readout.values()):
            raise FloatingPointError("non-finite local readout")
        size = state_size(shared)
        if schedule.exchange is not Exchange.PERSONAL:
            size += state_size(readout)
        receipt = Receipt(site, len(dataset), steps, seen, total, size, size)
        return LocalUpdate(shared, readout, receipt)

    def advance(self, datasets: Mapping[str, LocalImages]) -> list[Receipt]:
        if set(datasets) != set(self.sites):
            raise ValueError("training sites differ from the declared federation")
        if self.round >= self.schedule.rounds:
            raise ValueError("round budget exhausted")
        updates = {site: self.local_fit(site, datasets[site]) for site in self.sites}
        shared = common_state([(u.receipt.rounds, u.shared) for u in updates.values()])
        if self.schedule.exchange is Exchange.PERSONAL:
            heads = {site: u.readout for site, u in updates.items()}
        else:
            mean = common_state([(u.receipt.rounds, u.readout) for u in updates.values()])
            heads = {site: deepcopy(mean) for site in self.sites}
        self.shared = shared
        self.heads = heads
        self.round += 1
        return [u.receipt for u in updates.values()]

    def signature(self) -> str:
        payload = {
            "model": asdict(self.design),
            "schedule": asdict(self.schedule),
            "sites": self.sites,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def persist(self, root: Path, cohort_digest: str) -> Path:
        if self.round < 1:
            raise ValueError("no committed training round")
        root.mkdir(parents=True, exist_ok=True)
        name = f"round-{self.round:04d}"
        final = root / name
        if final.exists():
            raise FileExistsError("round already committed")
        from tempfile import TemporaryDirectory

        with TemporaryDirectory(dir=root) as temp:
            stage = Path(temp) / name
            atomic_torch(stage / "shared.pt", self.shared)
            atomic_torch(stage / "initial.pt", self.initial)
            for site, head in self.heads.items():
                atomic_torch(stage / "local" / site / "readout.pt", head)
            files = {p.relative_to(stage).as_posix(): file_digest(p) for p in stage.rglob("*.pt")}
            descriptor = {
                "round": self.round,
                "signature": self.signature(),
                "seed": self.schedule.seed,
                "cohort": cohort_digest,
                "files": files,
            }
            atomic_text(stage / "commit.json", json.dumps(descriptor, sort_keys=True))
            stage.rename(final)
        return final

    def restore(self, folder: Path, cohort_digest: str) -> None:
        descriptor = json.loads((folder / "commit.json").read_text())
        if descriptor["signature"] != self.signature() or descriptor["cohort"] != cohort_digest:
            raise ValueError("training configuration or cohort differs")
        number = descriptor["round"]
        if type(number) is not int or not 1 <= number <= self.schedule.rounds:
            raise ValueError("invalid communication round")
        names = {"shared.pt", "initial.pt", *(f"local/{s}/readout.pt" for s in self.sites)}
        if set(descriptor["files"]) != names:
            raise ValueError("state file list differs")

        def load(name: str, module: nn.Module) -> State:
            path = folder / name
            if file_digest(path) != descriptor["files"][name]:
                raise ValueError("state file integrity check failed")
            state: State = torch.load(path, map_location="cpu", weights_only=True)
            reference = module.state_dict()
            if state.keys() != reference.keys() or any(
                t.shape != reference[k].shape
                or t.dtype != reference[k].dtype
                or not torch.isfinite(t).all()
                for k, t in state.items()
            ):
                raise ValueError("incompatible saved tensor")
            return state

        shared = load("shared.pt", self.model.shared)
        initial = load("initial.pt", self.model.readout)
        heads = {s: load(f"local/{s}/readout.pt", self.model.readout) for s in self.sites}
        self.shared, self.initial, self.heads, self.round = shared, initial, heads, number
        set_seed(self.schedule.seed)
