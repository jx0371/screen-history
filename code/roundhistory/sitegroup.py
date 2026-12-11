from __future__ import annotations

import json
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypeVar

import torch
import torch.distributed as dist

from .experiment import Cohort, Protocol, training_fingerprint
from .federation import (
    Exchange,
    Federation,
    State,
    atomic_text,
    atomic_torch,
    file_digest,
    state_size,
)
from .images import LocalImages
from .records import Arm

T = TypeVar("T")


def aligned_stage(action: Callable[[], T]) -> T:
    try:
        result = action()
    except Exception as error:
        success = torch.zeros(1, dtype=torch.int64)
        dist.all_reduce(success, op=dist.ReduceOp.MIN)
        raise RuntimeError("local site stage failed") from error
    success = torch.ones(1, dtype=torch.int64)
    dist.all_reduce(success, op=dist.ReduceOp.MIN)
    if not success.item():
        raise RuntimeError("a peer could not complete its site stage")
    return result


def weighted_exchange(local: State, rounds: int) -> State:
    denominator = torch.tensor([rounds], dtype=torch.int64)
    dist.all_reduce(denominator)
    if denominator.item() <= 0:
        raise ValueError("empty federation")
    result = {}
    for key, value in sorted(local.items()):
        contribution = value.detach().cpu().to(torch.float64) * rounds
        dist.all_reduce(contribution)
        result[key] = (contribution / denominator.item()).to(value.dtype)
    return result


def require_consensus(value: str) -> None:
    import hashlib

    digest = list(hashlib.sha256(value.encode()).digest())
    low = torch.tensor(digest, dtype=torch.int64)
    high = low.clone()
    dist.all_reduce(low, op=dist.ReduceOp.MIN)
    dist.all_reduce(high, op=dist.ReduceOp.MAX)
    if not torch.equal(low, high):
        raise ValueError("site configurations or starting shared states differ")


def local_archive(path: Path, site: str, protocol: Protocol) -> LocalImages:
    cohort = Cohort.from_root(path, protocol)
    if {exam.site for exam in cohort.archive.index.values()} != {site}:
        raise ValueError("a rank may open only its site's archive")
    groups = cohort.local_data(path, Arm.DEVELOPMENT, protocol)
    if site not in groups:
        raise ValueError("no local development rounds")
    return groups[site]


def persist_local(root: Path, model: Federation, site: str, signature: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    label = f"round-{model.round:04d}"
    final = root / label
    with TemporaryDirectory(dir=root) as temp:
        stage = Path(temp) / label
        atomic_torch(stage / "evolution.pt", model.shared)
        atomic_torch(stage / "readout.pt", model.heads[site])
        commit = {
            "site": site,
            "round": model.round,
            "signature": model.signature(),
            "cohort": signature,
            "shared": file_digest(stage / "evolution.pt"),
            "local": file_digest(stage / "readout.pt"),
        }
        atomic_text(stage / "commit.json", json.dumps(commit, sort_keys=True))
        if final.exists():
            previous = json.loads((final / "commit.json").read_text())
            if (
                previous != commit
                or file_digest(final / "readout.pt") != commit["local"]
                or file_digest(final / "evolution.pt") != commit["shared"]
            ):
                raise FileExistsError("conflicting site commit for this round")
        else:
            stage.rename(final)
    return final


def restore_local(path: Path, model: Federation, site: str, signature: str, number: int) -> None:
    commit = json.loads((path / "commit.json").read_text())
    if (commit["site"], commit["round"], commit["signature"], commit["cohort"]) != (
        site,
        number,
        model.signature(),
        signature,
    ):
        raise ValueError("saved site state has a different training identity")
    if (
        file_digest(path / "evolution.pt") != commit["shared"]
        or file_digest(path / "readout.pt") != commit["local"]
    ):
        raise ValueError("saved site state failed its digest check")
    shared: State = torch.load(path / "evolution.pt", map_location="cpu", weights_only=True)
    head: State = torch.load(path / "readout.pt", map_location="cpu", weights_only=True)
    model.model.shared.load_state_dict(shared)
    model.model.readout.load_state_dict(head)
    model.shared = shared
    model.heads[site] = head
    model.round = number


def logical_payload(shared: State, head: State, personal: bool) -> int:
    return state_size(shared) + (0 if personal else state_size(head))


def coordinated_fit(
    data_parent: Path, output_parent: Path, protocol: Protocol, resume_round: int
) -> dict[str, object]:
    if not dist.is_initialized():
        raise RuntimeError("process group is uninitialised")
    sites = tuple(sorted(protocol.sites))
    if len(sites) != dist.get_world_size():
        raise ValueError("one rank required per development site")
    if not 0 <= resume_round <= protocol.schedule.rounds:
        raise ValueError("resume round exceeds training budget")
    site = sites[dist.get_rank()]
    local = aligned_stage(lambda: local_archive(data_parent / site, site, protocol))
    signature = aligned_stage(lambda: training_fingerprint({site: local}))
    network = aligned_stage(
        lambda: Federation(
            protocol.design, protocol.schedule, sites, torch.device(protocol.accelerator)
        )
    )
    require_consensus(f"{network.signature()}:{resume_round}")
    save_dir = output_parent / site
    if resume_round:
        folder = save_dir / f"round-{resume_round:04d}"
        aligned_stage(lambda: restore_local(folder, network, site, signature, resume_round))
        require_consensus(file_digest(folder / "evolution.pt"))
    history = []
    personal = protocol.schedule.exchange is Exchange.PERSONAL
    for _ in range(resume_round, protocol.schedule.rounds):
        update = aligned_stage(lambda: network.local_fit(site, local))
        shared = weighted_exchange(update.shared, len(local))
        head = update.readout if personal else weighted_exchange(update.readout, len(local))
        network.shared = shared
        network.heads[site] = head
        network.round += 1
        aligned_stage(lambda: persist_local(save_dir, network, site, signature))
        history.append(
            {
                "round": network.round,
                "local_steps": update.receipt.steps,
                "objective_per_example": update.receipt.loss_sum / update.receipt.observations,
                "logical_bytes_one_direction": logical_payload(shared, head, personal),
            }
        )
    return {
        "site": site,
        "completed_round": network.round,
        "local_examples": len(local),
        "local_history": history,
    }


def launch_sites(
    data_parent: Path, output_parent: Path, protocol: Protocol, resume_round: int
) -> dict[str, object]:
    dist.init_process_group(backend="gloo", timeout=timedelta(minutes=10))
    try:
        result = coordinated_fit(data_parent, output_parent, protocol, resume_round)
        return result
    finally:
        dist.destroy_process_group()
