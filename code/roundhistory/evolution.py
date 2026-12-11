from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .images import Batch


class Scan(StrEnum):
    INTERVAL = "interval"
    GATED = "lstm"
    ATTENTION = "attention"


@dataclass(frozen=True)
class Design:
    width: int
    state: int
    head: int
    scan: Scan = Scan.INTERVAL
    clock: bool = True
    tissue: bool = True
    history: bool = True
    drift: bool = True
    expansion: int = 2

    def __post_init__(self) -> None:
        if min(self.width, self.state, self.head) < 2:
            raise ValueError("model widths must be at least two")
        if self.expansion < 1:
            raise ValueError("invalid expansion factor")
        if self.scan is Scan.ATTENTION and self.state % 2:
            raise ValueError("two attention heads require even state width")


class ResidualViews(nn.Module):
    def __init__(self, incoming: int, outgoing: int) -> None:
        super().__init__()
        self.down = nn.Conv2d(incoming, outgoing, 3, stride=2, padding=1, bias=False)
        self.norm = nn.GroupNorm(1, outgoing)
        self.same = nn.Conv2d(outgoing, outgoing, 3, padding=1, bias=False)
        self.finish = nn.GroupNorm(1, outgoing)
        self.short = nn.Conv2d(incoming, outgoing, 1, stride=2, bias=False)

    def forward(self, image: Tensor) -> Tensor:
        branch = F.silu(self.norm(self.down(image)))
        return F.silu(self.short(image) + self.finish(self.same(branch)))


class ImageDescription(nn.Module):
    def __init__(self, width: int, state: int, expansion: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            ResidualViews(1, width),
            ResidualViews(width, expansion * width),
            ResidualViews(expansion * width, expansion**2 * width),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(expansion**2 * width, state),
        )
        self.view_weight = nn.Linear(state, 1)

    def forward(self, pixels: Tensor, available: Tensor) -> Tensor:
        if pixels.ndim != 6 or pixels.shape[:3] != available.shape:
            raise ValueError("image array and view mask disagree")
        encoded = self.layers(pixels[available])
        features = encoded.new_zeros((*available.shape, encoded.shape[-1]))
        features[available] = encoded
        scores = self.view_weight(features).squeeze(-1)
        scores = scores.masked_fill(~available, torch.finfo(scores.dtype).min)
        weights = scores.softmax(-1) * available
        return torch.sum(weights.unsqueeze(-1) * features, dim=2)


@dataclass(frozen=True)
class Trajectory:
    states: Tensor
    final: Tensor
    rates: Tensor
    movement: Tensor
    valid: Tensor


def last_valid(seq: Tensor, valid: Tensor) -> Tensor:
    count = valid.sum(1)
    if torch.any(count < 1):
        raise ValueError("empty round sequence")
    return seq[torch.arange(len(seq), device=seq.device), count - 1]


class DensityEvolution(nn.Module):
    def __init__(self, design: Design) -> None:
        super().__init__()
        self.design = design
        categories = 4 if design.tissue else 1
        self.raw_decay = nn.Parameter(torch.full((categories, design.state), -3.0))
        self.drive = nn.Linear(design.state, design.state, bias=False)

    def forward(
        self, descriptions: Tensor, gaps: Tensor, density: Tensor, valid: Tensor
    ) -> Trajectory:
        if (
            descriptions.shape[:2] != valid.shape
            or gaps.shape != valid.shape
            or density.shape != valid.shape
        ):
            raise ValueError("incompatible sequence shapes")
        states = []
        rates = []
        old = torch.zeros_like(descriptions[:, 0])
        prior_input = torch.zeros_like(old)
        driven = self.drive(descriptions)
        for pos in range(descriptions.shape[1]):
            active = valid[:, pos, None]
            elapsed = gaps[:, pos, None]
            step = elapsed if self.design.clock else torch.ones_like(elapsed)
            classes = density[:, pos] if self.design.tissue else torch.zeros_like(density[:, pos])
            generator = -F.softplus(self.raw_decay[classes])
            carried = torch.exp(generator * step) * old
            current = carried + driven[:, pos]
            stable = carried + prior_input
            moved = torch.linalg.vector_norm(current - stable, dim=1)
            months = elapsed.squeeze(1)
            comparable = valid[:, pos] & (months > 0)
            rate = torch.where(comparable, moved / months.clamp_min(1e-7), torch.zeros_like(moved))
            states.append(torch.where(active, current, old))
            rates.append(rate)
            old = states[-1]
            prior_input = torch.where(active, driven[:, pos], prior_input)
        path = torch.stack(states, dim=1)
        change = torch.stack(rates, dim=1)
        total = (change * gaps).sum(dim=1)
        return Trajectory(path, last_valid(path, valid), change, total, valid)


class ComparisonScan(nn.Module):
    def __init__(self, design: Design) -> None:
        super().__init__()
        self.kind = design.scan
        self.gated: nn.LSTM | None = None
        self.attention: nn.TransformerEncoderLayer | None = None
        if self.kind is Scan.GATED:
            self.gated = nn.LSTM(design.state, design.state, batch_first=True)
        elif self.kind is Scan.ATTENTION:
            self.attention = nn.TransformerEncoderLayer(
                design.state, 2, 4 * design.state, dropout=0.0, batch_first=True
            )
        else:
            raise ValueError("comparison requires attention or gated recurrence")

    def positional(self, features: Tensor) -> Tensor:
        dimension = features.size(-1)
        phase = torch.arange(features.size(1), device=features.device, dtype=features.dtype)[
            :, None
        ]
        frequencies = torch.exp(
            torch.arange(0, dimension, 2, device=features.device) * (-math.log(10000) / dimension)
        )
        angle = phase * frequencies
        return torch.stack((angle.sin(), angle.cos()), dim=-1).flatten(1)[:, :dimension]

    def forward(self, features: Tensor, gaps: Tensor, valid: Tensor) -> Trajectory:
        if self.gated is not None:
            path, _ = self.gated(features)
        else:
            if self.attention is None:
                raise RuntimeError("missing attention block")
            mask = torch.ones(
                (features.size(1), features.size(1)), device=features.device, dtype=torch.bool
            ).triu(1)
            path = self.attention(
                features + self.positional(features), src_mask=mask, src_key_padding_mask=~valid
            )
        distances = torch.linalg.vector_norm(path[:, 1:] - path[:, :-1], dim=-1) * valid[:, 1:]
        rates = F.pad(distances / gaps[:, 1:].clamp_min(1e-7), (1, 0))
        return Trajectory(path, last_valid(path, valid), rates, distances.sum(1), valid)


class SharedHistory(nn.Module):
    def __init__(self, design: Design) -> None:
        super().__init__()
        self.design = design
        self.encoder = ImageDescription(design.width, design.state, design.expansion)
        self.evolution = (
            DensityEvolution(design) if design.scan is Scan.INTERVAL else ComparisonScan(design)
        )

    def forward(self, batch: Batch) -> Trajectory:
        valid = batch.valid
        gaps = batch.elapsed
        density = batch.density
        if self.design.history:
            features = self.encoder(batch.pixels, batch.views)
        else:
            final = valid.sum(1) - 1
            row = torch.arange(len(final), device=final.device)
            features = self.encoder(
                batch.pixels[row, final][:, None], batch.views[row, final][:, None]
            )
            gaps = torch.zeros_like(gaps[:, :1])
            density = density[row, final][:, None]
            valid = torch.ones_like(valid[:, :1])
        if isinstance(self.evolution, DensityEvolution):
            path: Trajectory = self.evolution(features, gaps, density, valid)
        else:
            path = self.evolution(features, gaps, valid)
        return path


class LocalReadout(nn.Module):
    def __init__(self, design: Design) -> None:
        super().__init__()
        self.drift = design.drift
        self.layers = nn.Sequential(
            nn.Linear(design.state + int(design.drift), design.head),
            nn.SiLU(),
            nn.Linear(design.head, 1),
        )

    def forward(self, path: Trajectory) -> Tensor:
        final = (
            torch.cat((path.final, path.movement.unsqueeze(-1)), dim=1)
            if self.drift
            else path.final
        )
        logits: Tensor = self.layers(final)
        return logits.squeeze(-1)


class ScreeningModel(nn.Module):
    def __init__(self, design: Design) -> None:
        super().__init__()
        self.shared = SharedHistory(design)
        self.readout = LocalReadout(design)

    def forward(self, batch: Batch) -> Tensor:
        output: Tensor = self.readout(self.shared(batch))
        return output

    def parameter_counts(self) -> dict[str, int]:
        head = sum(value.numel() for value in self.readout.parameters())
        shared = sum(value.numel() for value in self.shared.parameters())
        return {"shared": shared, "readout": head, "total": head + shared}


def binary_objective(logits: Tensor, targets: Tensor) -> Tensor:
    if logits.shape != targets.shape or logits.numel() == 0:
        raise ValueError("logits and targets require identical nonempty shapes")
    if not torch.isfinite(logits).all() or not ((targets == 0) | (targets == 1)).all():
        raise ValueError("invalid logits or labels")
    return F.binary_cross_entropy_with_logits(logits, targets)


def proximal_penalty(model: nn.Module, anchor: dict[str, Tensor]) -> Tensor:
    terms = []
    for name, parameter in model.named_parameters():
        terms.append(torch.sum((parameter - anchor[name].to(parameter)) ** 2))
    return torch.stack(terms).sum() / 2
