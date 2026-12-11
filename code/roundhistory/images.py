from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

from .records import Archive, Endpoint, History, RecordError, Round, endpoint


@dataclass(frozen=True)
class Labelled:
    history: History
    outcome: Endpoint


def observable(
    archive: Archive, histories: Sequence[History], freeze: date
) -> tuple[list[Labelled], int]:
    accepted = []
    censored = 0
    for history in histories:
        exam = history.index
        result = endpoint(exam, archive.outcomes[exam.key], freeze)
        if result.label is None:
            censored += 1
        else:
            accepted.append(Labelled(history, result))
    return accepted, censored


@dataclass(frozen=True)
class ImagePolicy:
    side: int
    lower: float
    upper: float

    def __post_init__(self) -> None:
        if self.side < 8 or not 0 <= self.lower < self.upper <= 1:
            raise ValueError("invalid pixel normalisation settings")


def image_path(root: Path, exam: Round) -> Path:
    if exam.site not in {"A", "B", "C", "D", "E", "F"} or exam.number < 0:
        raise RecordError("invalid image key")
    path = root / "pixels" / exam.site / f"{exam.number}.npy"
    if not path.resolve().is_relative_to(root.resolve()):
        raise RecordError("pixel array resolves outside the archive")
    return path


def pixel_array(root: Path, exam: Round) -> np.ndarray:
    pixels = np.load(image_path(root, exam), allow_pickle=False)
    if not isinstance(pixels, np.ndarray) or pixels.dtype.kind not in "uif":
        raise RecordError("expected numeric image array")
    if pixels.ndim == 2:
        pixels = pixels[None]
    if pixels.ndim != 3 or min(pixels.shape) < 1:
        raise RecordError("expected views by height by width")
    if not np.isfinite(pixels).all():
        raise RecordError("image contains non-finite pixels")
    return np.asarray(pixels)


def normalize(pixels: np.ndarray, policy: ImagePolicy) -> Tensor:
    image = torch.tensor(pixels, dtype=torch.float32).unsqueeze(1)
    flattened = image.flatten(1)
    low = torch.quantile(flattened, policy.lower, dim=1).view(-1, 1, 1, 1)
    high = torch.quantile(flattened, policy.upper, dim=1).view(-1, 1, 1, 1)
    scaled = ((image - low) / (high - low).clamp_min(1e-7)).clamp(0, 1)
    height, width = image.shape[-2:]
    factor = policy.side / max(height, width)
    size = max(1, round(height * factor)), max(1, round(width * factor))
    scaled = torch.nn.functional.interpolate(
        scaled, size, mode="bilinear", align_corners=False, antialias=True
    )
    vertical = policy.side - size[0]
    horizontal = policy.side - size[1]
    return torch.nn.functional.pad(
        scaled,
        (horizontal // 2, horizontal - horizontal // 2, vertical // 2, vertical - vertical // 2),
    )


@dataclass(frozen=True)
class Series:
    pixels: tuple[Tensor, ...]
    elapsed: Tensor
    density: Tensor
    label: int


class LocalImages(Dataset[Series]):
    def __init__(self, root: Path, records: Sequence[Labelled], policy: ImagePolicy) -> None:
        self.root = root
        self.records = tuple(records)
        self.policy = policy
        if len({item.history.index.site for item in records}) > 1:
            raise ValueError("local archive spans multiple sites")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Series:
        record = self.records[index]
        seq = record.history.sequence
        gaps = [
            0.0,
            *((later.day - earlier.day).days / 30.4375 for earlier, later in zip(seq, seq[1:])),
        ]
        label = record.outcome.label
        if label is None:
            raise RecordError("unresolved endpoint cannot enter a binary batch")
        return Series(
            tuple(normalize(pixel_array(self.root, item), self.policy) for item in seq),
            torch.tensor(gaps),
            torch.tensor(["abcd".index(item.density) for item in seq]),
            label,
        )


@dataclass(frozen=True)
class Batch:
    pixels: Tensor
    views: Tensor
    valid: Tensor
    elapsed: Tensor
    density: Tensor
    target: Tensor

    def to(self, device: torch.device) -> Batch:
        return Batch(
            *(
                x.to(device)
                for x in (
                    self.pixels,
                    self.views,
                    self.valid,
                    self.elapsed,
                    self.density,
                    self.target,
                )
            )
        )


def collate(items: Sequence[Series]) -> Batch:
    if not items or any(len(item.pixels) < 2 for item in items):
        raise RecordError("a training series requires an index and a prior")
    count = len(items)
    rounds = max(len(item.pixels) for item in items)
    views = max(image.shape[0] for item in items for image in item.pixels)
    shape = items[0].pixels[0].shape[1:]
    pixels = torch.zeros((count, rounds, views, *shape))
    present = torch.zeros((count, rounds, views), dtype=torch.bool)
    density = torch.zeros((count, rounds), dtype=torch.long)
    elapsed = torch.zeros((count, rounds))
    for row, item in enumerate(items):
        length = len(item.pixels)
        if item.density.shape != (length,) or item.elapsed.shape != (length,):
            raise RecordError("round metadata lengths differ")
        if item.elapsed[0] != 0 or (item.elapsed[1:] <= 0).any():
            raise RecordError("invalid interval between screens")
        if (
            not torch.isfinite(item.elapsed).all()
            or not ((item.density >= 0) & (item.density < 4)).all()
        ):
            raise RecordError("invalid elapsed time or density")
        if item.label not in (0, 1):
            raise RecordError("nonbinary target")
        for pos, image in enumerate(item.pixels):
            nview = image.shape[0]
            if nview < 1 or image.shape[1:] != shape:
                raise RecordError("invalid view shape")
            pixels[row, pos, :nview] = image
            present[row, pos, :nview] = True
        density[row, :length] = item.density
        elapsed[row, :length] = item.elapsed
    target = torch.tensor([item.label for item in items], dtype=torch.float32)
    return Batch(pixels, present, present.any(-1), elapsed, density, target)


def minibatches(dataset: LocalImages, size: int, generator: torch.Generator) -> Iterator[Batch]:
    if size < 1:
        raise ValueError("batch size must be positive")
    order = torch.randperm(len(dataset), generator=generator).tolist()
    for start in range(0, len(order), size):
        yield collate([dataset[i] for i in order[start : start + size]])
