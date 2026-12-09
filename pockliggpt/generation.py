"""Deterministic checkpoint selection and generation-budget allocation."""

from __future__ import annotations

from dataclasses import dataclass
import csv
import hashlib
import math
from pathlib import Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class Checkpoint:
    epoch: int
    reward: float
    path: Path
    file_size: int = 0
    modification_time_ns: int = 0
    sha256: str | None = None


def load_checkpoints(
    metadata: Path, checkpoint_dir: Path | None = None, *, strict_integrity: bool = False,
) -> list[Checkpoint]:
    rows = list(csv.DictReader(metadata.open(newline="", encoding="utf-8-sig")))
    result: list[Checkpoint] = []
    seen_paths: set[Path] = set()
    seen_hashes: set[str] = set()
    by_epoch: dict[int, Checkpoint] = {}
    for row in rows:
        try:
            epoch = int(row["epoch"])
            reward = float(row["reward"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid epoch/reward metadata row: {row}") from exc
        if epoch <= 0 or not math.isfinite(reward):
            raise ValueError(f"Epoch and reward must be finite and valid: {row}")
        raw = Path(str(row.get("checkpoint_path", "")).strip())
        path = raw if raw.is_absolute() else (checkpoint_dir or metadata.parent) / raw
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        if path in seen_paths:
            continue
        seen_paths.add(path)
        stat = path.stat()
        digest = _sha256(path) if strict_integrity else None
        if digest is not None and digest in seen_hashes:
            continue
        if digest is not None:
            seen_hashes.add(digest)
        checkpoint = Checkpoint(
            epoch, reward, path, stat.st_size, stat.st_mtime_ns, digest,
        )
        previous = by_epoch.get(epoch)
        if previous is not None:
            if previous.reward != reward:
                raise ValueError(f"Checkpoint metadata contains conflicting rewards for epoch {epoch}")
            if strict_integrity and previous.sha256 != digest:
                raise ValueError(f"Checkpoint metadata contains conflicting contents for epoch {epoch}")
            if str(path) < str(previous.path):
                by_epoch[epoch] = checkpoint
            continue
        by_epoch[epoch] = checkpoint
    result = list(by_epoch.values())
    if not result:
        raise ValueError("No usable checkpoints were found")
    return sorted(result, key=lambda item: (item.epoch, str(item.path)))


def select_checkpoints(
    available: list[Checkpoint], strategy: str, count: int = 5,
    explicit_epochs: list[int] | None = None,
) -> list[Checkpoint]:
    if strategy == "best_only":
        return [max(available, key=lambda item: (item.reward, -item.epoch))]
    if strategy == "explicit_epochs":
        requested = explicit_epochs or []
        if not requested or len(requested) != len(set(requested)):
            raise ValueError("explicit_epochs must be a non-empty unique epoch list")
        by_epoch = {item.epoch: item for item in available}
        missing = set(requested) - set(by_epoch)
        if missing:
            raise ValueError(f"Requested checkpoint epochs are unavailable: {sorted(missing)}")
        return [by_epoch[epoch] for epoch in requested]
    if strategy != "best_per_window":
        raise ValueError(f"Unsupported checkpoint selection strategy: {strategy}")
    if count <= 0 or count > len(available):
        raise ValueError("num_checkpoints must be between 1 and the number available")
    selected: list[Checkpoint] = []
    size = len(available)
    for index in range(count):
        start = index * size // count
        end = (index + 1) * size // count
        window = available[start:end]
        selected.append(max(window, key=lambda item: (item.reward, -item.epoch)))
    global_best = max(available, key=lambda item: (item.reward, -item.epoch))
    if global_best not in selected:
        window_index = next(
            index for index in range(count)
            if index * size // count <= available.index(global_best) < (index + 1) * size // count
        )
        selected[window_index] = global_best
    return sorted(set(selected), key=lambda item: item.epoch)


def allocate_budget(
    selected: list[Checkpoint], total: int, strategy: str = "reward_weighted",
    exponent: float = 2.0,
) -> list[int]:
    if total < len(selected) or total <= 0:
        raise ValueError("Generation budget must permit a positive allocation per checkpoint")
    if strategy == "uniform":
        weights = [1.0] * len(selected)
    elif strategy == "reward_weighted":
        rewards = [item.reward for item in selected]
        if any(not math.isfinite(value) or value <= 0 for value in rewards):
            raise ValueError("Reward-weighted allocation requires finite positive rewards")
        if not math.isfinite(exponent) or exponent <= 0:
            raise ValueError("reward_exponent must be finite and positive")
        weights = [value ** exponent for value in rewards]
    else:
        raise ValueError(f"Unsupported allocation strategy: {strategy}")
    if any(not math.isfinite(weight) or weight <= 0 for weight in weights):
        raise ValueError("Allocation weights must be finite and positive")
    exact = [total * weight / sum(weights) for weight in weights]
    allocations = [math.floor(value) for value in exact]
    leftovers = total - sum(allocations)
    order = sorted(range(len(selected)), key=lambda i: (-(exact[i] - math.floor(exact[i])), selected[i].epoch))
    for index in order[:leftovers]:
        allocations[index] += 1
    for recipient in [index for index, value in enumerate(allocations) if value == 0]:
        donors = [index for index, value in enumerate(allocations) if value > 1]
        if not donors:
            raise ValueError("Generation budget cannot provide a positive allocation")
        donor = max(donors, key=lambda index: (allocations[index], -selected[index].epoch))
        allocations[donor] -= 1
        allocations[recipient] = 1
    return allocations
