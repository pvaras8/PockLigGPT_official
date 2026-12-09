from pathlib import Path

import pytest

import csv

from pockliggpt.generation import Checkpoint, allocate_budget, load_checkpoints, select_checkpoints
from scripts.generate_multi_checkpoint import molecular_identity


def checkpoints(rewards):
    return [Checkpoint(index + 1, reward, Path(f"e{index + 1}.pt")) for index, reward in enumerate(rewards)]


def test_best_per_window_and_global_best():
    selected = select_checkpoints(checkpoints(list(range(1, 31))), "best_per_window", 5)
    assert [item.epoch for item in selected] == [6, 12, 18, 24, 30]


def test_best_only_tie_is_deterministic():
    assert select_checkpoints(checkpoints([2, 3, 3]), "best_only")[0].epoch == 2


def test_explicit_epochs_preserve_requested_order():
    selected = select_checkpoints(checkpoints([1, 2, 3]), "explicit_epochs", explicit_epochs=[3, 1])
    assert [item.epoch for item in selected] == [3, 1]


def test_weighted_budget_is_exact_and_positive():
    selected = checkpoints([1, 2, 3, 4, 5])
    allocation = allocate_budget(selected, 10000, "reward_weighted", 2.0)
    assert sum(allocation) == 10000
    assert min(allocation) > 0
    assert allocation == allocate_budget(selected, 10000, "reward_weighted", 2.0)


def test_invalid_weighted_rewards_are_rejected():
    with pytest.raises(ValueError, match="positive rewards"):
        allocate_budget(checkpoints([1, 0]), 10)


def test_checkpoint_discovery_deduplicates_alias_contents(tmp_path):
    first = tmp_path / "epoch.pt"; first.write_bytes(b"same")
    alias = tmp_path / "best.pt"; alias.write_bytes(b"same")
    metadata = tmp_path / "rewards.csv"
    with metadata.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", "reward", "checkpoint_path"])
        writer.writeheader()
        writer.writerows([
            {"epoch": 1, "reward": 2.0, "checkpoint_path": first},
            {"epoch": 1, "reward": 2.0, "checkpoint_path": alias},
        ])
    loaded = load_checkpoints(metadata)
    assert len(loaded) == 1


def test_checkpoint_discovery_rejects_missing_and_nonfinite_rewards(tmp_path):
    checkpoint = tmp_path / "epoch.pt"; checkpoint.write_bytes(b"x")
    metadata = tmp_path / "rewards.csv"
    metadata.write_text(f"epoch,reward,checkpoint_path\n1,nan,{checkpoint}\n")
    with pytest.raises(ValueError, match="finite"):
        load_checkpoints(metadata)


def test_global_identity_deduplicates_equivalent_smiles_and_preserves_stereo():
    assert molecular_identity("CCO") == molecular_identity("OCC")
    assert molecular_identity("F[C@H](Cl)Br") != molecular_identity("F[C@@H](Cl)Br")
    assert molecular_identity("not-smiles") is None
