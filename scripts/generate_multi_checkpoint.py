#!/usr/bin/env python3
"""Sequential multi-checkpoint generation with global molecular provenance."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from rdkit import Chem

from pockliggpt.generation import allocate_budget, load_checkpoints, select_checkpoints


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reward-metadata", required=True, type=Path)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--selection-strategy", choices=("best_per_window", "best_only", "explicit_epochs"), default="best_per_window")
    parser.add_argument("--num-checkpoints", type=int, default=5)
    parser.add_argument("--explicit-epochs", default="")
    parser.add_argument("--allocation-strategy", choices=("reward_weighted", "uniform"), default="reward_weighted")
    parser.add_argument("--reward-exponent", type=float, default=2.0)
    parser.add_argument("--total-molecules", type=int, default=10000)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--pocket-str-path", required=True, type=Path)
    parser.add_argument("--pocket-emb-path", required=True, type=Path)
    parser.add_argument("--base-checkpoint", type=Path)
    parser.add_argument("--seed-smiles-csv", type=Path)
    parser.add_argument("--seed-smiles-column")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-attempt-multiplier", type=int)
    parser.add_argument(
        "--strict-checkpoint-integrity", action="store_true",
        help="Compute and record full SHA-256 hashes for checkpoint files",
    )
    return parser.parse_args()


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def molecular_identity(generated_smiles: str) -> tuple[str, str] | None:
    """Return stable ID and isomeric canonical SMILES without extra normalization."""
    mol = Chem.MolFromSmiles(generated_smiles)
    if mol is None:
        return None
    canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    return "PG-" + hashlib.sha256(canonical.encode()).hexdigest()[:16], canonical


def main() -> None:
    args = parse_args()
    for path in (args.reward_metadata, args.config, args.pocket_str_path, args.pocket_emb_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    available = load_checkpoints(
        args.reward_metadata, args.checkpoint_dir,
        strict_integrity=args.strict_checkpoint_integrity,
    )
    epochs = [int(value) for value in args.explicit_epochs.split(",") if value.strip()]
    selected = select_checkpoints(available, args.selection_strategy, args.num_checkpoints, epochs)
    allocations = allocate_budget(selected, args.total_molecules, args.allocation_strategy, args.reward_exponent)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    raw_dir = args.output_dir / "raw_by_checkpoint"; raw_dir.mkdir()
    selection_rows, raw_rows, lineage_rows = [], [], []
    unique: dict[str, str] = {}
    invalid = 0
    per_checkpoint = []
    for checkpoint, allocation in zip(selected, allocations):
        seed = args.seed + checkpoint.epoch
        raw_path = raw_dir / f"epoch_{checkpoint.epoch:03d}.csv"
        cmd = [sys.executable, "inference.py", "--config", str(args.config.resolve()), "--checkpoint", str(checkpoint.path), "--num-ligands", str(allocation), "--output", str(raw_path), "--pocket-str-path", str(args.pocket_str_path.resolve()), "--pocket-emb-path", str(args.pocket_emb_path.resolve()), "--device", args.device, "--seed", str(seed)]
        for option, value in (("--base-checkpoint", args.base_checkpoint), ("--seed-smiles-csv", args.seed_smiles_csv), ("--seed-smiles-column", args.seed_smiles_column), ("--batch-size", args.batch_size), ("--dtype", args.dtype), ("--max-attempt-multiplier", args.max_attempt_multiplier)):
            if value is not None: cmd.extend([option, str(value)])
        subprocess.run(cmd, check=True)
        selection_rows.append({"checkpoint_epoch": checkpoint.epoch, "checkpoint_reward": checkpoint.reward, "checkpoint_path": str(checkpoint.path), "checkpoint_file_size": checkpoint.file_size, "checkpoint_modification_time_ns": checkpoint.modification_time_ns, "checkpoint_sha256": checkpoint.sha256 or "", "integrity_mode": "sha256" if args.strict_checkpoint_integrity else "metadata", "weight": checkpoint.reward ** args.reward_exponent if args.allocation_strategy == "reward_weighted" else 1.0, "allocation": allocation, "generation_seed": seed})
        checkpoint_raw = checkpoint_invalid = checkpoint_valid = 0
        for index, row in enumerate(csv.DictReader(raw_path.open(newline="", encoding="utf-8-sig"))):
            generated = str(row.get("SMILES", "")).strip()
            checkpoint_raw += 1
            raw_rows.append({"generated_smiles": generated, "checkpoint_epoch": checkpoint.epoch, "checkpoint_reward": checkpoint.reward, "checkpoint_path": str(checkpoint.path), "generation_seed": seed, "sample_index": index})
            identity = molecular_identity(generated)
            if identity is None:
                invalid += 1; checkpoint_invalid += 1; continue
            molecule_id, canonical = identity
            unique.setdefault(canonical, molecule_id)
            checkpoint_valid += 1
            lineage_rows.append({"molecule_id": molecule_id, "canonical_smiles": canonical, "generated_smiles": generated, "checkpoint_epoch": checkpoint.epoch, "checkpoint_reward": checkpoint.reward, "checkpoint_path": str(checkpoint.path), "generation_seed": seed, "sample_index": index})
        per_checkpoint.append({"epoch": checkpoint.epoch, "requested": allocation, "decoded": checkpoint_raw, "invalid": checkpoint_invalid, "valid": checkpoint_valid})
    write_csv(args.output_dir / "checkpoint_selection.csv", list(selection_rows[0]), selection_rows)
    write_csv(args.output_dir / "generated_raw.csv", list(raw_rows[0]) if raw_rows else ["generated_smiles"], raw_rows)
    write_csv(args.output_dir / "generated_unique.csv", ["molecule_id", "SMILES", "canonical_smiles"], [{"molecule_id": molecule_id, "SMILES": smiles, "canonical_smiles": smiles} for smiles, molecule_id in unique.items()])
    write_csv(args.output_dir / "generation_lineage.csv", ["molecule_id", "canonical_smiles", "generated_smiles", "checkpoint_epoch", "checkpoint_reward", "checkpoint_path", "generation_seed", "sample_index"], lineage_rows)
    summary = {"requested_samples": args.total_molecules, "decoded_samples": len(raw_rows), "invalid_structures": invalid, "valid_samples": len(lineage_rows), "duplicate_valid_samples": len(lineage_rows) - len(unique), "unique_molecules": len(unique), "selected_checkpoints": len(selected), "per_checkpoint": per_checkpoint}
    (args.output_dir / "generation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__": main()
