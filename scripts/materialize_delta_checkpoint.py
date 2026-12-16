#!/usr/bin/env python3
"""Export STAR-VAE .delta.pt checkpoints to standalone .ckpt files.

Delta checkpoints load directly through ``CVAELightningModule.load_from_checkpoint``
without manual merging. Use this script only when an external tool or workflow
needs a self-contained standalone ``.ckpt`` file on disk.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path, PurePosixPath

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bmfm_sm_gen.utils.delta_checkpoint import materialize_delta_file


def _default_output_for_delta(delta_path: Path, checkpoint_dir: Path | None, output_dir: Path | None) -> Path:
    name = delta_path.name
    if name.endswith(".delta.pt"):
        ckpt_name = name[: -len(".delta.pt")] + ".ckpt"
    else:
        ckpt_name = delta_path.stem + ".ckpt"
    if output_dir is not None and checkpoint_dir is not None:
        rel = delta_path.resolve().relative_to(checkpoint_dir.resolve())
        return output_dir / rel.parent / ckpt_name
    if output_dir is not None:
        return output_dir / ckpt_name
    return delta_path.with_name(ckpt_name)


def _select_delta_entries(manifest: dict, select_spec: str) -> list[tuple[str, dict]]:
    models = manifest.get("models") or {}
    delta_entries = [
        (model_id, entry)
        for model_id, entry in models.items()
        if entry.get("format") == "delta" or str(entry.get("checkpoint", "")).endswith(".delta.pt")
    ]
    tokens = [token.strip() for token in select_spec.split(",") if token.strip()]
    if not tokens:
        raise ValueError("--select must be non-empty")

    chosen: dict[str, dict] = {}
    study_aliases = {
        "c1": {"sa_conditioning", "c1"},
        "conditioning": {"sa_conditioning", "c1"},
        "sa_conditioning": {"sa_conditioning", "c1"},
        "c1_pooling": {"sa_pooling_sensitivity", "c1_pooling"},
        "pooling": {"sa_pooling_sensitivity", "c1_pooling"},
        "sa_pooling_sensitivity": {"sa_pooling_sensitivity", "c1_pooling"},
        "c2": {"sa_schedules", "c2"},
        "adaptation": {"sa_schedules", "c2"},
        "schedules": {"sa_schedules", "c2"},
        "sa_schedules": {"sa_schedules", "c2"},
        "c3": {"chembl_bioactivity", "c3"},
        "activity": {"chembl_bioactivity", "c3"},
        "bioactivity": {"chembl_bioactivity", "c3"},
        "chembl_bioactivity": {"chembl_bioactivity", "c3"},
    }
    for token in tokens:
        lower = token.lower()
        if lower == "all":
            for model_id, entry in delta_entries:
                chosen[model_id] = entry
            continue
        if lower in study_aliases:
            study_keys = study_aliases[lower]
            matched = [
                (model_id, entry)
                for model_id, entry in delta_entries
                if str(entry.get("study", "")).lower() in study_keys
            ]
            if not matched:
                raise ValueError(f"No delta checkpoints found for study '{token}'")
            for model_id, entry in matched:
                chosen[model_id] = entry
            continue

        matched = [
            (model_id, entry)
            for model_id, entry in delta_entries
            if model_id == token or entry.get("checkpoint") == token
        ]
        if not matched:
            raise ValueError(
                f"Unknown delta selector '{token}'. Use all, sa_conditioning (c1), "
                "sa_pooling_sensitivity (c1_pooling), sa_schedules (c2), "
                "chembl_bioactivity (c3), a model ID, or a manifest relative path."
            )
        for model_id, entry in matched:
            chosen[model_id] = entry

    return sorted(chosen.items(), key=lambda item: item[1]["checkpoint"])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Materialize STAR-VAE .delta.pt checkpoints into standalone .ckpt files."
    )
    parser.add_argument(
        "--delta",
        type=Path,
        help="Path to a single .delta.pt file to materialize.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Destination .ckpt path for --delta (default: sibling .ckpt).",
    )
    parser.add_argument(
        "--base",
        type=Path,
        help="Explicit path to base checkpoint (default: auto-resolved from checkpoint directory).",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=REPO_ROOT / "checkpoints",
        help="Extracted checkpoints root directory for batch --select mode.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=REPO_ROOT / "checkpoint_bundle.json",
        help="Bundle manifest JSON for --select and --list modes.",
    )
    parser.add_argument(
        "--select",
        type=str,
        help=(
            "Batch selector: all, sa_conditioning (c1), sa_pooling_sensitivity (c1_pooling), "
            "sa_schedules (c2), chembl_bioactivity (c3), or comma-separated model IDs / relative paths."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Optional separate output directory for batch --select mode (default: alongside .delta.pt files).",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all delta checkpoints declared in --manifest and exit.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing standalone .ckpt outputs.",
    )
    args = parser.parse_args()

    if args.list:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        entries = _select_delta_entries(manifest, "all")
        for model_id, entry in entries:
            print(f"{model_id}\t{entry.get('study', '-')}\t{entry['checkpoint']}")
        print(f"Total delta checkpoints: {len(entries)}", file=sys.stderr)
        return

    if args.delta and args.select:
        parser.error("Use either --delta (single file) or --select (batch), not both.")
    if not args.delta and not args.select:
        parser.error("Specify --delta PATH, --select SPEC, or --list.")

    if args.delta:
        output_path = args.output or _default_output_for_delta(args.delta, None, args.output_dir)
        result = materialize_delta_file(
            args.delta,
            output_path,
            base_checkpoint_path=args.base,
            force=args.force,
            verify_sha256=True,
        )
        print(
            f"Materialized {result['output']} "
            f"(file_sha256={result['output_sha256'][:12]}..., "
            f"state_sha256={result['full_state_sha256'][:12]}...)"
        )
        return

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    selected = _select_delta_entries(manifest, args.select)
    checkpoint_dir = args.checkpoint_dir.expanduser().resolve(strict=True)
    output_dir = args.output_dir.expanduser().resolve(strict=False) if args.output_dir else None

    materialized = 0
    skipped = 0
    for model_id, entry in selected:
        rel_parts = PurePosixPath(entry["checkpoint"]).parts
        delta_path = checkpoint_dir.joinpath(*rel_parts)
        if not delta_path.is_file():
            raise FileNotFoundError(
                f"Delta checkpoint missing for {model_id}: {delta_path}"
            )
        out_path = _default_output_for_delta(delta_path, checkpoint_dir, output_dir)
        if out_path.exists() and not args.force:
            skipped += 1
            print(f"Skipped existing {out_path} (pass --force to overwrite)")
            continue
        result = materialize_delta_file(
            delta_path,
            out_path,
            base_checkpoint_path=args.base,
            force=args.force,
            verify_sha256=True,
        )
        materialized += 1
        print(
            f"[{materialized}/{len(selected)}] {model_id} -> {result['output']} "
            f"(state_sha256={result['full_state_sha256'][:12]}...)"
        )

    print(
        f"Done: materialized {materialized}, skipped {skipped} "
        f"(total selected: {len(selected)})."
    )


if __name__ == "__main__":
    main()
