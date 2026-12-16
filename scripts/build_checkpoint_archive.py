#!/usr/bin/env python3
"""Build the curated STAR-VAE checkpoint archive from local model sources."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import stat
import sys
import tempfile
from collections import OrderedDict
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalized_relative_posix(value: object, *, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a non-empty string")
    if any(character in value for character in ("\\", "\0", "\n", "\r")):
        raise ValueError(f"Unsafe {field}: {value!r}")
    path = PurePosixPath(value)
    if path.is_absolute() or value.startswith("/"):
        raise ValueError(f"Unsafe {field}: {value!r}")
    if any(part in ("", ".", "..") for part in value.split("/")):
        raise ValueError(f"Unsafe {field}: {value!r}")
    if path.parts and path.parts[0].endswith(":"):
        raise ValueError(f"Unsafe {field}: {value!r}")
    normalized = path.as_posix()
    if normalized != value:
        raise ValueError(f"Non-normalized {field}: {value!r}")
    return normalized


def manifest_members(manifest: dict) -> tuple[str, list[str]]:
    root = normalized_relative_posix(manifest.get("root"), field="manifest root")
    raw_members = [entry["checkpoint"] for entry in manifest["models"].values()]
    raw_members.extend(manifest.get("additional_files", []))
    members = [
        normalized_relative_posix(member, field="manifest member")
        for member in raw_members
    ]
    duplicates = sorted({member for member in members if members.count(member) > 1})
    if duplicates:
        raise ValueError(f"Duplicate manifest members: {duplicates}")
    return root, sorted(members)


def _check_regular_within(root: Path, rel_parts: tuple[str, ...], label: str) -> Path:
    current = root
    for part in rel_parts:
        current = current / part
        if current.is_symlink():
            raise ValueError(f"Archive input may not be a symlink: {label}")
    try:
        resolved = current.resolve(strict=True)
        resolved.relative_to(root)
    except (FileNotFoundError, ValueError) as error:
        raise ValueError(f"Archive input escapes or is missing: {label}") from error
    if not stat.S_ISREG(resolved.stat(follow_symlinks=False).st_mode):
        raise ValueError(f"Archive input is not a regular file: {label}")
    return resolved


CONDITIONING_ROUTE_TO_SOURCE = {
    "no_label": "p0q0d0",
    "film_only": "p0q0d1",
    "post_only": "p0q1d0",
    "post_film": "p0q1d1",
    "prior_only": "p1q0d0",
    "prior_film": "p1q0d1",
    "prior_post": "p1q1d0",
    "full": "p1q1d1",
}

POOLING_MODE_TO_SOURCE = {
    "all_positions": "plain",
    "nonpadding": "masked",
}

SCHEDULE_TO_SOURCE = {
    "joint": "arm_a",
    "staged_freeze": "arm_b",
    "cond_only": "arm_c",
    "staged_joint": "arm_d",
}


def _resolve_study_member(studies_root: Path, member: str) -> Path:
    parts = PurePosixPath(member).parts
    if len(parts) < 3 or parts[0] != "controlled_studies":
        raise ValueError(f"Not a controlled_studies member: {member}")

    section = parts[1]
    if section == "vocabs" and len(parts) == 3 and parts[2].startswith("moses_"):
        asset_name = parts[2][len("moses_") :]
        return _check_regular_within(studies_root, ("assets", "moses", asset_name), member)

    filename = parts[-1]
    if filename.startswith("selected."):
        kind = "selected"
    elif filename.startswith("final."):
        kind = "final"
    else:
        raise ValueError(f"Expected selected.* or final.* for {member}")

    if section == "representation" and len(parts) == 5:
        stage, run_id = parts[2], parts[3]
        if stage == "moses_pretrain":
            run_parts = ("pretrain", "runs", run_id)
        elif stage == "sa_adapted":
            run_parts = ("representation", "runs", run_id)
        else:
            raise ValueError(f"Unsupported representation stage in {member}")
    elif section == "sa_conditioning" and len(parts) == 4:
        route_part, seed_part = parts[2].rsplit("_seed", 1)
        if route_part not in CONDITIONING_ROUTE_TO_SOURCE:
            raise ValueError(f"Unknown SA conditioning route '{route_part}' in {member}")
        src_route = CONDITIONING_ROUTE_TO_SOURCE[route_part]
        run_parts = ("conditioning", "runs", f"{src_route}_seed{seed_part}")
    elif section == "sa_pooling_sensitivity" and len(parts) == 4:
        run_id = parts[2]
        prefix, seed_part = run_id.rsplit("_seed", 1)
        matched_pool = None
        for pool_name, src_pool in POOLING_MODE_TO_SOURCE.items():
            if prefix.startswith(f"{pool_name}_"):
                matched_pool = (src_pool, prefix[len(pool_name) + 1 :])
                break
        if matched_pool is None:
            raise ValueError(f"Unknown pooling mode in {member}")
        src_pool, route_part = matched_pool
        if route_part not in CONDITIONING_ROUTE_TO_SOURCE:
            raise ValueError(f"Unknown pooling route '{route_part}' in {member}")
        src_route = CONDITIONING_ROUTE_TO_SOURCE[route_part]
        run_parts = (
            "c1_sensitivity_2026-12-09",
            "fits",
            src_pool,
            f"{src_route}_seed{seed_part}",
        )
    elif section == "sa_schedules" and len(parts) == 4:
        sched_part, seed_part = parts[2].rsplit("_seed", 1)
        if sched_part not in SCHEDULE_TO_SOURCE:
            raise ValueError(f"Unknown SA schedule '{sched_part}' in {member}")
        src_arm = SCHEDULE_TO_SOURCE[sched_part]
        run_parts = ("adaptation", "runs", f"all_schedules_seed{seed_part}", src_arm)
    elif section == "chembl_bioactivity" and len(parts) == 4:
        prefix, seed_part = parts[2].rsplit("_seed", 1)
        target, arm = prefix.rsplit("_", 1)
        if target in ("ABL1", "BRD4"):
            if arm in ("full", "nolabel"):
                run_parts = ("activity", "runs", f"{target}_{arm}_seed{seed_part}")
            elif arm == "shuffled":
                run_parts = (
                    "activity",
                    "controls_2026-12-09",
                    "runs",
                    f"{target}_shuffled_seed{seed_part}",
                )
            else:
                raise ValueError(f"Unknown ChEMBL arm '{arm}' in {member}")
        elif target in ("GRL", "hiv1protease"):
            src_arm = "true" if arm == "full" else arm
            if src_arm not in ("true", "nolabel", "shuffled"):
                raise ValueError(f"Unknown ChEMBL arm '{arm}' in {member}")
            run_parts = (
                "activity",
                "controls_all4_gpu",
                "runs",
                f"{target}_{src_arm}_seed{seed_part}",
            )
        else:
            raise ValueError(f"Unknown ChEMBL target '{target}' in {member}")
    else:
        raise ValueError(f"Unsupported controlled_studies layout for {member}")

    meta_path = _check_regular_within(
        studies_root, (*run_parts, f"{kind}_checkpoint.json"), f"{member} metadata"
    )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    ckpt_name = Path(meta["path"]).name
    return _check_regular_within(studies_root, (*run_parts, "checkpoints", ckpt_name), member)


def resolve_sources(
    source: Path,
    members: list[str],
    *,
    studies_source: Path | None = None,
) -> dict[str, Path]:
    source_root = source.resolve(strict=True)
    if not source_root.is_dir():
        raise NotADirectoryError(f"Source root is not a directory: {source}")
    studies_root = None
    if studies_source is not None:
        studies_root = studies_source.resolve(strict=True)
        if not studies_root.is_dir():
            raise NotADirectoryError(f"Controlled-studies source root is not a directory: {studies_source}")

    resolved: dict[str, Path] = {}
    for member in members:
        parts = PurePosixPath(member).parts
        direct_candidate = source_root.joinpath(*parts)
        if direct_candidate.exists() or direct_candidate.is_symlink() or studies_root is None:
            resolved[member] = _check_regular_within(source_root, parts, member)
        elif parts[0] == "controlled_studies":
            resolved[member] = _resolve_study_member(studies_root, member)
        else:
            resolved[member] = _check_regular_within(source_root, parts, member)
    return resolved


def temporary_sibling(path: Path) -> Path:
    handle = tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
    )
    handle.close()
    return Path(handle.name)


def _serialize_torch(obj: dict) -> bytes:
    import torch

    buffer = io.BytesIO()
    torch.save(obj, buffer)
    return buffer.getvalue()


def sanitized_checkpoint_dict(
    checkpoint: dict,
    source_label: str,
    entry: dict,
    vocabulary_sha256: str,
    sanitization_defaults: dict,
    release_version: str,
) -> dict:
    """Return an inference-focused checkpoint dict without local training metadata."""
    import torch

    raw_state = checkpoint.get("state_dict", checkpoint)
    state_dict = OrderedDict(
        (key, value.detach().cpu())
        for key, value in raw_state.items()
        if torch.is_tensor(value)
    )
    if not state_dict:
        raise ValueError(f"Checkpoint has no tensor state_dict: {source_label}")

    original = checkpoint.get("hyper_parameters") or {}
    model_params = dict(original.get("model_params") or {})
    embedding = state_dict["model.encoder.embedding.weight"]
    position = state_dict["model.encoder.pos_encoder.pe"]
    d_model = int(embedding.shape[1])
    encoder_layers = {
        int(key.split(".layers.", 1)[1].split(".", 1)[0])
        for key in state_dict
        if key.startswith("model.encoder.transformer_encoder.layers.")
    }
    decoder_layers = {
        int(key.split(".layers.", 1)[1].split(".", 1)[0])
        for key in state_dict
        if key.startswith("model.decoder.transformer_decoder.layers.")
    }
    heads_by_width = sanitization_defaults["attention_heads_by_d_model"]
    nhead = model_params.get("nhead") or heads_by_width.get(str(d_model))
    if nhead is None:
        raise ValueError(
            f"No attention-head count recorded for d_model={d_model}: {source_label}"
        )

    module_type = entry.get("module_type")
    is_masked_vae = module_type == "masked_vae" or (
        "active_mask" in state_dict and "model.label_to_dmodel.weight" not in state_dict
    )
    is_cvae = "model.label_to_dmodel.weight" in state_dict

    if is_masked_vae:
        clean_model_params = {
            "vocab_size": int(embedding.shape[0]),
            "d_model": d_model,
            "nhead": int(nhead),
            "num_encoder_layers": max(encoder_layers) + 1,
            "num_decoder_layers": max(decoder_layers) + 1,
            "dim_feedforward": int(
                state_dict["model.encoder.transformer_encoder.layers.0.linear1.weight"].shape[0]
            ),
            "latent_dim": int(state_dict["model.encoder_fc_mu.weight"].shape[0]),
            "dropout": float(model_params.get("dropout", 0.1)),
            "max_len": int(position.shape[1]),
        }
        active_token_ids = [
            int(idx)
            for idx in (
                original.get("active_token_ids")
                or torch.nonzero(state_dict["active_mask"], as_tuple=False).flatten().tolist()
            )
        ]
        hyper_parameters = {
            "model_params": clean_model_params,
            "active_token_ids": active_token_ids,
            "pad_id": int(original.get("pad_id", 0)),
            "learning_rate": float(original.get("learning_rate", 2e-4)),
            "kl_warmup_steps": int(original.get("kl_warmup_steps", 10000)),
            "validation_noise_seed": int(original.get("validation_noise_seed", 2026)),
        }
    else:
        model_params.update(
            {
                "d_model": d_model,
                "nhead": int(nhead),
                "num_encoder_layers": max(encoder_layers) + 1,
                "num_decoder_layers": max(decoder_layers) + 1,
                "dim_feedforward": int(
                    state_dict[
                        "model.encoder.transformer_encoder.layers.0.linear1.weight"
                    ].shape[0]
                ),
                "latent_dim": int(state_dict["model.encoder_fc_mu.weight"].shape[0]),
                "dropout": float(model_params.get("dropout", 0.1)),
                "max_len": int(position.shape[1] - 1),
            }
        )
        if is_cvae:
            model_params.update(
                {
                    "num_tasks": int(state_dict["model.label_to_dmodel.weight"].shape[1]),
                    "use_vae": bool(model_params.get("use_vae", True)),
                    "use_conditional_prior": any(
                        "conditional_prior_mu" in key for key in state_dict
                    ),
                    "modulation_scheme": (
                        "film"
                        if any("model.modulation." in key for key in state_dict)
                        else "none"
                    ),
                    "lora": original.get("lora", model_params.get("lora")),
                    "use_property_prediction": any(
                        "model.property_predictor." in key for key in state_dict
                    ),
                }
            )
            for cond_flag in ("posterior_conditioning", "decoder_conditioning"):
                if cond_flag in original:
                    model_params[cond_flag] = bool(original[cond_flag])
                elif cond_flag in model_params:
                    model_params[cond_flag] = bool(model_params[cond_flag])
        else:
            model_params["use_vae"] = bool(model_params.get("use_vae", True))

        lora_a = next(
            (value for key, value in state_dict.items() if key.endswith("lora_A")), None
        )
        hyper_parameters = {
            "model_class": (
                "bmfm_sm_gen.models.cvae.ConditionalTransformerVAE"
                if is_cvae
                else "bmfm_sm_gen.models.vae.TransformerVAE"
            ),
            "model_params": model_params,
            "tokenizer": f"bmfm_sm_gen.data.base_tokenizer.{entry['tokenizer']}",
            "vocab_file": None,
        }
        if is_cvae:
            hyper_parameters.update(
                {
                    "lora": model_params.get("lora"),
                    "lora_r": int(lora_a.shape[0]) if lora_a is not None else 8,
                    "lora_alpha": original.get(
                        "lora_alpha", sanitization_defaults["lora_alpha"]
                    ),
                    "lora_dropout": original.get(
                        "lora_dropout", sanitization_defaults["lora_dropout"]
                    ),
                    "use_conditional_prior": model_params["use_conditional_prior"],
                    "modulation_scheme": model_params["modulation_scheme"],
                    "use_property_prediction": model_params["use_property_prediction"],
                    "pretrained_path": None,
                    "val_csv": None,
                }
            )
            for cond_flag in ("posterior_conditioning", "decoder_conditioning"):
                if cond_flag in model_params:
                    hyper_parameters[cond_flag] = bool(model_params[cond_flag])
            if "label_norm" in original:
                hyper_parameters["label_norm"] = original["label_norm"]
            if "active_token_ids" in original:
                hyper_parameters["active_token_ids"] = [
                    int(idx) for idx in original["active_token_ids"]
                ]

    release_meta = {
        "version": release_version,
        "model_id": entry.get("model_id"),
        "vocabulary": entry["vocabulary"],
        "vocabulary_sha256": vocabulary_sha256,
    }
    if module_type:
        release_meta["module_type"] = module_type
    if entry.get("tokenizer"):
        release_meta["tokenizer"] = entry["tokenizer"]

    return {
        "state_dict": state_dict,
        "hyper_parameters": hyper_parameters,
        "pytorch-lightning_version": checkpoint.get("pytorch-lightning_version"),
        "epoch": checkpoint.get("epoch"),
        "global_step": checkpoint.get("global_step"),
        "star_vae_release": release_meta,
    }


def _load_or_sanitize_full(
    source: Path,
    entry: dict,
    vocabulary_sha256: str,
    sanitization_defaults: dict,
    release_version: str,
    base_cache: dict[str, tuple[dict, str, str]],
) -> tuple[dict | None, bytes | None]:
    """Return (sanitized_full_dict, raw_fixture_bytes)."""
    if entry.get("fixture"):
        return None, source.read_bytes()

    try:
        import torch
    except ImportError:
        return None, source.read_bytes()

    from bmfm_sm_gen.utils.delta_checkpoint import (
        is_delta_checkpoint,
        reconstruct_full_checkpoint,
    )

    try:
        loaded = torch.load(source, map_location="cpu", weights_only=False)
    except Exception as error:
        raise ValueError(f"Unable to load checkpoint: {source}") from error

    if is_delta_checkpoint(loaded):
        base_model_id = entry.get("base_model") or loaded["star_vae_delta"]["base_model"]
        if base_model_id not in base_cache:
            raise ValueError(
                f"Base model '{base_model_id}' must be built before delta '{entry['checkpoint']}'"
            )
        base_full_dict, _, _ = base_cache[base_model_id]
        loaded = reconstruct_full_checkpoint(
            loaded,
            base_checkpoint_obj=base_full_dict,
            verify_sha256=True,
        )

    sanitized = sanitized_checkpoint_dict(
        loaded,
        str(source),
        entry,
        vocabulary_sha256,
        sanitization_defaults,
        release_version,
    )
    return sanitized, None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a deterministic ZIP with supported STAR-VAE checkpoints."
    )
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Extracted checkpoints directory.",
    )
    parser.add_argument(
        "--studies-source",
        type=Path,
        default=None,
        help="Optional controlled-studies results root for sourcing study checkpoints/vocabs directly.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("checkpoint_bundle.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("star_vae_checkpoints_v1.1.0.zip"),
    )
    parser.add_argument(
        "--checksums",
        type=Path,
        default=Path("checkpoints.sha256"),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace existing output and checksum files.",
    )
    args = parser.parse_args()

    output = Path(os.path.abspath(args.output))
    checksums = Path(os.path.abspath(args.checksums))
    if output == checksums:
        raise ValueError("Archive and checksum outputs must be different files")
    existing = [
        path for path in (output, checksums) if path.exists() or path.is_symlink()
    ]
    if existing and not args.force:
        raise FileExistsError(f"Refusing to overwrite existing outputs: {existing}")

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    release_version = str(manifest.get("version", "1.1.0"))
    root, members = manifest_members(manifest)
    sources = resolve_sources(args.source, members, studies_source=args.studies_source)
    checkpoint_entries = {
        entry["checkpoint"]: {**entry, "model_id": model_id}
        for model_id, entry in manifest["models"].items()
    }

    # Pre-hash non-model files (vocabularies / active-token lists) so sanitized
    # checkpoints can embed exact vocabulary_sha256 metadata.
    additional_hashes: dict[str, str] = {}
    for member in members:
        if member not in checkpoint_entries:
            additional_hashes[member] = sha256(sources[member])

    # Pre-sanitize any base model(s) referenced by delta checkpoints.
    referenced_bases = sorted(
        {
            entry["base_model"]
            for entry in checkpoint_entries.values()
            if entry.get("format") == "delta" and entry.get("base_model")
        }
    )
    base_cache: dict[str, tuple[dict, bytes, str]] = {}
    for base_model_id in referenced_bases:
        if base_model_id not in manifest["models"]:
            raise ValueError(f"Unknown base_model referenced in manifest: {base_model_id}")
        base_entry = {**manifest["models"][base_model_id], "model_id": base_model_id}
        base_member = base_entry["checkpoint"]
        base_full, base_fixture = _load_or_sanitize_full(
            sources[base_member],
            base_entry,
            additional_hashes.get(base_entry.get("vocabulary", ""), ""),
            manifest.get("sanitization_defaults", {}),
            release_version,
            base_cache,
        )
        if base_fixture is not None or base_full is None:
            raise ValueError(f"Base model '{base_model_id}' cannot be a raw fixture for delta export")
        base_bytes = _serialize_torch(base_full)
        base_sha = hashlib.sha256(base_bytes).hexdigest()
        base_cache[base_model_id] = (base_full, base_bytes, base_sha)

    output.parent.mkdir(parents=True, exist_ok=True)
    checksums.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = temporary_sibling(output)
    temporary_checksums = temporary_sibling(checksums)

    payload_hashes: dict[str, str] = {}
    try:
        with ZipFile(
            temporary_output, "w", compression=ZIP_DEFLATED, compresslevel=6
        ) as archive:
            for index, member in enumerate(members, 1):
                entry = checkpoint_entries.get(member)
                if entry is None:
                    payload = sources[member].read_bytes()
                elif entry.get("fixture"):
                    payload = sources[member].read_bytes()
                elif entry["model_id"] in base_cache:
                    _, payload, _ = base_cache[entry["model_id"]]
                else:
                    vocab_hash = additional_hashes.get(entry.get("vocabulary", ""), "")
                    full_dict, raw_fixture = _load_or_sanitize_full(
                        sources[member],
                        entry,
                        vocab_hash,
                        manifest.get("sanitization_defaults", {}),
                        release_version,
                        base_cache,
                    )
                    if raw_fixture is not None or full_dict is None:
                        payload = raw_fixture if raw_fixture is not None else sources[member].read_bytes()
                    elif entry.get("format") == "delta" or member.endswith(".delta.pt"):
                        from bmfm_sm_gen.utils.delta_checkpoint import (
                            create_delta_checkpoint,
                            reconstruct_full_checkpoint,
                        )

                        base_model_id = entry["base_model"]
                        base_full_dict, _, base_file_sha = base_cache[base_model_id]
                        base_rel = manifest["models"][base_model_id]["checkpoint"]
                        delta_dict = create_delta_checkpoint(
                            full_dict,
                            base_full_dict["state_dict"],
                            base_model=base_model_id,
                            base_checkpoint=base_rel,
                            base_file_sha256=base_file_sha,
                        )
                        # Verify bit-exact round-trip reconstruction before archiving.
                        reconstruct_full_checkpoint(
                            delta_dict,
                            base_checkpoint_obj=base_full_dict,
                            verify_sha256=True,
                        )
                        payload = _serialize_torch(delta_dict)
                    else:
                        payload = _serialize_torch(full_dict)

                payload_hashes[member] = hashlib.sha256(payload).hexdigest()
                archive_name = str(PurePosixPath(root) / member)
                info = ZipInfo(archive_name, date_time=(2026, 1, 1, 0, 0, 0))
                info.compress_type = ZIP_DEFLATED
                info.external_attr = 0o100644 << 16
                archive.writestr(info, payload)
                if len(members) >= 25 and (index % 25 == 0 or index == len(members)):
                    print(f"Packed [{index}/{len(members)}] {member}", flush=True)

        archive_hash = sha256(temporary_output)
        lines = [f"{archive_hash}  {output.name}"]
        lines.extend(
            f"{payload_hashes[member]}  {root}/{member}" for member in members
        )
        temporary_checksums.write_text("\n".join(lines) + "\n", encoding="utf-8")

        with ZipFile(temporary_output) as archive:
            if archive.testzip() is not None:
                raise ValueError("Built archive failed CRC validation")
            if [info.filename for info in archive.infolist()] != [
                f"{root}/{member}" for member in members
            ]:
                raise ValueError("Built archive membership validation failed")
        if sha256(temporary_output) != archive_hash:
            raise ValueError("Built archive changed during validation")

        os.replace(temporary_output, output)
        os.replace(temporary_checksums, checksums)
    finally:
        temporary_output.unlink(missing_ok=True)
        temporary_checksums.unlink(missing_ok=True)

    print(f"Built {output} with {len(members)} files")
    print(f"SHA-256: {archive_hash}")


if __name__ == "__main__":
    main()
