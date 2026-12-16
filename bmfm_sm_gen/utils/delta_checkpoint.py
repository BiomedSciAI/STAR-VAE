"""Utilities for creating, loading, and materializing STAR-VAE delta checkpoints.

Adapted STAR-VAE checkpoints (such as LoRA + conditioning fine-tunes on top of
the frozen PubChem-80M VAE backbone) share ~97.5% of their weights bit-for-bit
with ``vae_pubchem80m/last.ckpt``. A ``.delta.pt`` file stores only the
modified and newly added tensors plus cryptographic SHA-256 digests of both the
base checkpoint file and the reconstructed full ``state_dict``.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import tempfile
from collections import OrderedDict
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Any

import torch

DELTA_FORMAT = "star_vae_delta_v1"


def file_sha256(path: Path) -> str:
    """Compute the SHA-256 hex digest of a file on disk."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _update_digest_with_tensor(digest: "hashlib._Hash", tensor: torch.Tensor) -> None:
    cpu = tensor.detach().cpu().contiguous()
    nbytes = cpu.numel() * cpu.element_size()
    if nbytes == 0:
        return
    # Keep `cpu` alive in this scope while hashing its contiguous raw buffer via ctypes.
    buf = (ctypes.c_ubyte * nbytes).from_address(cpu.data_ptr())
    digest.update(memoryview(buf))


def state_dict_sha256(state_dict: Mapping[str, torch.Tensor]) -> str:
    """Return a deterministic SHA-256 digest over all tensors in a state_dict."""
    digest = hashlib.sha256()
    for key in sorted(state_dict):
        value = state_dict[key]
        if not torch.is_tensor(value):
            continue
        header = f"{key}|{value.dtype}|{tuple(value.shape)}\n".encode("utf-8")
        digest.update(header)
        _update_digest_with_tensor(digest, value)
    return digest.hexdigest()


def is_delta_checkpoint(payload: Any) -> bool:
    """Return True if a loaded torch object is a STAR-VAE delta checkpoint."""
    if not isinstance(payload, Mapping):
        return False
    meta = payload.get("star_vae_delta")
    return isinstance(meta, Mapping) and meta.get("format") == DELTA_FORMAT


def create_delta_checkpoint(
    full_checkpoint: Mapping[str, Any],
    base_state_dict: Mapping[str, torch.Tensor],
    *,
    base_model: str,
    base_checkpoint: str,
    base_file_sha256: str,
) -> dict[str, Any]:
    """Create a delta checkpoint relative to ``base_state_dict``."""
    full_state = full_checkpoint.get("state_dict")
    if not isinstance(full_state, Mapping) or not full_state:
        raise ValueError("full_checkpoint must contain a non-empty tensor state_dict")

    delta_state: OrderedDict[str, torch.Tensor] = OrderedDict()
    shared_count = 0
    for key, value in full_state.items():
        if not torch.is_tensor(value):
            continue
        cpu_value = value.detach().cpu()
        base_value = base_state_dict.get(key)
        if (
            base_value is not None
            and torch.is_tensor(base_value)
            and base_value.dtype == cpu_value.dtype
            and base_value.shape == cpu_value.shape
            and torch.equal(base_value.detach().cpu(), cpu_value)
        ):
            shared_count += 1
        else:
            delta_state[key] = cpu_value

    key_order = [k for k, v in full_state.items() if torch.is_tensor(v)]
    full_keys = set(key_order)
    removed_base_keys = sorted(
        k for k, v in base_state_dict.items() if torch.is_tensor(v) and k not in full_keys
    )

    delta_payload: dict[str, Any] = {
        "delta_state_dict": delta_state,
        "key_order": key_order,
        "removed_base_keys": removed_base_keys,
        "hyper_parameters": full_checkpoint.get("hyper_parameters"),
        "pytorch-lightning_version": full_checkpoint.get("pytorch-lightning_version"),
        "epoch": full_checkpoint.get("epoch"),
        "global_step": full_checkpoint.get("global_step"),
        "star_vae_release": full_checkpoint.get("star_vae_release"),
        "star_vae_delta": {
            "format": DELTA_FORMAT,
            "base_model": base_model,
            "base_checkpoint": base_checkpoint,
            "base_sha256": base_file_sha256,
            "full_state_sha256": state_dict_sha256(full_state),
            "num_shared_tensors": shared_count,
            "num_delta_tensors": len(delta_state),
        },
    }
    return delta_payload


def resolve_base_checkpoint_path(
    base_checkpoint_rel: str,
    *,
    delta_path: str | Path | None = None,
    explicit_base: str | Path | None = None,
) -> Path:
    """Locate the base checkpoint required to reconstruct a delta checkpoint."""
    candidates: list[Path] = []
    if explicit_base is not None:
        candidates.append(Path(explicit_base).expanduser())

    rel_parts = PurePosixPath(base_checkpoint_rel).parts
    if delta_path is not None:
        resolved_delta = Path(delta_path).expanduser().resolve()
        for parent in resolved_delta.parents:
            candidates.append(parent.joinpath(*rel_parts))

    checkpoint_dir = os.environ.get("CHECKPOINT_DIR")
    if checkpoint_dir:
        candidates.append(Path(checkpoint_dir).expanduser().joinpath(*rel_parts))

    pretrained_env = os.environ.get("PRETRAINED_VAE_CKPT")
    if pretrained_env and base_checkpoint_rel == "vae_pubchem80m/last.ckpt":
        candidates.append(Path(pretrained_env).expanduser())

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    searched = ", ".join(str(c) for c in candidates[:6]) or "(no search paths)"
    raise FileNotFoundError(
        f"Could not locate base checkpoint '{base_checkpoint_rel}' required to load "
        f"delta checkpoint {delta_path or ''}. Set CHECKPOINT_DIR / PRETRAINED_VAE_CKPT "
        f"or pass base_checkpoint_path explicitly. Searched: {searched}"
    )


def reconstruct_full_checkpoint(
    delta_checkpoint: Mapping[str, Any],
    *,
    delta_path: str | Path | None = None,
    base_checkpoint_path: str | Path | None = None,
    base_checkpoint_obj: Mapping[str, Any] | None = None,
    verify_sha256: bool = True,
) -> dict[str, Any]:
    """Reconstruct a full sanitized STAR-VAE checkpoint dict from a delta checkpoint."""
    if not is_delta_checkpoint(delta_checkpoint):
        raise ValueError("Input object is not a STAR-VAE delta checkpoint")

    meta = delta_checkpoint["star_vae_delta"]
    base_rel = meta["base_checkpoint"]
    expected_base_sha256 = meta.get("base_sha256")
    expected_full_sha256 = meta.get("full_state_sha256")

    if base_checkpoint_obj is None:
        resolved_base = resolve_base_checkpoint_path(
            base_rel,
            delta_path=delta_path,
            explicit_base=base_checkpoint_path,
        )
        if verify_sha256 and expected_base_sha256:
            actual_base_sha256 = file_sha256(resolved_base)
            if actual_base_sha256 != expected_base_sha256:
                raise ValueError(
                    f"Base checkpoint SHA-256 mismatch for {resolved_base}.\n"
                    f"Expected: {expected_base_sha256}\n"
                    f"Actual:   {actual_base_sha256}\n"
                    "Ensure you are using the sanitized release base checkpoint "
                    "(not an unsanitized local training checkpoint)."
                )
        base_checkpoint_obj = torch.load(
            resolved_base, map_location="cpu", weights_only=False
        )

    base_state = base_checkpoint_obj.get("state_dict", base_checkpoint_obj)
    removed = set(delta_checkpoint.get("removed_base_keys") or ())
    delta_state = delta_checkpoint["delta_state_dict"]

    merged: dict[str, torch.Tensor] = {}
    for key, value in base_state.items():
        if key not in removed and torch.is_tensor(value):
            merged[key] = value.detach().cpu()
    for key, value in delta_state.items():
        if torch.is_tensor(value):
            merged[key] = value.detach().cpu()

    key_order = delta_checkpoint.get("key_order")
    if key_order:
        if set(key_order) != set(merged):
            missing = sorted(set(key_order) - set(merged))
            extra = sorted(set(merged) - set(key_order))
            raise ValueError(
                f"Reconstructed state_dict keys mismatch: missing={missing}, extra={extra}"
            )
        ordered_state = OrderedDict((k, merged[k]) for k in key_order)
    else:
        ordered_state = OrderedDict(sorted(merged.items()))

    if verify_sha256 and expected_full_sha256:
        actual_full_sha256 = state_dict_sha256(ordered_state)
        if actual_full_sha256 != expected_full_sha256:
            raise ValueError(
                "Reconstructed state_dict SHA-256 mismatch.\n"
                f"Expected: {expected_full_sha256}\n"
                f"Actual:   {actual_full_sha256}"
            )

    return {
        "state_dict": ordered_state,
        "hyper_parameters": delta_checkpoint.get("hyper_parameters"),
        "pytorch-lightning_version": delta_checkpoint.get("pytorch-lightning_version"),
        "epoch": delta_checkpoint.get("epoch"),
        "global_step": delta_checkpoint.get("global_step"),
        "star_vae_release": delta_checkpoint.get("star_vae_release"),
    }


def materialize_delta_file(
    delta_path: str | Path,
    output_path: str | Path,
    *,
    base_checkpoint_path: str | Path | None = None,
    force: bool = False,
    verify_sha256: bool = True,
) -> dict[str, Any]:
    """Export a ``.delta.pt`` checkpoint to a standalone ``.ckpt`` file atomically."""
    src = Path(delta_path).expanduser().resolve(strict=True)
    dst = Path(output_path).expanduser().resolve(strict=False)
    if dst.exists() and not force:
        raise FileExistsError(
            f"Refusing to overwrite existing checkpoint (pass --force to replace): {dst}"
        )

    delta_obj = torch.load(src, map_location="cpu", weights_only=False)
    full_obj = reconstruct_full_checkpoint(
        delta_obj,
        delta_path=src,
        base_checkpoint_path=base_checkpoint_path,
        verify_sha256=verify_sha256,
    )
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_handle = tempfile.NamedTemporaryFile(
        dir=dst.parent, prefix=f".{dst.name}.", suffix=".tmp", delete=False
    )
    tmp_path = Path(tmp_handle.name)
    tmp_handle.close()
    try:
        torch.save(full_obj, tmp_path)
        os.replace(tmp_path, dst)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    return {
        "delta": str(src),
        "output": str(dst),
        "output_sha256": file_sha256(dst),
        "full_state_sha256": delta_obj["star_vae_delta"]["full_state_sha256"],
    }
