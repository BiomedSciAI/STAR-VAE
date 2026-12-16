"""Tests for STAR-VAE delta checkpoint export, transparent loading, and materialization."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from bmfm_sm_gen.trainers.lm_cvae import CVAELightningModule
from bmfm_sm_gen.trainers.lm_vae import VAELightningModule
from bmfm_sm_gen.utils.delta_checkpoint import (
    create_delta_checkpoint,
    file_sha256,
    is_delta_checkpoint,
    materialize_delta_file,
    reconstruct_full_checkpoint,
    state_dict_sha256,
)

ROOT = Path(__file__).resolve().parents[1]
BUILDER = ROOT / "scripts/build_checkpoint_archive.py"
INSTALLER = ROOT / "scripts/install_checkpoints.sh"
MATERIALIZER = ROOT / "scripts/materialize_delta_checkpoint.py"


def _write_tiny_vocab(path: Path) -> Path:
    vocab = {
        "<pad>": 0,
        "<sos>": 1,
        "<eos>": 2,
        "<unk>": 3,
        "[C]": 4,
        "[N]": 5,
        "[O]": 6,
        "[=C]": 7,
        "[Ring1]": 8,
        "[Branch1]": 9,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(vocab), encoding="utf-8")
    return path


def _build_tiny_base_and_adapted(tmp_path: Path):
    torch.manual_seed(123)
    vocab_path = _write_tiny_vocab(tmp_path / "source/vae_base/vocab.json")
    model_params = {
        "max_len": 12,
        "d_model": 16,
        "nhead": 2,
        "num_encoder_layers": 1,
        "num_decoder_layers": 1,
        "dim_feedforward": 32,
        "latent_dim": 8,
        "dropout": 0.1,
    }
    base_module = VAELightningModule(
        model_class="bmfm_sm_gen.models.vae.TransformerVAE",
        model_params=dict(model_params),
        tokenizer="bmfm_sm_gen.data.base_tokenizer.SELFIESTokenizer",
        vocab_file=str(vocab_path),
    )
    base_ckpt_path = tmp_path / "source/vae_base/last.ckpt"
    base_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": base_module.state_dict(),
            "hyper_parameters": {
                "model_class": "bmfm_sm_gen.models.vae.TransformerVAE",
                "model_params": dict(model_params),
                "tokenizer": "bmfm_sm_gen.data.base_tokenizer.SELFIESTokenizer",
                "vocab_file": str(vocab_path),
            },
            "epoch": 5,
            "global_step": 100,
            "pytorch-lightning_version": "2.0.0",
        },
        base_ckpt_path,
    )

    adapted_module = CVAELightningModule(
        model_class="bmfm_sm_gen.models.cvae.ConditionalTransformerVAE",
        model_params=dict(model_params, num_tasks=1),
        tokenizer="bmfm_sm_gen.data.base_tokenizer.SELFIESTokenizer",
        vocab_file=str(vocab_path),
        pretrained_path=str(base_ckpt_path),
        lora="both",
        lora_r=2,
        lora_alpha=8,
        lora_dropout=0.05,
        use_conditional_prior=True,
        modulation_scheme="film",
        posterior_conditioning=False,
        decoder_conditioning=True,
    )
    # Perturb only adapter weights to simulate LoRA fine-tuning.
    with torch.no_grad():
        for name, param in adapted_module.named_parameters():
            if "lora_" in name or "modulation" in name or "conditional_prior" in name:
                param.add_(0.25)

    adapted_ckpt_path = tmp_path / "source/controlled_studies/conditioning/arm1/selected.delta.pt"
    adapted_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": adapted_module.state_dict(),
            "hyper_parameters": {
                "model_class": "bmfm_sm_gen.models.cvae.ConditionalTransformerVAE",
                "model_params": dict(
                    model_params,
                    num_tasks=1,
                    posterior_conditioning=False,
                    decoder_conditioning=True,
                ),
                "tokenizer": "bmfm_sm_gen.data.base_tokenizer.SELFIESTokenizer",
                "vocab_file": str(vocab_path),
                "lora": "both",
                "lora_r": 2,
                "lora_alpha": 8,
                "lora_dropout": 0.05,
                "use_conditional_prior": True,
                "modulation_scheme": "film",
                "posterior_conditioning": False,
                "decoder_conditioning": True,
            },
            "epoch": 2,
            "global_step": 40,
            "pytorch-lightning_version": "2.0.0",
        },
        adapted_ckpt_path,
    )

    manifest = {
        "archive": "tiny_checkpoints_v1.1.0.zip",
        "version": "1.1.0",
        "root": "checkpoints",
        "default_vocabulary": "vae_base/vocab.json",
        "sanitization_defaults": {
            "attention_heads_by_d_model": {"16": 2, "256": 4, "512": 8},
            "lora_alpha": 32,
            "lora_dropout": 0.05,
        },
        "models": {
            "vae_base": {
                "checkpoint": "vae_base/last.ckpt",
                "vocabulary": "vae_base/vocab.json",
                "tokenizer": "SELFIESTokenizer",
                "format": "full",
            },
            "c1_arm1_selected": {
                "checkpoint": "controlled_studies/conditioning/arm1/selected.delta.pt",
                "vocabulary": "vae_base/vocab.json",
                "tokenizer": "SELFIESTokenizer",
                "format": "delta",
                "base_model": "vae_base",
                "study": "c1",
            },
        },
        "additional_files": ["vae_base/vocab.json"],
    }
    return base_module, adapted_module, manifest


def test_delta_roundtrip_and_tamper_detection(tmp_path):
    base_module, adapted_module, _ = _build_tiny_base_and_adapted(tmp_path)
    base_file = tmp_path / "base.ckpt"
    torch.save({"state_dict": base_module.state_dict()}, base_file)
    base_sha = file_sha256(base_file)

    full_ckpt = {
        "state_dict": adapted_module.state_dict(),
        "hyper_parameters": {"posterior_conditioning": False},
        "epoch": 1,
        "global_step": 10,
        "pytorch-lightning_version": "2.0.0",
    }
    delta = create_delta_checkpoint(
        full_ckpt,
        base_module.state_dict(),
        base_model="vae_base",
        base_checkpoint="base.ckpt",
        base_file_sha256=base_sha,
    )
    assert is_delta_checkpoint(delta)
    assert delta["star_vae_delta"]["num_shared_tensors"] > 0
    assert delta["star_vae_delta"]["num_delta_tensors"] < len(full_ckpt["state_dict"])

    reconstructed = reconstruct_full_checkpoint(
        delta, base_checkpoint_path=base_file, verify_sha256=True
    )
    assert state_dict_sha256(reconstructed["state_dict"]) == state_dict_sha256(
        adapted_module.state_dict()
    )

    # Tampering a delta tensor must fail SHA-256 verification.
    tampered_delta = dict(delta)
    tampered_state = dict(delta["delta_state_dict"])
    first_key = next(iter(tampered_state))
    tampered_state[first_key] = tampered_state[first_key] + 1.0
    tampered_delta["delta_state_dict"] = tampered_state
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        reconstruct_full_checkpoint(
            tampered_delta, base_checkpoint_path=base_file, verify_sha256=True
        )

    # Tampering the base file must fail SHA-256 verification.
    bad_base = tmp_path / "bad_base.ckpt"
    bad_base.write_bytes(base_file.read_bytes() + b"corrupt")
    with pytest.raises(ValueError, match="Base checkpoint SHA-256 mismatch"):
        reconstruct_full_checkpoint(
            delta, base_checkpoint_path=bad_base, verify_sha256=True
        )


def test_delta_archive_build_transparent_load_and_standalone_materialize(tmp_path):
    _, adapted_module, manifest = _build_tiny_base_and_adapted(tmp_path)

    project = tmp_path / "project"
    (project / "scripts").mkdir(parents=True)
    shutil.copy2(INSTALLER, project / "scripts/install_checkpoints.sh")
    shutil.copy2(MATERIALIZER, project / "scripts/materialize_delta_checkpoint.py")
    manifest_path = project / "checkpoint_bundle.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    archive_path = project / manifest["archive"]
    checksums_path = project / "checkpoints.sha256"

    subprocess.run(
        [
            sys.executable,
            str(BUILDER),
            "--source",
            str(tmp_path / "source"),
            "--manifest",
            str(manifest_path),
            "--output",
            str(archive_path),
            "--checksums",
            str(checksums_path),
        ],
        check=True,
    )

    # Install without materialization and load .delta.pt transparently.
    installed = tmp_path / "installed_direct"
    subprocess.run(
        [
            "bash",
            str(project / "scripts/install_checkpoints.sh"),
            "--zip",
            str(archive_path),
            "--dir",
            str(installed),
        ],
        check=True,
    )
    delta_file = installed / "controlled_studies/conditioning/arm1/selected.delta.pt"
    vocab_file = installed / "vae_base/vocab.json"
    assert delta_file.is_file()

    loaded_direct = CVAELightningModule.load_from_checkpoint(
        delta_file, vocab_file=str(vocab_file), map_location="cpu"
    )
    assert loaded_direct.model.posterior_conditioning is False
    assert loaded_direct.model.decoder_conditioning is True
    assert state_dict_sha256(loaded_direct.state_dict()) == state_dict_sha256(
        adapted_module.state_dict()
    )

    # Standalone export via CLI (--delta -> --output) and verify loaded weights.
    standalone_ckpt = tmp_path / "exported_standalone.ckpt"
    subprocess.run(
        [
            sys.executable,
            str(MATERIALIZER),
            "--delta",
            str(delta_file),
            "--output",
            str(standalone_ckpt),
        ],
        check=True,
    )
    loaded_standalone = CVAELightningModule.load_from_checkpoint(
        standalone_ckpt, vocab_file=str(vocab_file), map_location="cpu"
    )
    assert state_dict_sha256(loaded_standalone.state_dict()) == state_dict_sha256(
        adapted_module.state_dict()
    )

    # Install with --materialize-deltas c1 flag directly from install_checkpoints.sh.
    installed_mat = tmp_path / "installed_materialized"
    subprocess.run(
        [
            "bash",
            str(project / "scripts/install_checkpoints.sh"),
            "--zip",
            str(archive_path),
            "--dir",
            str(installed_mat),
            "--materialize-deltas",
            "c1",
        ],
        check=True,
    )
    materialized_sibling = (
        installed_mat / "controlled_studies/conditioning/arm1/selected.ckpt"
    )
    assert materialized_sibling.is_file()
    loaded_sibling = CVAELightningModule.load_from_checkpoint(
        materialized_sibling,
        vocab_file=str(installed_mat / "vae_base/vocab.json"),
        map_location="cpu",
    )
    assert state_dict_sha256(loaded_sibling.state_dict()) == state_dict_sha256(
        adapted_module.state_dict()
    )

    # Verify materialize_delta_file refuses overwrite without force.
    with pytest.raises(FileExistsError):
        materialize_delta_file(delta_file, standalone_ckpt, force=False)
