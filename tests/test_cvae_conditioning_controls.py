"""CPU-only checks for opt-in CVAE conditioning and validation controls."""

import itertools

import pytest
import torch

from bmfm_sm_gen.trainers.lm_cvae import CVAELightningModule
from bmfm_sm_gen.trainers import lm_cvae


def make_module(vocab_file, p=True, q=True, d=True, **kwargs):
    options = dict(
        model_class="bmfm_sm_gen.models.cvae.ConditionalTransformerVAE",
        model_params=dict(d_model=16, nhead=2, num_encoder_layers=1,
                          num_decoder_layers=1, dim_feedforward=32, latent_dim=8,
                          dropout=0.0, max_len=8, num_tasks=1),
        tokenizer="bmfm_sm_gen.data.base_tokenizer.SELFIESTokenizer",
        vocab_file=vocab_file, lora="both", lora_r=2, lora_dropout=0.0,
        use_conditional_prior=p, posterior_conditioning=q, decoder_conditioning=d,
        beta_schedule="fixed", fixed_beta=1.0,
    )
    options.update(kwargs)
    return CVAELightningModule(**options)


def groups(p, q, d):
    result = ["encoder_lora", "decoder_lora", "posterior_heads", "latent_to_hidden"]
    if p:
        result.append("conditional_prior")
    if q:
        result.append("posterior_label")
    if d:
        result.append("decoder_conditioning")
    return result


def batch():
    return {"input_ids": torch.tensor([[1, 4, 5, 2, 0], [1, 6, 4, 4, 2]]),
            "labels": torch.tensor([[0.25], [0.75]])}


@pytest.mark.parametrize("p,q,d", itertools.product((False, True), repeat=3))
def test_eight_routes_are_independent(vocab_file, p, q, d):
    module = make_module(vocab_file, p, q, d, lora=None)
    model = module.model.eval()
    src = batch()["input_ids"][:, :-1]
    low, high = torch.zeros(2, 1), torch.ones(2, 1)
    eps = torch.zeros(2, model.latent_dim)
    out_a, mu_a, logvar_a = model(src, src, low, eps=eps)
    out_b, mu_b, logvar_b = model(src, src, high, eps=eps)
    assert torch.allclose(mu_a, mu_b) is (not q)
    assert torch.allclose(logvar_a, logvar_b) is (not q)
    # Fixed z isolates D from Q and P; no decoder adapters are needed.
    z = torch.randn(2, model.latent_dim)
    mem_a = model.build_decoder_memory(z, low)
    mem_b = model.build_decoder_memory(z, high)
    assert torch.allclose(mem_a, mem_b) is (not d)
    assert torch.allclose(out_a, out_b) is (not (q or d))
    if p:
        # A tiny random ReLU prior may have every unit inactive at positive
        # labels. Known-active weights test the route, not random initialization.
        with torch.no_grad():
            for network in (model.conditional_prior_mu, model.conditional_prior_logvar):
                network[0].weight.fill_(0.1)
                network[2].weight.fill_(0.1)
        prior_a = model.get_conditional_prior(low)
        prior_b = model.get_conditional_prior(high)
        assert all(torch.isfinite(value).all() for value in (*prior_a, *prior_b))
        assert not torch.equal(prior_a[0], prior_b[0])
    else:
        with pytest.raises(AssertionError, match="not enabled"):
            model.get_conditional_prior(low)


@pytest.mark.parametrize("p,q,d", itertools.product((False, True), repeat=3))
def test_one_step_updates_only_enabled_modules(vocab_file, p, q, d):
    module = make_module(vocab_file, p, q, d, trainable_modules=groups(p, q, d),
                         use_cyclical_annealing=True, free_bits=0.5)
    module.train()
    logged = {}
    module.log_dict = lambda values, **kwargs: logged.update(values)
    # Ensure a substantial KL gradient; zero adapter A gradients on the first
    # step are expected because B starts at zero. B must update instead.
    with torch.no_grad():
        module.model.encoder_fc_mu.bias.fill_(2.0)
    before = {n: v.detach().clone() for n, v in module.model.named_parameters()}
    optimizer = module.configure_optimizers()
    optimizer_ids = {id(p) for g in optimizer.param_groups for p in g["params"]}
    assert optimizer_ids == {id(p) for p in module.model.parameters() if p.requires_grad}
    loss = module.training_step(batch(), 0)
    loss.backward()
    assert torch.isfinite(loss)
    optimizer.step()
    parameters = dict(module.model.named_parameters())
    for name, value in parameters.items():
        if not value.requires_grad:
            assert value.grad is None, name
            assert torch.equal(value, before[name]), name
    for group in groups(p, q, d):
        names = module.trainability_report["groups"][group]["names"]
        assert any(parameters[n].grad is not None and parameters[n].grad.abs().sum() > 0 for n in names), group
        assert any(not torch.equal(parameters[n], before[n]) for n in names), group
    assert all(not value.requires_grad for name, value in parameters.items() if "out_proj.lora_" in name)
    assert module.trainability_report["frozen_attention_adapter_numel"] > 0
    assert "train_kld_unclipped" in logged


@pytest.mark.parametrize("q,d", itertools.product((False, True), repeat=2))
def test_generation_uses_explicit_memory_even_without_lora(vocab_file, monkeypatch, q, d):
    module = make_module(vocab_file, q=q, d=d, lora=None)
    model = module.model.eval()
    z = torch.zeros(2, model.latent_dim)
    labels = torch.ones(2, 1)
    expected = model.build_decoder_memory(z, labels)
    captured = []
    original = model.decoder.transformer_decoder.forward

    def capture(tgt, memory, **kwargs):
        captured.append(memory.detach().clone())
        return original(tgt, memory, **kwargs)

    monkeypatch.setattr(model.decoder.transformer_decoder, "forward", capture)
    monkeypatch.setattr(lm_cvae, "_sample_from_logits", lambda *args: torch.full((2, 1), module.tokenizer.eos_token_id))
    lm_cvae.generate_molecules_with_labels(model, module.tokenizer, z, labels, lora=None)
    assert len(captured) == 1
    assert torch.equal(captured[0], expected)


@pytest.mark.parametrize("q,d", itertools.product((False, True), repeat=2))
def test_checkpoint_round_trip_restores_routes_and_policy(vocab_file, tmp_path, q, d):
    module = make_module(vocab_file, q=q, d=d, trainable_modules=groups(True, q, d),
                         fixed_validation_noise=True, validation_noise_seed=13)
    path = tmp_path / "tiny.ckpt"
    torch.save({"state_dict": module.state_dict(), "hyper_parameters": dict(module.hparams)}, path)
    restored = CVAELightningModule.load_from_checkpoint(path, vocab_file=vocab_file)
    assert restored.model.posterior_conditioning is q
    assert restored.model.decoder_conditioning is d
    assert restored.trainable_modules == module.trainable_modules
    assert restored.fixed_validation_noise and restored.validation_noise_seed == 13
    assert restored.max_len == module.max_len
    assert restored.trainability_report == module.trainability_report
    assert all(torch.equal(value, restored.state_dict()[name]) for name, value in module.state_dict().items())


def test_legacy_checkpoint_keeps_training_and_inference_routing(vocab_file, tmp_path):
    module = make_module(vocab_file, q=None, d=None)
    hparams = dict(module.hparams)
    for key in ("posterior_conditioning", "decoder_conditioning", "trainable_modules",
                "fixed_validation_noise", "validation_noise_seed"):
        hparams.pop(key, None)
    path = tmp_path / "legacy.ckpt"
    torch.save({"state_dict": module.state_dict(), "hyper_parameters": hparams}, path)
    restored = CVAELightningModule.load_from_checkpoint(path, vocab_file=vocab_file)
    assert restored.model.posterior_conditioning is None
    assert restored.model.decoder_conditioning is None
    assert restored.trainable_modules is None
    assert not restored.fixed_validation_noise
    # Historical LoRA freezing keeps the prior/label projection frozen.
    assert not restored.model.conditional_prior_mu[0].weight.requires_grad
    assert not restored.model.label_to_dmodel.weight.requires_grad
    assert set(restored.state_dict()) == set(module.state_dict())


def test_stage_policy_preserves_tensors_and_clears_stale_gradients(vocab_file):
    module = make_module(vocab_file, trainable_modules=groups(True, True, True))
    before = {name: value.clone() for name, value in module.state_dict().items()}
    for p in module.model.parameters():
        if p.requires_grad:
            p.grad = torch.ones_like(p)
    stage_two = ["decoder_conditioning", "posterior_label", "latent_to_hidden", "conditional_prior"]
    module.set_trainable_modules(stage_two)
    assert module.hparams["trainable_modules"] == stage_two
    assert all(p.grad is None for p in module.model.parameters())
    assert all(torch.equal(value, before[name]) for name, value in module.state_dict().items())
    assert not any(p.requires_grad for n, p in module.model.named_parameters() if "lora_" in n)


@pytest.mark.parametrize("kwargs,match", [
    ({"decoder_conditioning": True, "modulation_scheme": "none"}, "modulation"),
    ({"posterior_conditioning": "true"}, "bool"),
    ({"trainable_modules": ["wrong"]}, "Unknown"),
    ({"q": False, "trainable_modules": ["posterior_label"]}, "disabled"),
    ({"p": False, "trainable_modules": ["conditional_prior"]}, "disabled"),
    ({"lora": None, "trainable_modules": ["decoder_lora"]}, "no parameters"),
    ({"q": None, "trainable_modules": ["latent_to_hidden"]}, "explicit posterior"),
    ({"fixed_validation_noise": True, "run_generation_validation": True}, "hooks"),
    ({"validation_noise_seed": -1}, "63-bit"),
])
def test_inconsistent_controls_fail(vocab_file, kwargs, match):
    with pytest.raises((ValueError, TypeError), match=match):
        make_module(vocab_file, **kwargs)


def test_fixed_validation_does_not_consume_rng_and_ignores_beta_for_selection(vocab_file):
    module = make_module(vocab_file, fixed_validation_noise=True, use_cyclical_annealing=True,
                         free_bits=10.0).eval()
    logged = {}
    module.log_dict = lambda values, **kwargs: logged.update(values)
    rng_before = torch.random.get_rng_state().clone()
    low_loss = module.validation_step(batch(), 0).detach().clone()
    selection = logged["val_selection_loss"].detach().clone()
    assert torch.equal(rng_before, torch.random.get_rng_state())
    assert logged["val_kld_cond"] >= 10
    assert logged["val_kld_unclipped"] < 10
    module.fixed_beta = 0.0
    high_loss = module.validation_step(batch(), 0).detach().clone()
    assert not torch.equal(low_loss, high_loss)
    assert torch.equal(selection, logged["val_selection_loss"])
    assert torch.equal(rng_before, torch.random.get_rng_state())
    assert not torch.equal(module._validation_noise(0, 2), module._validation_noise(1, 2))
    assert torch.equal(module._validation_noise(0, 2), module._validation_noise(0, 2))


def test_selection_is_per_example_not_per_token(vocab_file, monkeypatch):
    module = make_module(vocab_file, p=False, fixed_validation_noise=True).eval()
    data = batch()
    data["input_ids"][0] = torch.tensor([1, 4, 2, 0, 0])
    logits = torch.zeros(2, 4, module.tokenizer.vocab_size)
    logits[0] = 1.0  # uniform, short molecule
    logits[1, :, 4] = 3.0  # peaked, longer molecule
    mu = torch.ones(2, module.model.latent_dim)
    logvar = torch.zeros_like(mu)
    monkeypatch.setattr(module.model, "forward", lambda *args, **kwargs: (logits, mu, logvar))
    logged, log_options = {}, {}
    def capture(values, **kwargs):
        logged.update(values)
        log_options.update(kwargs)
    module.log_dict = capture
    module.validation_step(data, 0)
    target = data["input_ids"][:, 1:]
    losses = torch.nn.functional.cross_entropy(logits.transpose(1, 2), target, ignore_index=0, reduction="none")
    expected = (losses.sum(1) / target.ne(0).sum(1)).mean() + 0.5
    assert torch.allclose(logged["val_selection_loss"], expected)
    assert not torch.allclose(logged["val_selection_recon"], logged["val_recon"])
    assert log_options["batch_size"] == 2


def test_free_bits_below_floor_has_zero_prior_gradient(vocab_file):
    module = make_module(vocab_file, trainable_modules=["conditional_prior"])
    prior_mu, prior_logvar = module.model.get_conditional_prior(torch.ones(2, 1))
    # q equals detached p: all dimensions below the floor.
    mu, logvar = prior_mu.detach(), prior_logvar.detach()
    kl = -0.5 * (1 + logvar - prior_logvar - ((mu - prior_mu).square() + logvar.exp()) / prior_logvar.exp())
    module.apply_free_bits(kl).backward()
    assert all(p.grad is not None and torch.count_nonzero(p.grad) == 0
               for n, p in module.model.named_parameters() if n.startswith("conditional_prior"))


@pytest.mark.parametrize("lora", [None, "both", "encoder_only", "decoder_only"])
def test_legacy_generation_keeps_lora_gated_film(vocab_file, monkeypatch, lora):
    module = make_module(vocab_file, q=None, d=None, lora=lora).eval()
    model = module.model
    z, labels = torch.zeros(2, model.latent_dim), torch.ones(2, 1)
    if lora in {"both", "decoder_only"}:
        expected = model.build_decoder_memory(z, labels)
    else:
        expected = model.latent_to_hidden(z).unsqueeze(0).repeat(model.max_len, 1, 1)
    captured = []
    original = model.decoder.transformer_decoder.forward
    def capture(tgt, memory, **kwargs):
        captured.append(memory.detach().clone())
        return original(tgt, memory, **kwargs)
    monkeypatch.setattr(model.decoder.transformer_decoder, "forward", capture)
    monkeypatch.setattr(lm_cvae, "_sample_from_logits", lambda *args: torch.full((2, 1), module.tokenizer.eos_token_id))
    lm_cvae.generate_molecules_with_labels(model, module.tokenizer, z, labels, lora=lora)
    assert torch.equal(captured[0], expected)


def test_fixed_validation_cannot_run_with_dropout_active(vocab_file):
    module = make_module(vocab_file, fixed_validation_noise=True).train()
    with pytest.raises(RuntimeError, match="eval mode"):
        module.validation_step(batch(), 0)


def test_model_param_flags_round_trip_without_mutating_input(vocab_file, tmp_path):
    params = dict(d_model=16, nhead=2, num_encoder_layers=1, num_decoder_layers=1,
                  dim_feedforward=32, latent_dim=8, dropout=0.0, max_len=8,
                  num_tasks=1, posterior_conditioning=True, decoder_conditioning=False)
    original = dict(params)
    module = make_module(vocab_file, q=None, d=None, model_params=params)
    assert params == original
    assert module.model.posterior_conditioning is True
    assert module.model.decoder_conditioning is False
    path = tmp_path / "params.ckpt"
    torch.save({"state_dict": module.state_dict(), "hyper_parameters": dict(module.hparams)}, path)
    restored = CVAELightningModule.load_from_checkpoint(path, vocab_file=vocab_file)
    assert restored.model.posterior_conditioning is True
    assert restored.model.decoder_conditioning is False


@pytest.mark.slow
def test_lightning_validation_aggregation_and_checkpoint(tmp_path, vocab_file):
    """Bounded synthetic Trainer check, no molecular data or production fit."""
    import pytorch_lightning as pl
    from torch.utils.data import DataLoader

    module = make_module(vocab_file, trainable_modules=groups(True, True, True),
                         fixed_validation_noise=True, beta_schedule="cyclical")
    data = batch()
    samples = [{"input_ids": data["input_ids"][i % 2], "labels": data["labels"][i % 2]}
               for i in range(3)]
    loader = DataLoader(samples, batch_size=2, shuffle=False,
                        generator=torch.Generator().manual_seed(2026))
    trainer = pl.Trainer(accelerator="cpu", devices=1, max_epochs=1, logger=False,
                         default_root_dir=str(tmp_path), enable_checkpointing=False,
                         enable_progress_bar=False, enable_model_summary=False,
                         num_sanity_val_steps=0)
    trainer.fit(module, train_dataloaders=loader, val_dataloaders=loader)
    assert trainer.global_step == 2
    assert torch.isfinite(trainer.callback_metrics["val_selection_loss"])
    measured = trainer.validate(module, dataloaders=loader, verbose=False)[0]["val_selection_loss"]
    saved_log_dict = module.log_dict
    records = []
    def capture(values, **kwargs):
        records.append((float(values["val_selection_loss"]), kwargs["batch_size"]))
    module.log_dict = capture
    module.eval()
    rng_before = torch.random.get_rng_state().clone()
    with torch.no_grad():
        for idx, item in enumerate(loader):
            module.validation_step(item, idx)
    assert torch.equal(rng_before, torch.random.get_rng_state())
    expected = sum(value * size for value, size in records) / 3
    assert measured == pytest.approx(expected, abs=1e-6)
    module.log_dict = saved_log_dict
    path = tmp_path / "lightning.ckpt"
    trainer.save_checkpoint(path)
    restored = CVAELightningModule.load_from_checkpoint(path, vocab_file=vocab_file)
    assert restored.trainability_report == module.trainability_report
    assert restored.fixed_validation_noise
