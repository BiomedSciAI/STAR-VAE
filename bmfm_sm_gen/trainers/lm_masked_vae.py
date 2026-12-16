import pytorch_lightning as pl
import torch
import torch.nn as nn

from bmfm_sm_gen.models.vae import TransformerVAE


class MaskedVAELightningModule(pl.LightningModule):
    """Small VAE trained from scratch with unused output IDs removed from the softmax.

    The active-token mask is a buffer, so it is saved in the checkpoint and cannot be
    re-enabled by loading.
    """

    def __init__(self, model_params: dict, active_token_ids: list, pad_id: int, learning_rate: float = 2e-4,
                 kl_warmup_steps: int = 10000, validation_noise_seed: int = 2026):
        super().__init__()
        self.save_hyperparameters()
        params = dict(model_params, padding_idx=pad_id)
        self.model = TransformerVAE(**params)
        mask = torch.zeros(params["vocab_size"], dtype=torch.bool)
        mask[list(active_token_ids)] = True
        self.register_buffer("active_mask", mask)
        self.pad_id = pad_id
        self.learning_rate = learning_rate
        self.kl_warmup_steps = kl_warmup_steps
        self.validation_noise_seed = validation_noise_seed

    def masked(self, logits):
        return logits.masked_fill(~self.active_mask, float("-inf"))

    def kl_weight(self):
        return min(1.0, self.global_step / self.kl_warmup_steps) if self.kl_warmup_steps > 0 else 1.0

    def losses(self, seq, eps=None):
        src, tgt = seq[:, :-1], seq[:, 1:]
        if not self.active_mask[tgt].all():
            raise RuntimeError("A target token is outside the active vocabulary")
        mu, logvar = self.model.encode(src)
        z = self.model.reparameterize(mu, logvar) if eps is None else mu + eps * torch.exp(0.5 * logvar)
        logits = self.masked(self.model.decode(z, src))
        token_loss = nn.functional.cross_entropy(logits.transpose(1, 2), tgt, ignore_index=self.pad_id,
                                                 reduction="none")
        count = tgt.ne(self.pad_id).sum(dim=1).clamp_min(1)
        kl_per_dim = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
        return token_loss, count, kl_per_dim

    def training_step(self, batch, batch_idx):
        token_loss, count, kl_per_dim = self.losses(batch["input_ids"])
        recon = token_loss.sum() / count.sum()
        kl = kl_per_dim.mean()
        weight = self.kl_weight()
        loss = recon + weight * kl
        batch_size = len(count)
        self.log_dict({"train_loss": loss, "train_recon": recon, "train_kl": kl, "kl_weight": weight},
                      on_step=False, on_epoch=True, batch_size=batch_size)
        return loss

    def validation_step(self, batch, batch_idx):
        seq = batch["input_ids"]
        generator = torch.Generator().manual_seed((self.validation_noise_seed + batch_idx) % (2 ** 63))
        eps = torch.randn(len(seq), self.model.latent_dim, generator=generator).to(self.device)
        token_loss, count, kl_per_dim = self.losses(seq, eps)
        recon = (token_loss.sum(dim=1) / count).mean()
        kl = kl_per_dim.mean(dim=1).mean()
        self.log_dict({"val_selection_recon": recon, "val_selection_kl": kl, "val_selection_loss": recon + kl,
                       "val_token_recon": token_loss.sum() / count.sum()},
                      on_step=False, on_epoch=True, batch_size=len(seq))
        return recon + kl

    def configure_optimizers(self):
        return torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)

    @torch.no_grad()
    def greedy_from_latent(self, z, max_len):
        """Decode one token at a time from latent vectors; return all generated IDs after <sos>."""
        sos, eos = 1, 2
        tokens = torch.full((len(z), 1), sos, dtype=torch.long, device=z.device)
        memory = self.model.latent_to_hidden(z).unsqueeze(1).repeat(1, self.model.max_len, 1).transpose(0, 1)
        finished = torch.zeros(len(z), dtype=torch.bool, device=z.device)
        for _ in range(max_len - 1):
            logits = self.masked(self.model.decoder(tokens, memory)[:, -1, :])
            step = logits.argmax(dim=-1)
            step = torch.where(finished, torch.full_like(step, self.pad_id), step)
            tokens = torch.cat([tokens, step.unsqueeze(1)], dim=1)
            finished |= step.eq(eos)
            if finished.all():
                break
        return tokens[:, 1:]
