import inspect

import torch
import torch.nn as nn

from bmfm_sm_gen.trainers.lm_cvae import CVAELightningModule

MASKED_LOGIT = -1e9


class MaskedLinear(nn.Linear):
    """Output layer that gives reserved vocabulary IDs no probability; the mask is part of the state dict."""

    def forward(self, x):
        return super().forward(x).masked_fill(~self.active_mask, MASKED_LOGIT)


def install_mask(module: nn.Module, active_token_ids: list):
    """Convert the decoder output layer in place, so no random numbers are drawn."""
    layer = module.model.decoder.output_layer
    mask = torch.zeros(layer.out_features, dtype=torch.bool)
    mask[list(active_token_ids)] = True
    layer.__class__ = MaskedLinear
    layer.register_buffer("active_mask", mask)


class MaskedCVAELightningModule(CVAELightningModule):
    """Conditional VAE whose unused vocabulary IDs are masked in the loss and in generation."""

    def __init__(self, active_token_ids: list, **kwargs):
        super().__init__(**kwargs)
        install_mask(self, active_token_ids)

    @classmethod
    def load_from_checkpoint(cls, checkpoint_path, map_location=None, **kwargs):
        checkpoint = torch.load(checkpoint_path, map_location=map_location or "cpu", weights_only=False)
        accepted = set(inspect.signature(CVAELightningModule.__init__).parameters) | {"active_token_ids"}
        hparams = {k: v for k, v in checkpoint["hyper_parameters"].items() if k in accepted}
        hparams.update(pretrained_path=None, **kwargs)
        module = cls(**hparams)
        module.load_state_dict(checkpoint["state_dict"], strict=True)
        return module
