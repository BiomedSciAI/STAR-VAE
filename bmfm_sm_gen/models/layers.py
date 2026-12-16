import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import TransformerEncoderLayer, TransformerDecoderLayer


class LoRALinear(nn.Module):
    """
    Wraps a frozen nn.Linear and adds a (B @ A) ΔW term with rank=r.
    scaling = alpha / r reproduces the original LoRA paper.
    """

    def __init__(
        self, linear: nn.Linear, r: int = 8, alpha: int = 32, dropout: float = 0.0
    ):
        super().__init__()
        if r <= 0:
            raise ValueError("Rank r must be positive")

        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r

        # Freeze the base weight and (optionally) bias
        self.weight = linear.weight
        self.weight.requires_grad_(False)
        self.bias = linear.bias  # may be None
        if self.bias is not None:
            self.bias.requires_grad_(False)

        # LoRA parameters (A: r×in, B: out×r)
        self.lora_A = nn.Parameter(torch.zeros(r, linear.in_features))
        self.lora_B = nn.Parameter(torch.zeros(linear.out_features, r))

        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x):
        result = F.linear(x, self.weight, self.bias)  # frozen path
        lora_update = (self.lora_B @ self.lora_A) * self.scaling
        result += F.linear(self.dropout(x), lora_update)  # ΔW x
        return result


def _patch_module(module: nn.Module, r: int, alpha: int, dropout: float):
    for name, child in module.named_children():
        if isinstance(child, nn.Linear):
            setattr(module, name, LoRALinear(child, r, alpha, dropout))
        else:
            _patch_module(child, r, alpha, dropout)


def add_lora_adapters(
    root: nn.Module, r: int = 8, alpha: int = 32, dropout: float = 0.0
):
    for mod in root.modules():  # depth-first walk
        if isinstance(mod, (TransformerEncoderLayer, TransformerDecoderLayer)):
            _patch_module(mod, r, alpha, dropout)
    return root


def freeze_backbone_except_lora(model: nn.Module):
    for n, p in model.named_parameters():
        if "lora_" not in n and 'modulation' not in n and 'latent_to_hidden' not in n:
            p.requires_grad_(False)


CVAE_TRAINABLE_GROUPS = (
    "encoder_lora", "decoder_lora", "posterior_heads", "latent_to_hidden",
    "posterior_label", "decoder_conditioning", "conditional_prior",
    "encoder_backbone", "decoder_backbone",
)


def set_cvae_trainable_modules(model: nn.Module, groups: list[str]) -> dict:
    """Set an explicit policy without removing adapters or changing routing.

    Only linear1/linear2 adapters are effective in the historical Transformer
    blocks. MultiheadAttention reads out_proj.weight directly and bypasses its
    LoRALinear.forward, so out_proj adapters remain frozen in every policy.
    """
    if not isinstance(groups, list) or any(not isinstance(g, str) for g in groups):
        raise TypeError("trainable_modules must be a list of group names")
    unknown = set(groups) - set(CVAE_TRAINABLE_GROUPS)
    if unknown or len(groups) != len(set(groups)):
        raise ValueError(f"Unknown or duplicate trainable groups: {groups}")
    if model.posterior_conditioning is None or model.decoder_conditioning is None:
        raise ValueError("Explicit trainability requires explicit posterior/decoder flags")
    enabled_routes = {
        "posterior_label": model.posterior_conditioning,
        "decoder_conditioning": model.decoder_conditioning,
        "conditional_prior": model.use_conditional_prior,
    }
    for group, enabled in enabled_routes.items():
        if group in groups and not enabled:
            raise ValueError(f"Cannot train disabled label route: {group}")
    prefixes = {
        "posterior_heads": ("encoder_fc_mu.", "encoder_fc_logvar."),
        "latent_to_hidden": ("latent_to_hidden.",),
        "posterior_label": ("label_to_dmodel.",),
        "decoder_conditioning": ("modulation.",),
        "conditional_prior": ("conditional_prior_mu.", "conditional_prior_logvar."),
    }
    members = {group: [] for group in CVAE_TRAINABLE_GROUPS}
    assignments = {}
    for name, param in model.named_parameters():
        group = None
        if "lora_" in name:
            if ".linear1.lora_" in name or ".linear2.lora_" in name:
                group = "encoder_lora" if name.startswith("encoder.") else "decoder_lora"
        elif name.startswith("encoder."):
            group = "encoder_backbone"
        elif name.startswith("decoder."):
            group = "decoder_backbone"
        else:
            group = next((g for g, starts in prefixes.items() if name.startswith(starts)), None)
        assignments[name] = group
        if group is not None:
            members[group].append(name)
    for group in groups:
        if not members[group]:
            raise ValueError(f"Trainable group has no parameters: {group}")
    # Validate everything before modifying requires_grad, including on transition.
    for name, param in model.named_parameters():
        param.requires_grad_(assignments[name] in groups)
        param.grad = None
    parameters = dict(model.named_parameters())
    return {
        "groups": {g: {"names": members[g], "numel": sum(parameters[n].numel() for n in members[g])}
                   for g in groups},
        "trainable_numel": sum(p.numel() for p in parameters.values() if p.requires_grad),
        "total_numel": sum(p.numel() for p in parameters.values()),
        "frozen_attention_adapter_numel": sum(p.numel() for n, p in parameters.items()
                                              if "out_proj.lora_" in n),
    }
