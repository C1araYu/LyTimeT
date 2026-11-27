"""Clip-consistent nuisance augmentation with explicit foreground masks."""

from __future__ import annotations

import torch
from torch import nn


class ClipAugmentations(nn.Module):
    """Apply a single nuisance realization to every frame in each clip.

    Parameters are engineering defaults, not values reported by the paper.
    Background replacement requires an externally supplied foreground mask;
    this module does not infer which pixels contain the physical system.
    ``foreground_mask`` is [B,T or 1,1,H,W], where 1 preserves foreground.
    """

    def __init__(self, brightness=0.2, texture=0.05, occlusion_probability=0.25,
                 occlusion_fraction=0.15, background_probability=0.0):
        super().__init__()
        if not 0 <= brightness <= 1 or texture < 0:
            raise ValueError("brightness must be in [0,1] and texture nonnegative")
        if any(not 0 <= v <= 1 for v in (occlusion_probability, occlusion_fraction,
                                        background_probability)):
            raise ValueError("Probabilities and occlusion_fraction must be in [0,1]")
        self.config = dict(brightness=float(brightness), texture=float(texture),
                           occlusion_probability=float(occlusion_probability),
                           occlusion_fraction=float(occlusion_fraction),
                           background_probability=float(background_probability))

    def forward(self, frames, foreground_mask=None, background=None, generator=None):
        if frames.ndim != 5 or not frames.is_floating_point():
            raise ValueError("Expected floating-point [B,T,C,H,W] clips")
        if not self.training:
            return frames
        batch, time, channels, height, width = frames.shape
        cfg, device = self.config, frames.device

        def rand(shape):
            return torch.rand(shape, device=device, dtype=frames.dtype, generator=generator)

        result = frames.clone()
        if cfg["background_probability"] > 0:
            if foreground_mask is None:
                raise ValueError("Background replacement requires an explicit foreground_mask")
            mask = torch.as_tensor(foreground_mask, device=device, dtype=frames.dtype)
            if (mask.ndim != 5 or mask.shape[0] != batch or mask.shape[1] not in (1, time)
                    or tuple(mask.shape[-3:]) != (1, height, width)):
                raise ValueError("foreground_mask must be [B,T or 1,1,H,W]")
            if not bool(torch.isfinite(mask).all() and (mask >= 0).all() and (mask <= 1).all()):
                raise ValueError("foreground_mask must be finite and in [0,1]")
            if background is None:
                replacement = rand((batch, 1, channels, height, width))
            else:
                replacement = torch.as_tensor(background, device=device, dtype=frames.dtype)
                if replacement.ndim == 4:
                    replacement = replacement.unsqueeze(1)
                if tuple(replacement.shape) != (batch, 1, channels, height, width):
                    raise ValueError("background must be [B,C,H,W] or [B,1,C,H,W]")
            replace = (rand((batch, 1, 1, 1, 1)) < cfg["background_probability"])
            result = torch.where(replace, mask * result + (1 - mask) * replacement, result)
        if cfg["brightness"]:
            factor = 1 + (2 * rand((batch, 1, 1, 1, 1)) - 1) * cfg["brightness"]
            result = result * factor
        if cfg["texture"]:
            texture = (2 * rand((batch, 1, channels, height, width)) - 1) * cfg["texture"]
            result = result + texture
        if cfg["occlusion_probability"] and cfg["occlusion_fraction"]:
            side = cfg["occlusion_fraction"] ** 0.5
            box_h, box_w = max(1, round(height * side)), max(1, round(width * side))
            chosen = rand((batch,)) < cfg["occlusion_probability"]
            for index in chosen.nonzero(as_tuple=False).flatten().tolist():
                top = int(torch.randint(height - box_h + 1, (), device=device, generator=generator))
                left = int(torch.randint(width - box_w + 1, (), device=device, generator=generator))
                result[index, :, :, top:top + box_h, left:left + box_w] = 0
        return result.clamp(0, 1)
