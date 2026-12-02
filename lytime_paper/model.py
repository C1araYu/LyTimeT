"""Spatiotemporal state learning with an explicit discrete latent transition.

The article does not specify numerical architecture settings or forecast skips.
Defaults here are implementation choices. Forecasts keep the last observed
patch features fixed by default; the optional "none" policy omits forecast skips.
Neither policy uses future target features. One transition
advances one raw video frame, with no paired-image or fractional-time offsets.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class FactorizedAttentionBlock(nn.Module):
    """Temporal attention at each patch, then spatial attention at each time."""

    def __init__(self, dim, heads, dropout=0.0, mlp_ratio=4):
        super().__init__()
        self.temporal_norm = nn.LayerNorm(dim)
        self.temporal_attention = nn.MultiheadAttention(
            dim, heads, dropout=dropout, batch_first=True)
        self.spatial_norm = nn.LayerNorm(dim)
        self.spatial_attention = nn.MultiheadAttention(
            dim, heads, dropout=dropout, batch_first=True)
        self.feedforward_norm = nn.LayerNorm(dim)
        self.feedforward = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(int(dim * mlp_ratio), dim),
            nn.Dropout(dropout))

    def forward(self, tokens):
        batch, time, patches, dim = tokens.shape
        temporal = self.temporal_norm(tokens).permute(0, 2, 1, 3)
        temporal = temporal.reshape(batch * patches, time, dim)
        mask = torch.ones(time, time, dtype=torch.bool, device=tokens.device).triu(1)
        temporal, _ = self.temporal_attention(
            temporal, temporal, temporal, attn_mask=mask, need_weights=False)
        tokens = tokens + temporal.reshape(batch, patches, time, dim).permute(0, 2, 1, 3)
        spatial = self.spatial_norm(tokens).reshape(batch * time, patches, dim)
        spatial, _ = self.spatial_attention(spatial, spatial, spatial, need_weights=False)
        tokens = tokens + spatial.reshape(batch, time, patches, dim)
        return tokens + self.feedforward(self.feedforward_norm(tokens))


class ResidualTransition(nn.Module):
    def __init__(self, dim, hidden_dim, depth=2):
        super().__init__()
        layers = [nn.LayerNorm(dim), nn.Linear(dim, hidden_dim), nn.GELU()]
        for _ in range(depth - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.GELU()])
        layers.append(nn.Linear(hidden_dim, dim))
        self.net = nn.Sequential(*layers)

    def forward(self, state):
        return state + self.net(state)


class PatchSkipDecoder(nn.Module):
    """Progressive deconvolution conditioned on early observed patch features."""

    def __init__(self, latent_dim, token_dim, channels, grid_size, patch_size,
                 out_channels):
        super().__init__()
        self.grid_size = tuple(grid_size)
        self.channels = channels
        self.seed = nn.Linear(latent_dim, channels * math.prod(self.grid_size))
        self.skip_projection = nn.Conv2d(token_dim, channels, kernel_size=1)
        self.fuse = nn.Sequential(nn.Conv2d(2 * channels, channels, 3, padding=1), nn.GELU())
        layers = []
        width = channels
        for _ in range(int(math.log2(patch_size))):
            next_width = max(16, width // 2)
            layers.extend([nn.ConvTranspose2d(width, next_width, 4, stride=2, padding=1),
                           nn.GELU()])
            width = next_width
        layers.extend([nn.Conv2d(width, out_channels, 3, padding=1), nn.Sigmoid()])
        self.upsample = nn.Sequential(*layers)

    def forward(self, states, skips=None):
        leading = states.shape[:-1]
        flat = states.reshape(-1, states.shape[-1])
        seed = self.seed(flat).reshape(-1, self.channels, *self.grid_size)
        if skips is None:
            skip = torch.zeros_like(seed)
        else:
            if tuple(skips.shape[:-3]) != tuple(leading):
                raise ValueError("Skip feature batch/time dimensions must match states")
            skip = self.skip_projection(skips.reshape(-1, *skips.shape[-3:]))
        result = self.upsample(self.fuse(torch.cat([seed, skip], dim=1)))
        return result.reshape(*leading, *result.shape[-3:])


class LyTimeT(nn.Module):
    """Deterministic frame states, recurrent forecasting, and fixed selection.

    ``encode_clip`` returns raw full encoder states and early patch features.
    ``forward``/``compute_losses``/``forecast`` apply the configured selection.
    Selection statistics always have the original full latent dimensionality.
    In phase two, inactive dimensions are lifted to training means, and the
    transition is projected back into this same subspace after every step.
    """

    def __init__(self, image_size=(128, 128), patch_size=16, latent_dim=64,
                 depth=6, heads=8, max_frames=None, dropout=0.0,
                 in_channels=3, embed_dim=None, mlp_ratio=4,
                 transition_hidden_dim=None, transition_depth=2,
                 decoder_channels=None, forecast_skip_policy="fixed_last_observed",
                 lyapunov_matrix="fixed_identity", activation_checkpointing=False):
        super().__init__()
        image_size = tuple(int(v) for v in image_size)
        token_dim = latent_dim if embed_dim is None else int(embed_dim)
        capacity = 256 if max_frames is None else int(max_frames)
        hidden = 2 * latent_dim if transition_hidden_dim is None else int(transition_hidden_dim)
        channels = max(32, token_dim) if decoder_channels is None else int(decoder_channels)
        if patch_size < 1 or patch_size & (patch_size - 1):
            raise ValueError("patch_size must be a positive power of two")
        if len(image_size) != 2 or any(v < 1 or v % patch_size for v in image_size):
            raise ValueError("image_size must contain two positive multiples of patch_size")
        if min(latent_dim, token_dim, depth, heads, capacity, in_channels,
               hidden, transition_depth, channels) < 1 or token_dim % heads:
            raise ValueError("Dimensions/depths must be positive and embed_dim divisible by heads")
        if not 0 <= dropout < 1 or mlp_ratio <= 0:
            raise ValueError("dropout must be in [0,1) and mlp_ratio positive")
        if forecast_skip_policy not in ("fixed_last_observed", "none"):
            raise ValueError("forecast_skip_policy must be fixed_last_observed or none")
        self.forecast_skip_policy = forecast_skip_policy
        self.activation_checkpointing = bool(activation_checkpointing)
        if lyapunov_matrix not in ("fixed_identity", "learned"):
            raise ValueError("lyapunov_matrix must be fixed_identity or learned")
        self.lyapunov_matrix = lyapunov_matrix
        if lyapunov_matrix == "learned":
            self.lyapunov_weight = nn.Parameter(torch.eye(latent_dim))
        self.config = dict(image_size=list(image_size), patch_size=int(patch_size),
                           latent_dim=int(latent_dim), depth=int(depth), heads=int(heads),
                           max_frames=capacity, dropout=float(dropout), in_channels=int(in_channels),
                           embed_dim=token_dim, mlp_ratio=float(mlp_ratio),
                           transition_hidden_dim=hidden, transition_depth=int(transition_depth),
                           decoder_channels=channels)
        # Preserve the existing checkpoint configuration exactly for the default.
        if forecast_skip_policy != "fixed_last_observed":
            self.config["forecast_skip_policy"] = forecast_skip_policy
        if lyapunov_matrix != "fixed_identity":
            self.config["lyapunov_matrix"] = lyapunov_matrix
        if self.activation_checkpointing:
            self.config["activation_checkpointing"] = True
        self.image_size, self.latent_dim = image_size, int(latent_dim)
        self.max_frames, self.in_channels = capacity, int(in_channels)
        self.grid_size = tuple(v // patch_size for v in image_size)
        self.patch_embedding = nn.Conv2d(in_channels, token_dim, patch_size, stride=patch_size)
        self.spatial_position = nn.Parameter(torch.zeros(1, 1, math.prod(self.grid_size), token_dim))
        self.temporal_position = nn.Parameter(torch.zeros(1, capacity, 1, token_dim))
        nn.init.trunc_normal_(self.spatial_position, std=0.02)
        nn.init.trunc_normal_(self.temporal_position, std=0.02)
        self.blocks = nn.ModuleList([
            FactorizedAttentionBlock(token_dim, heads, dropout, mlp_ratio) for _ in range(depth)])
        self.encoder_norm = nn.LayerNorm(token_dim)
        self.state_projection = (nn.Identity() if token_dim == latent_dim
                                 else nn.Linear(token_dim, latent_dim))
        self.decoder = PatchSkipDecoder(latent_dim, token_dim, channels, self.grid_size,
                                        patch_size, in_channels)
        self.transition = ResidualTransition(latent_dim, hidden, transition_depth)
        self.register_buffer("selected_mask", torch.ones(latent_dim, dtype=torch.bool))
        self.register_buffer("center", torch.zeros(latent_dim))
        self.register_buffer("scale", torch.ones(latent_dim))
        self.register_buffer("selection_enabled", torch.tensor(False))
        self.register_buffer("encoder_frozen", torch.tensor(False))

    @property
    def phase(self):
        return 2 if bool(self.selection_enabled) else 1

    @property
    def selected_indices(self):
        return self.selected_mask.nonzero(as_tuple=False).flatten()

    def get_method(self):
        return {"phase": self.phase,
                "time_unit": "one raw frame", "forecast_skip_policy": self.forecast_skip_policy,
                "selection_lift": "inactive training means", "lyapunov_W": self.lyapunov_matrix,
                "encoder_frozen": bool(self.encoder_frozen)}

    def _encoder_modules(self):
        return (self.patch_embedding, self.blocks, self.encoder_norm, self.state_projection)

    def _set_encoder_frozen(self, frozen):
        for module in self._encoder_modules():
            module.requires_grad_(not frozen)
            if frozen:
                module.eval()
            else:
                module.train(self.training)
        self.spatial_position.requires_grad_(not frozen)
        self.temporal_position.requires_grad_(not frozen)
        self.encoder_frozen.fill_(bool(frozen))

    def train(self, mode=True):
        super().train(mode)
        if bool(self.encoder_frozen):
            for module in self._encoder_modules():
                module.eval()
        return self

    def load_state_dict(self, state_dict, strict=True, assign=False):
        # PyTorch 2.0 (the original environment) has no assign keyword.
        options = {"assign": True} if assign else {}
        result = super().load_state_dict(state_dict, strict=strict, **options)
        self._set_encoder_frozen(bool(self.encoder_frozen))
        return result

    def configure_selection(self, indices, center, scale, freeze_encoder=True):
        indices = torch.as_tensor(indices, dtype=torch.long, device=self.center.device)
        mean = torch.as_tensor(center, dtype=self.center.dtype, device=self.center.device)
        std = torch.as_tensor(scale, dtype=self.scale.dtype, device=self.scale.device)
        if indices.ndim != 1 or indices.numel() < 1 or indices.unique().numel() != indices.numel():
            raise ValueError("Selection requires nonempty, unique dimension indices")
        if bool(((indices < 0) | (indices >= self.latent_dim)).any()):
            raise ValueError("Selected index is outside the full latent dimension")
        if mean.shape != self.center.shape or std.shape != self.scale.shape:
            raise ValueError("center and scale must have the full latent dimensionality")
        if not bool(torch.isfinite(mean).all() and torch.isfinite(std).all() and (std > 0).all()):
            raise ValueError("Selection statistics must be finite, with strictly positive scales")
        with torch.no_grad():
            self.selected_mask.zero_()
            self.selected_mask[indices] = True
            self.center.copy_(mean)
            self.scale.copy_(std)
            self.selection_enabled.fill_(True)
        self._set_encoder_frozen(bool(freeze_encoder))
        return self

    def active_state(self, full_states):
        if full_states.shape[-1] != self.latent_dim:
            raise ValueError("Expected full latent states")
        return ((full_states - self.center) / self.scale)[..., self.selected_mask]

    def lift_state(self, active_states):
        if active_states.shape[-1] != int(self.selected_mask.sum()):
            raise ValueError("Active state width does not match selected dimensions")
        full = self.center.expand(*active_states.shape[:-1], self.latent_dim).clone()
        full[..., self.selected_mask] = (active_states * self.scale[self.selected_mask]
                                         + self.center[self.selected_mask])
        return full

    def _restrict_state(self, states):
        return self.lift_state(self.active_state(states)) if bool(self.selection_enabled) else states

    def encode_clip(self, frames):
        if frames.ndim != 5 or tuple(frames.shape[-3:]) != (self.in_channels, *self.image_size):
            raise ValueError("Expected frames shaped [B,T,C,H,W] with configured image size")
        batch, time = frames.shape[:2]
        if batch < 1 or not 1 <= time <= self.max_frames:
            raise ValueError("Clip length must be positive and no greater than max_frames")
        skip = self.patch_embedding(frames.reshape(-1, *frames.shape[-3:]))
        skip = skip.reshape(batch, time, *skip.shape[-3:])
        tokens = skip.flatten(-2).transpose(-1, -2)
        tokens = tokens + self.spatial_position + self.temporal_position[:, :time]
        for block in self.blocks:
            if self.activation_checkpointing and self.training and torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint
                tokens = checkpoint(block, tokens, use_reentrant=False)
            else:
                tokens = block(tokens)
        states = self.state_projection(self.encoder_norm(tokens).mean(dim=2))
        return states, skip

    def encode_windows(self, frames, context_frames, window_batch_size=32):
        """Encode a fixed observed context ending at each exported frame.

        Output time index j corresponds to original frame j+context_frames-1.
        Windows are independent batch items and use the same temporal positions
        as ``forecast``. Chunking bounds temporary image/attention allocations.
        """
        context = int(context_frames)
        if (frames.ndim != 5 or context != context_frames or context < 1
                or context > frames.shape[1] or context > self.max_frames):
            raise ValueError("context_frames must be an integer in [1,min(T,max_frames)]")
        if int(window_batch_size) != window_batch_size or window_batch_size < 1:
            raise ValueError("window_batch_size must be a positive integer")
        batch, time = frames.shape[:2]
        windows = time - context + 1
        states, skips = [], []
        for first in range(0, batch * windows, int(window_batch_size)):
            indices = range(first, min(first + int(window_batch_size), batch * windows))
            clips = torch.stack([frames[i // windows, i % windows:i % windows + context]
                                 for i in indices])
            encoded, features = self.encode_clip(clips)
            states.append(encoded[:, -1])
            skips.append(features[:, -1])
        full = torch.cat(states).reshape(batch, windows, self.latent_dim)
        patch = torch.cat(skips)
        return full, patch.reshape(batch, windows, *patch.shape[-3:])

    def decode_state(self, full_states, skip_features=None):
        if full_states.shape[-1] != self.latent_dim:
            raise ValueError("decode_state expects full-dimensional states")
        return self.decoder(self._restrict_state(full_states), skip_features)

    def step_state(self, full_states):
        return self._restrict_state(self.transition(self._restrict_state(full_states)))

    def forward(self, frames):
        latent, skip = self.encode_clip(frames)
        latent = self._restrict_state(latent)
        return {"reconstruction": self.decode_state(latent, skip),
                "state": self.active_state(latent), "latent": latent}

    def forecast(self, observed_frames, horizon):
        if int(horizon) != horizon or horizon < 0:
            raise ValueError("horizon must be a nonnegative integer")
        states, skip = self.encode_clip(observed_frames)
        state = self._restrict_state(states[:, -1])
        context = skip[:, -1] if self.forecast_skip_policy == "fixed_last_observed" else None
        images, active = [], []
        for _ in range(int(horizon)):
            state = self.step_state(state)
            images.append(self.decode_state(state, context))
            active.append(self.active_state(state))
        if not images:
            return (observed_frames.new_empty(observed_frames.shape[0], 0, *observed_frames.shape[-3:]),
                    state.new_empty(state.shape[0], 0, int(self.selected_mask.sum())))
        return torch.stack(images, dim=1), torch.stack(active, dim=1)

    def lyapunov_energy(self, active):
        """Quadratic energy on selected coordinates, with identity initialization.

        Learned W is unconstrained as in the supplementary thesis. Its scale
        must be reported alongside the penalty: W=0 is a degenerate optimum.
        Selecting a principal submatrix preserves checkpoint shapes across phases.
        """
        if self.lyapunov_matrix == "learned":
            indices = self.selected_indices
            weight = self.lyapunov_weight[indices][:, indices]
            active = F.linear(active, weight)
        return active.square().sum(-1)

    def compute_losses(self, frames, prediction_horizon, lambda_pred=1.0, lambda_lyap=0.0,
                       context_frames=None, window_batch_size=32):
        """Recursively forecast K frames from every anchor with K valid targets.

        Pixel squared errors are summed over C,H,W and averaged uniformly over
        batch/time (and prediction anchors/horizon). The Lyapunov penalty uses
        standardized selected coordinates and the configured quadratic matrix.
        """
        horizon = int(prediction_horizon)
        if horizon != prediction_horizon or horizon < 1 or frames.shape[1] <= horizon:
            raise ValueError("prediction_horizon must be an integer in [1, T-1]")
        if lambda_pred < 0 or lambda_lyap < 0:
            raise ValueError("Loss weights must be nonnegative")
        if context_frames is None:
            latent, skip = self.encode_clip(frames)
            target_frames = frames
        else:
            latent, skip = self.encode_windows(frames, context_frames, window_batch_size=window_batch_size)
            target_frames = frames[:, int(context_frames) - 1:]
        if target_frames.shape[1] <= horizon:
            raise ValueError("Clip must contain context_frames + prediction_horizon frames")
        full_latent = latent
        latent = self._restrict_state(latent)
        reconstruction = self.decode_state(latent, skip)
        rec_loss = (reconstruction - target_frames).square().sum(dim=(-3, -2, -1)).mean()
        anchors = target_frames.shape[1] - horizon
        state = latent[:, :anchors]
        context = skip[:, :anchors] if self.forecast_skip_policy == "fixed_last_observed" else None
        pred_terms, lyap_terms, predictions, prediction_states = [], [], [], []
        for step in range(1, horizon + 1):
            previous = self.active_state(state)
            state = self.step_state(state)
            active = self.active_state(state)
            predicted = self.decode_state(state, context)
            target = target_frames[:, step:step + anchors]
            pred_terms.append((predicted - target).square().sum(dim=(-3, -2, -1)).mean())
            lyap_terms.append(F.relu(self.lyapunov_energy(active) - self.lyapunov_energy(previous)).mean())
            predictions.append(predicted)
            prediction_states.append(active)
        pred_loss, lyap_loss = torch.stack(pred_terms).mean(), torch.stack(lyap_terms).mean()
        return {"loss": rec_loss + lambda_pred * pred_loss + lambda_lyap * lyap_loss,
                "rec_loss": rec_loss, "pred_loss": pred_loss, "lyap_loss": lyap_loss,
                "output": reconstruction, "target": target_frames,
                "state": self.active_state(latent), "latent": latent,
                "full_latent": full_latent,
                "predictions": torch.stack(predictions, dim=2),
                "prediction_states": torch.stack(prediction_states, dim=2)}
