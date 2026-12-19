# Adapted for FRUDet training. See NOTICE.md.
"""Feature uncertainty encoding for the input pyramid of the RPN."""

import torch
from torch import nn


def UncertaintyConfig(cfg):
    return cfg.MODEL.PROPOSAL_GENERATOR.UNCERTAINTY


def _branch(channels):
    return nn.Sequential(
        nn.Conv2d(channels, channels, 1),
        nn.ReLU(inplace=True),
        nn.Conv2d(channels, channels, 1),
    )


class UncertaintyFeatureEncoder(nn.Module):
    """Share the two prediction branches across FPN levels."""

    def __init__(self, feat_channels, config):
        super().__init__()
        self.config = config
        self.mean_encoder = _branch(feat_channels)
        self.logvar_encoder = _branch(feat_channels)

    def forward(self, x, training):
        c = self.config
        mu = self.mean_encoder(x)
        s = self.logvar_encoder(x).clamp(c.LOGVAR_CLAMP_MIN, c.LOGVAR_CLAMP_MAX)
        z, kl = mu, None
        if training:
            z = mu + (0.5 * s).exp() * torch.randn_like(mu)
            kl = 0.5 * (mu.square() + s.exp() - s - 1).mean()
        return c.RESIDUAL_RATIO * x + (1 - c.RESIDUAL_RATIO) * z, kl

    def apply_to_features(self, features, training):
        levels = [self(x, training) for x in features]
        encoded = [x for x, _ in levels]
        kl = torch.stack([loss for _, loss in levels]).mean() if training else None
        return encoded, kl


def compute_kl_loss_weight(iter_num, config):
    progress = (iter_num - config.WARMUP_ITERS) / max(1, config.RAMP_ITERS)
    return config.KL_WEIGHT * min(1.0, max(0.0, progress))
