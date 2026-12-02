"""AdaFace margin-softmax over a FIXED set of identity prototypes.

Standard AdaFace (Kim et al., CVPR 2022) margin head, except that the classifier kernel
is not learned: it is the L2-normalized mean FR embedding of the real images of each
training identity (``scripts/dataset/compute_celeba_adaface_prototypes.py``). Used by
the identity prototype estimator for L_ID and L_ID-S.

A face that drifts toward the mean of all identities is roughly equidistant to every
prototype, so the margin-softmax penalizes it for every sample. This is what keeps the
predicted prototypes of different people apart.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn


class AdaFaceMargin(nn.Module):
    def __init__(self, prototypes, m=0.4, h=0.333, s=64.0, t_alpha=0.01, eps=1e-3):
        """prototypes: [num_id, 512] (any norm; L2-normalized here)."""
        super().__init__()
        self.register_buffer("kernel", self.as_kernel(prototypes))
        self.m = m
        self.h = h
        self.s = s
        self.t_alpha = t_alpha
        self.eps = eps
        # EMA of the batch feature-norm mean/std (AdaFace's norm adaptation).
        self.register_buffer("batch_mean", torch.tensor(20.0))
        self.register_buffer("batch_std", torch.tensor(100.0))

    @staticmethod
    def as_kernel(prototypes):
        """[num_id, 512] prototypes -> [512, num_id] kernel."""
        return F.normalize(prototypes.float(), dim=1).t().contiguous()

    def forward(self, embeddings, norms, label, kernel=None):
        """Scaled logits [B, num_id].

        Args:
            embeddings: [B, 512] L2-normalized FR features.
            norms: [B, 1] feature norms before normalization.
            label: [B] prototype column indices.
            kernel: optional [512, num_id] override, so that validation (whose identities
                are disjoint from training) is scored against its own prototypes while
                sharing m/s and the feature-norm EMA.
        """
        kernel = self.kernel if kernel is None else kernel
        cosine = (embeddings @ kernel).clamp(-1 + self.eps, 1 - self.eps)

        safe_norms = norms.clip(min=0.001, max=100.0).clone().detach()
        if self.training:
            mean = safe_norms.mean().detach()
            std = safe_norms.std().detach()
            self.batch_mean = self.t_alpha * mean + (1 - self.t_alpha) * self.batch_mean
            self.batch_std = self.t_alpha * std + (1 - self.t_alpha) * self.batch_std

        margin_scaler = (safe_norms - self.batch_mean) / (self.batch_std + self.eps)
        margin_scaler = (margin_scaler * self.h).clip(-1.0, 1.0)

        onehot = torch.zeros_like(cosine)
        onehot.scatter_(1, label.reshape(-1, 1), 1.0)

        # adaptive angular margin (ArcFace-like), on the target column
        g_angular = -self.m * margin_scaler
        theta = cosine.acos()
        theta_m = (theta + onehot * g_angular).clip(self.eps, math.pi - self.eps)
        cosine = theta_m.cos()

        # adaptive additive margin (CosFace-like)
        g_add = self.m + self.m * margin_scaler
        cosine = cosine - onehot * g_add

        return cosine * self.s
