"""Latent-space augmentation of a fixed few-shot training set.

The few-shot set is small and fixed, so it is decomposed ONCE per split and a whole epoch
of synthetic images (one per real image) is generated at the start of every epoch. The
classifier then sees the real and synthetic images shuffled together. This is what lets
the anchor come from anywhere in the training set rather than from the same mini-batch.

With psi the frozen pSp encoder and phi the identity prototype estimator,

    w_tilde_i = phi(x_i),   dw_i = psi(x_i) - phi(x_i)

and for each real image i, with j a random training image of the SAME class and
alpha ~ U[0, 1], the synthetic image is G(w) with

    ials           w = w_tilde_a + (1 - alpha) dw_i + alpha dw_j
                   the anchor a is another training image: every prototype of the training
                   set is an anchor, and anchors are dealt to the residuals in class-cycling
                   order (``assign_anchors``), re-dealt every epoch
    self_anchored  w = w_tilde_i + (1 - alpha) dw_i + alpha dw_j       (ablation, x_a = x_i)
    latent_interp  w = (1 - alpha) psi(x_i) + alpha psi(x_j)           (ablation, W+ interpolation)
    stylemix       psi(x_i) with layers 8-17 replaced by a mapping-network sample at
                   truncation 0.7 (Chai et al.)

The synthetic image keeps the label of x_i. All latents are residuals w.r.t. latent_avg.
"""

import torch
import torch.nn.functional as F

from ials.backbone.psp.identity_prototype_estimator import PSPIdentityPrototypeEstimator
from ials.backbone.psp.psp_encoders import pSpEncoder

N_STYLES, STYLE_DIM = 18, 512
POLICIES = ("ials", "self_anchored", "latent_interp", "stylemix")
STYLEMIX_CUTOFF, STYLEMIX_TRUNCATION = 8, 0.7


@torch.no_grad()
def decompose(images, psp_path, estimator_ckpt, device, batch=8):
    """(prototype, residual), both [N, 18, 512], for a fixed image set.

    estimator_ckpt=None returns a zero prototype, so that the residual is the inversion itself.
    """
    inverter = pSpEncoder(model_path=psp_path, arch="wp").eval().to(device)
    w = torch.cat([inverter(images[k:k + batch].to(device)) for k in range(0, len(images), batch)])
    del inverter
    if estimator_ckpt is None:
        return torch.zeros_like(w), w
    phi = PSPIdentityPrototypeEstimator(estimator_ckpt).eval().to(device)
    proto = torch.cat([phi(images[k:k + batch].to(device)) for k in range(0, len(images), batch)])
    proto = proto.view(-1, N_STYLES, STYLE_DIM)
    del phi
    torch.cuda.empty_cache()
    return proto, w - proto


def build_class_index(labels, n_classes):
    """labels [N] -> one index tensor per class"""
    return [(labels == c).nonzero(as_tuple=True)[0] for c in range(n_classes)]


def sample_partners(labels, class_index, generator):
    """For each training image i, a random OTHER training image of the same class.

    Drawn from the whole training set, not the mini-batch: with 7 classes and a batch of 8
    a batch rarely holds a second member of a class. Falls back to i itself when its class
    has a single member.
    """
    out = torch.arange(len(labels))
    for i in range(len(labels)):
        cand = class_index[int(labels[i])]
        cand = cand[cand != i]
        if cand.numel() > 0:
            out[i] = cand[torch.randint(cand.numel(), (1,), generator=generator)]
    return out


def assign_anchors(labels, n_anchors, n_classes, generator):
    """[N] anchor indices in [0, n_anchors), dealt so that one anchor wears several labels.

    Residuals are visited in class-cycling order (class 0 shot 0, class 1 shot 0, ...,
    class 0 shot 1, ...) and a freshly permuted anchor pool is cycled over that order.
    """
    per_class = [[] for _ in range(n_classes)]
    for i, c in enumerate(labels.tolist()):
        per_class[int(c)].append(i)
    order = [v[r] for r in range(max((len(v) for v in per_class), default=0))
             for v in per_class if r < len(v)]
    perm = torch.randperm(n_anchors, generator=generator)
    out = torch.empty(len(order), dtype=torch.long)
    for t, i in enumerate(order):
        out[i] = perm[t % n_anchors]
    return out


def label_spread(anchor_idx, labels):
    """(mean number of distinct labels an anchor is seen wearing, anchors in use)"""
    seen = {}
    for a, y in zip(anchor_idx.tolist(), labels.tolist()):
        seen.setdefault(int(a), set()).add(int(y))
    return sum(len(v) for v in seen.values()) / max(len(seen), 1), len(seen)


class FewShotSynthesizer:
    """One synthetic image per training image, regenerated every epoch."""

    def __init__(self, policy, generator, latent_avg, n_classes, fixed_alpha=None, chunk=8, out_size=256):
        assert policy in POLICIES, f"policy must be one of {POLICIES}"
        self.policy = policy
        self.G = generator
        self.lat = latent_avg
        self.n_classes = n_classes
        self.fixed_alpha = fixed_alpha
        self.chunk = chunk
        self.out_size = out_size

    def fit(self, proto, resid, labels, split_seed):
        """Bind one split. Its anchor pool is drawn here and held fixed for the run."""
        self.proto, self.resid = proto, resid
        self.labels = labels.cpu()
        self.class_index = build_class_index(self.labels, self.n_classes)
        self.n_anchors = self.anchor_bank = self.g_anchor = None
        if self.policy == "ials":
            # its own generator, so the partner and alpha streams match the other policies
            self.g_anchor = torch.Generator().manual_seed(split_seed + 10007)
            self.n_anchors = len(self.labels)
            pick = torch.randperm(self.n_anchors, generator=self.g_anchor)[:self.n_anchors]
            self.anchor_bank = proto[pick.to(proto.device)]

    @torch.no_grad()
    def _decode(self, w):
        outs = []
        for k in range(0, w.size(0), self.chunk):
            img, _ = self.G([w[k:k + self.chunk] + self.lat], input_is_latent=True, randomize_noise=False)
            outs.append(F.interpolate(img, self.out_size, mode="bilinear", align_corners=False).clamp(-1, 1))
        return torch.cat(outs)

    @torch.no_grad()
    def epoch(self, generator):
        """Synthetic images [N, 3, 256, 256] in [-1, 1] for one epoch, plus diagnostics."""
        n, dev = len(self.labels), self.proto.device
        partner = sample_partners(self.labels, self.class_index, generator)
        if self.fixed_alpha is not None:
            alpha = torch.full((n, 1, 1), float(self.fixed_alpha), device=dev)
        else:
            alpha = torch.rand(n, 1, 1, device=dev)
        info = {}
        if self.policy == "ials":
            anchor_sel = assign_anchors(self.labels, self.n_anchors, self.n_classes, self.g_anchor)
            info["labels_per_anchor"], info["anchors_used"] = label_spread(anchor_sel, self.labels)

        out = []
        for k in range(0, n, self.chunk):
            i = torch.arange(k, min(k + self.chunk, n), device=dev)
            j = partner[k:k + self.chunk].to(dev)
            a = alpha[k:k + self.chunk]
            if self.policy == "ials":
                anchor = self.anchor_bank[anchor_sel[k:k + self.chunk].to(dev)]
                w = anchor + (1.0 - a) * self.resid[i] + a * self.resid[j]
            elif self.policy == "self_anchored":
                w = self.proto[i] + (1.0 - a) * self.resid[i] + a * self.resid[j]
            elif self.policy == "latent_interp":
                wi, wj = self.proto[i] + self.resid[i], self.proto[j] + self.resid[j]
                w = wi + a * (wj - wi)
            else:  # stylemix
                w = (self.proto[i] + self.resid[i]).clone()
                z = torch.randn(w.size(0), STYLE_DIM, device=dev)
                donor = self.G.get_latent(z).unsqueeze(1).repeat(1, N_STYLES, 1)
                donor = STYLEMIX_TRUNCATION * (donor - self.lat)
                w[:, STYLEMIX_CUTOFF:] = donor[:, STYLEMIX_CUTOFF:]
            out.append(self._decode(w))
        return torch.cat(out), info
