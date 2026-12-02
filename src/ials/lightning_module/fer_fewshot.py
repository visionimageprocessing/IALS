"""Few-shot AffectNet-7 expression recognition (ACCV 2026 Workshop, Tables 1 and 3).

An AdaFace IR50 backbone with a linear head is fine-tuned end-to-end on K images per class
with AdamW (lr 1e-4) for 30 epochs, and the reported number is the MAXIMUM validation
accuracy over epochs (``valid/best_accuracy``), averaged over five independently drawn
splits (one run per split, ``datamodule.split_seed``).

``policy`` selects the augmentation:

    none          horizontal flip only
    colorjitter   ColorJitter(0.5, 0.5, 0.5, hue=0.1), every step
    erasing       RandomErasing(p=0.5, scale=(0.02, 0.33))
    randaugment   RandAugment(num_ops=2, magnitude=9)
    mixup         Beta(0.2, 0.2), labels mixed the same way
    cutmix        Beta(1, 1), label mixed by patch area
    mixaugment    the mixup batch trained together with the real one
    ials / self_anchored / latent_interp / stylemix
                  latent-space synthesis, see ``ials.da.fewshot_synthesis``. One synthetic
                  image per real image is generated at the start of every epoch and the
                  two are shuffled together, so an epoch has twice as many steps. Every
                  image in a latent-space batch, real or synthetic, then gets a horizontal
                  flip and ColorJitter(0.5, 0.5, 0.5) with p = 0.2.

The image-level baselines all apply the horizontal flip to their (real) batch first.
"""

import math

import hydra
import torch
import torch.nn.functional as F
from lightning.pytorch import LightningModule
from torchvision import transforms

from ials.backbone.stylegan2 import load_decoder
from ials.da.fewshot_synthesis import POLICIES as LATENT_POLICIES
from ials.da.fewshot_synthesis import FewShotSynthesizer, decompose

IMAGE_POLICIES = ("none", "colorjitter", "erasing", "randaugment", "mixup", "cutmix", "mixaugment")


def to_signed(x):
    """uint8 [0, 255] -> float [-1, 1]"""
    return x.float().div_(127.5).sub_(1.0)


def hflip(x):
    f = torch.rand(x.size(0), device=x.device) < 0.5
    return torch.where(f.view(-1, 1, 1, 1), x.flip(-1), x)


class FERFewShot(LightningModule):
    def __init__(
        self,
        backbone,
        policy="none",
        num_classes=7,
        batch_size=8,
        optimizer=None,
        psp_encoder_path=None,
        decoder_ckpt_path=None,
        identity_prototype_ckpt_path=None,
        fixed_alpha=None,
    ):
        super().__init__()
        assert policy in IMAGE_POLICIES + LATENT_POLICIES, f"unknown policy {policy}"
        self.policy = policy
        self.latent = policy in LATENT_POLICIES
        self.num_classes = num_classes
        self.batch_size = batch_size
        self.optimizer_config = optimizer
        self.psp_encoder_path = psp_encoder_path
        self.decoder_ckpt_path = decoder_ckpt_path
        # Style-mix keeps the inverted code whole, so it never needs the estimator
        self.identity_prototype_ckpt_path = identity_prototype_ckpt_path if policy != "stylemix" else None
        self.fixed_alpha = fixed_alpha

        self.backbone = hydra.utils.instantiate(backbone.model)
        self.head = torch.nn.Linear(backbone.feature_size, num_classes)
        self.face_pool = torch.nn.AdaptiveAvgPool2d((112, 112))

        self.jitter = transforms.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5)
        self.strong_jitter = transforms.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5, hue=0.1)
        self.eraser = transforms.RandomErasing(p=0.5, scale=(0.02, 0.33), ratio=(0.3, 3.3), value=0)
        self.randaug = transforms.RandAugment(num_ops=2, magnitude=9)

        # frozen, and kept out of the module tree so that it is not checkpointed
        self._synth = None
        self.best_acc = 0.0

    # ------------------------------------------------------------------ setup
    def on_fit_start(self):
        dm = self.trainer.datamodule
        self.split_seed = dm.split_seed
        self.train_x = to_signed(dm.train_x.to(self.device))
        self.train_y = dm.train_y.to(self.device)
        self.n_real = self.train_x.size(0)
        # partners, batch order and the batch-level mixing draw from this generator
        self.g = torch.Generator().manual_seed(self.split_seed)
        if self.latent:
            generator, latent_avg = load_decoder(self.decoder_ckpt_path)
            for p in generator.parameters():
                p.requires_grad_(False)
            self._synth = FewShotSynthesizer(self.policy, generator.eval().to(self.device),
                                             latent_avg.to(self.device), self.num_classes,
                                             fixed_alpha=self.fixed_alpha)
            proto, resid = decompose(self.train_x, self.psp_encoder_path, self.identity_prototype_ckpt_path,
                                     self.device)
            self._synth.fit(proto, resid, self.train_y, self.split_seed)
            print(f"latents: residual norm {resid.flatten(1).norm(dim=1).mean():.2f} / "
                  f"prototype norm {proto.flatten(1).norm(dim=1).mean():.2f}")

    @property
    def steps_per_epoch(self):
        """Read by the datamodule, whose training loader yields only step indices."""
        n = len(self.trainer.datamodule.train_y) * (2 if self.latent else 1)
        return math.ceil(n / self.batch_size)

    def on_train_epoch_start(self):
        if self.latent:
            syn_x, info = self._synth.epoch(self.g)
            self.epoch_x = torch.cat([self.train_x, syn_x])
            self.epoch_y = torch.cat([self.train_y, self.train_y])
            if self.current_epoch == 0:
                drift = ((syn_x - self.train_x).flatten(1).norm(dim=1) / self.train_x.flatten(1).norm(dim=1)).mean()
                info["drift_rel_l2"] = float(drift)
                print(f"synthesis: {info}")
            for k, v in info.items():
                self.log(f"syn/{k}", float(v), on_epoch=True)
        else:
            self.epoch_x, self.epoch_y = self.train_x, self.train_y
        self.order = torch.randperm(self.epoch_x.size(0), generator=self.g)

    # ------------------------------------------------------------------ model
    def forward(self, img_256):
        return self.head(self.backbone(self.face_pool(img_256[:, :, 35:223, 32:220])))

    def _color_jitter(self, x, p=0.2):
        keep = torch.rand(x.size(0), device=x.device) >= p
        out = self.jitter((x * 0.5 + 0.5).clamp(0, 1)) * 2 - 1
        return torch.where(keep.view(-1, 1, 1, 1), x, out)

    def training_step(self, step, batch_idx):
        idx = self.order[step * self.batch_size:(step + 1) * self.batch_size]
        xb, yb = self.epoch_x[idx.to(self.device)], self.epoch_y[idx.to(self.device)]
        xb = self._color_jitter(hflip(xb)) if self.latent else hflip(xb)

        p = self.policy
        if p == "colorjitter":
            # hue jitter comes back non-contiguous, which the backbone's flatten cannot take
            xb = (self.strong_jitter((xb * 0.5 + 0.5).clamp(0, 1)) * 2 - 1).contiguous()
            loss = F.cross_entropy(self(xb), yb)
        elif p == "erasing":
            loss = F.cross_entropy(self(torch.stack([self.eraser(img) for img in xb])), yb)
        elif p == "randaugment":
            u8 = ((xb * 0.5 + 0.5).clamp(0, 1) * 255).to(torch.uint8)
            loss = F.cross_entropy(self(self.randaug(u8).float().div(127.5).sub(1.0).contiguous()), yb)
        elif p in ("mixup", "cutmix", "mixaugment"):
            a = 1.0 if p == "cutmix" else 0.2
            lam = float(torch.distributions.Beta(a, a).sample())
            perm = torch.randperm(xb.size(0), generator=self.g).to(self.device)
            if p == "cutmix":
                h, w = xb.shape[2], xb.shape[3]
                cut = (1.0 - lam) ** 0.5
                cw, ch = int(w * cut), int(h * cut)
                cx = int(torch.randint(w, (1,), generator=self.g))
                cy = int(torch.randint(h, (1,), generator=self.g))
                x1, x2 = max(cx - cw // 2, 0), min(cx + cw // 2, w)
                y1, y2 = max(cy - ch // 2, 0), min(cy + ch // 2, h)
                mixed = xb.clone()
                mixed[:, :, y1:y2, x1:x2] = xb[perm][:, :, y1:y2, x1:x2]
                lam = 1.0 - (x2 - x1) * (y2 - y1) / float(w * h)
            else:
                mixed = lam * xb + (1 - lam) * xb[perm]
            # the real batch goes through first: BatchNorm's running statistics see the
            # two forwards in this order
            loss = F.cross_entropy(self(xb), yb) if p == "mixaugment" else 0.0
            out = self(mixed)
            loss = loss + lam * F.cross_entropy(out, yb) + (1 - lam) * F.cross_entropy(out, yb[perm])
        else:
            loss = F.cross_entropy(self(xb), yb)

        self.log("train/loss", loss, on_step=False, on_epoch=True, batch_size=xb.size(0))
        return loss

    # ------------------------------------------------------------------ validation
    def on_validation_epoch_start(self):
        self._correct = self._count = 0

    def validation_step(self, batch, batch_idx):
        x, y = batch
        pred = self(to_signed(x)).argmax(1)
        self._correct += int((pred == y).sum())
        self._count += y.numel()

    def on_validation_epoch_end(self):
        acc = 100.0 * self._correct / max(self._count, 1)
        if not self.trainer.sanity_checking:
            self.best_acc = max(self.best_acc, acc)
        self.log("valid/accuracy", acc)
        self.log("valid/best_accuracy", self.best_acc)

    def on_fit_end(self):
        print(f"max val acc = {self.best_acc:.2f}")

    def configure_optimizers(self):
        params = list(self.backbone.parameters()) + list(self.head.parameters())
        return hydra.utils.instantiate(self.optimizer_config, params=params)
