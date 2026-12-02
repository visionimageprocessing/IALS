"""Identity prototype estimator trained with attribute-swap losses (ACCV 2026 Workshop).

The estimator phi is a trainable pSp encoder, initialized from the FFHQ inversion encoder
psi, followed by a linear layer on its 18x512 output (initialized to the identity, so that
training starts from psi). It is trained on CelebA with

    L = L_PROTO + lambda_ID * L_ID + lambda_ID-S * L_ID-S + lambda_AU-S * L_AU-S

All latents are W+ residuals with respect to the generator's latent_avg, as pSp outputs.
G is the frozen StyleGAN2-FFHQ generator, f a frozen AdaFace IR101 recognizer (input: the
FFHQ face crop pooled to 112px), A the frozen AU encoder (``ials.backbone.au_encoder``),
and c_i the identity of x_i.

L_PROTO   regression onto the per-identity mean of the pSp inversions,

              L_PROTO = || phi(x_i) - w_bar_{c_i} ||^2,   w_bar_c = mean_{j in I_c} psi(x_j)

          (``torch.nn.MSELoss``, i.e. averaged over the 9216 dimensions).

L_ID      the decoded prototype must be recognized as its own identity:

              L_ID = AdaFace(f(G(phi(x_i))); K, c_i)

          AdaFace margin-softmax (m = 0.4, s = 64) against a FIXED kernel K whose columns
          are the L2-normalized mean f-embeddings of the real images of each training
          identity (``ials.losses.AdaFaceMargin``).

Attribute swap. Within a batch, sample i takes its residual from j = i - 1 (a cyclic
shift), and pairs with c_i = c_j are skipped:

              dw_j        = psi(x_j) - phi(x_j)
              w_swap_ij   = phi(x_i) + dw_j

          psi(x_j) is computed without gradient; the gradient reaches phi through both
          phi(x_i) and phi(x_j).

L_ID-S    the swapped face must show identity c_i:

              L_ID-S = AdaFace(f(G(w_swap_ij)); K, c_i)

L_AU-S    and keep the AUs of the photo it borrowed the residual from:

              L_AU-S = || A(G(w_swap_ij)) - A(x_j) ||^2     (mean over the 20 AUs)

          A(x_j) is read off the real photo and carries no gradient.

L_ID-S and L_AU-S are imposed together because each alone has a degenerate solution: the
AUs are unchanged by a swap that does not move the photo at all, and the recognizer is
satisfied by one that replaces all of it, expression included.

Validation identities are disjoint from training, so validation reads its own tables: the
L_PROTO target (``identity_prototypes_valid_path``) and the AdaFace kernel
(``adaface_prototypes_valid_path``).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from hydra.utils import instantiate
from lightning.pytorch import LightningModule

from ials.backbone.stylegan2 import load_decoder
from ials.identity_tables import load_table
from ials.losses import AdaFaceMargin

N_STYLES, STYLE_DIM = 18, 512
WPLUS_DIM = N_STYLES * STYLE_DIM


def identity_lut(ids):
    """identity -> row of the table, -1 for identities without one."""
    ids = torch.as_tensor(ids, dtype=torch.long)
    lut = torch.full((int(ids.max()) + 1,), -1, dtype=torch.long)
    lut[ids] = torch.arange(len(ids))
    return lut


class AttributeSwapPrototypeEstimation(LightningModule):
    def __init__(
        self,
        psp_network,
        fr_network,
        identity_prototypes_path,
        identity_prototypes_valid_path=None,
        decoder_ckpt_path=None,
        adaface_prototypes_path=None,
        adaface_prototypes_valid_path=None,
        au_encoder=None,
        id_loss_weight=0.01,
        id_swap_loss_weight=0.01,
        au_swap_loss_weight=1.0,
        adaface_m=0.4,
        adaface_s=64.0,
        optimizer=None,
        lr_scheduler=None,
    ):
        super().__init__()
        self.id_loss_weight = id_loss_weight
        self.id_swap_loss_weight = id_swap_loss_weight
        self.au_swap_loss_weight = au_swap_loss_weight
        self.optimizer_config = optimizer
        self.lr_scheduler_config = lr_scheduler
        needs_adaface = id_loss_weight > 0 or id_swap_loss_weight > 0
        needs_swap = id_swap_loss_weight > 0 or au_swap_loss_weight > 0

        # phi: trainable pSp encoder + Linear, initialized so that phi = psi at step 0
        self.prototype_estimator = instantiate(psp_network.model)
        self.linear = nn.Linear(WPLUS_DIM, WPLUS_DIM)
        nn.init.eye_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

        # L_PROTO target, {identity: [18, 512]}, one table per side of the identity split
        ids, values, _ = load_table(identity_prototypes_path)
        self.identity_prototypes = dict(zip(ids.tolist(), values))
        self.identity_prototypes_valid = self.identity_prototypes
        if identity_prototypes_valid_path:
            ids_v, values_v, _ = load_table(identity_prototypes_valid_path)
            self.identity_prototypes_valid = dict(zip(ids_v.tolist(), values_v))

        self.fr_encoder = self._frozen(instantiate(fr_network.model))
        self.face_pool = nn.AdaptiveAvgPool2d((112, 112))

        self.generator = None
        if needs_adaface or needs_swap:
            assert decoder_ckpt_path, "L_ID / L_ID-S / L_AU-S decode through G: set decoder_ckpt_path"
            generator, latent_avg = load_decoder(decoder_ckpt_path)
            self.generator = self._frozen(generator)
            self.register_buffer("latent_avg", latent_avg)

        self.adaface_margin = None
        if needs_adaface:
            assert adaface_prototypes_path, "L_ID / L_ID-S need adaface_prototypes_path"
            ids, protos, _ = load_table(adaface_prototypes_path)
            self.adaface_margin = AdaFaceMargin(protos, m=adaface_m, s=adaface_s)
            self.register_buffer("id_lut", identity_lut(ids))
            self.register_buffer("kernel_valid", None)
            self.register_buffer("id_lut_valid", None)
            if adaface_prototypes_valid_path:
                ids_v, protos_v, _ = load_table(adaface_prototypes_valid_path)
                self.kernel_valid = AdaFaceMargin.as_kernel(protos_v)
                self.id_lut_valid = identity_lut(ids_v)

        # psi, frozen: the swap needs the true inversion of x_j, and prototype_estimator
        # stops being one as soon as training starts
        self.psp_inverter = None
        if needs_swap:
            self.psp_inverter = self._frozen(instantiate(psp_network.model))

        # Held in a list so that it is not a child module: its ~90M frozen parameters come
        # from their own weights file and have no place in the checkpoint.
        self._au = None
        if au_swap_loss_weight > 0:
            assert au_encoder is not None, "L_AU-S needs au_encoder"
            self._au = [instantiate(au_encoder)]

        self.criterion = nn.MSELoss()

    @staticmethod
    def _frozen(module):
        module.eval()
        for p in module.parameters():
            p.requires_grad = False
        return module

    def _crop_for_fr(self, img):
        """FFHQ-aligned image -> 112px face crop (pSp IDLoss style)."""
        if img.shape[2] != 256 or img.shape[3] != 256:
            img = F.interpolate(img, size=256, mode="bilinear", align_corners=False)
        return self.face_pool(img[:, :, 35:223, 32:220])

    def estimate(self, img_256):
        """phi(x): [B, 3, 256, 256] -> [B, 9216] W+ residual."""
        w = self.prototype_estimator(img_256)
        return self.linear(w.reshape(w.size(0), -1))

    def forward(self, img_256):
        return self.estimate(img_256)

    def _decode(self, w_flat):
        w = w_flat.view(-1, N_STYLES, STYLE_DIM) + self.latent_avg
        img, _ = self.generator([w], input_is_latent=True, randomize_noise=False)
        return img

    def _adaface_ce(self, img, identities, mode):
        """AdaFace margin CE of f(img) against the prototype kernel (skips unknown ids)."""
        lut, kernel = self.id_lut, None
        if mode != "train" and self.id_lut_valid is not None:
            lut, kernel = self.id_lut_valid, self.kernel_valid
        ids = identities.long().to(lut.device)
        idx = torch.full_like(ids, -1)
        inrange = ids < lut.numel()
        idx[inrange] = lut[ids[inrange]]
        valid = idx >= 0
        feat = self.fr_encoder(self._crop_for_fr(img))
        if valid.sum() == 0:
            return feat.new_zeros(())
        feat = feat[valid]
        logits = self.adaface_margin(F.normalize(feat, p=2, dim=1), feat.norm(dim=1, keepdim=True),
                                     idx[valid], kernel=kernel)
        return F.cross_entropy(logits, idx[valid])

    def _log(self, name, value, mode, batch_size):
        self.log(f"{mode}/{name}", value, on_step=False, on_epoch=True, batch_size=batch_size, sync_dist=True)

    def _shared_step(self, batch, mode):
        img, identities = batch[0], batch[1]
        B = img.size(0)

        mapped = self.estimate(img)
        table = self.identity_prototypes if mode == "train" else self.identity_prototypes_valid
        target = torch.stack([table[int(i)].flatten() for i in identities]).to(mapped.device)

        proto_loss = self.criterion(mapped, target)
        loss = proto_loss
        self._log("proto_loss", proto_loss, mode, B)

        if self.id_loss_weight > 0:
            id_loss = self._adaface_ce(self._decode(mapped), identities, mode)
            loss = loss + self.id_loss_weight * id_loss
            self._log("id_loss", id_loss, mode, B)

        if self.psp_inverter is not None:
            ids = identities.to(mapped.device)
            j = torch.roll(torch.arange(B, device=mapped.device), 1)
            ok = ids != ids[j]
            if ok.any():
                with torch.no_grad():
                    w_inv = self.psp_inverter(img).reshape(B, -1)
                # phi(x_i) + (psi(x_j) - phi(x_j))
                swapped = self._decode((w_inv[j] - mapped[j] + mapped)[ok])

                if self.id_swap_loss_weight > 0:
                    id_swap_loss = self._adaface_ce(swapped, ids[ok], mode)
                    loss = loss + self.id_swap_loss_weight * id_swap_loss
                    self._log("id_swap_loss", id_swap_loss, mode, B)

                if self.au_swap_loss_weight > 0:
                    au = self._au[0].to(mapped.device)
                    with torch.no_grad():
                        ref = au(img[j][ok])
                    au_swap_loss = F.mse_loss(au(swapped), ref)
                    loss = loss + self.au_swap_loss_weight * au_swap_loss
                    self._log("au_swap_loss", au_swap_loss, mode, B)
                    # chance level: the same distance between the AUs of unrelated photos
                    with torch.no_grad():
                        self._log("au_swap_loss_chance", F.mse_loss(ref, ref.roll(1, dims=0)), mode, B)

        self.log(f"{mode}/loss", loss, on_step=(mode == "train"), on_epoch=True, prog_bar=True,
                 batch_size=B, sync_dist=True)
        return loss

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, "train")

    def validation_step(self, batch, batch_idx):
        self._shared_step(batch, "valid")

    def test_step(self, batch, batch_idx):
        return self._shared_step(batch, "test")

    def on_train_epoch_end(self):
        opt = self.optimizers()
        if opt is not None:
            self.log("train/lr", opt.param_groups[0]["lr"])

    def configure_optimizers(self):
        params = list(self.prototype_estimator.parameters()) + list(self.linear.parameters())
        opt = instantiate(self.optimizer_config, params=params)
        if self.lr_scheduler_config is None:
            return opt
        return {
            "optimizer": opt,
            "lr_scheduler": {"scheduler": instantiate(self.lr_scheduler_config, optimizer=opt), "interval": "epoch"},
        }
