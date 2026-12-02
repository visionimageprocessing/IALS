import torch
import torch.nn as nn

from ials.backbone.psp.psp_encoders import pSpEncoder


class PSPIdentityPrototypeEstimator(torch.nn.Module):
    """phi of the ACCV 2026 Workshop paper: a pSp encoder followed by a 9216x9216 Linear.

    Loads the estimator weights out of either a Lightning checkpoint written by
    ``AttributeSwapPrototypeEstimation`` or a .safetensors file holding only those tensors. The key
    prefix ``psp_estimator.`` is the older spelling of ``prototype_estimator.``.

    Input: FFHQ-aligned 256px images in [-1, 1]. Output: [B, 9216] W+ residual with respect
    to the generator's latent_avg.
    """

    ENCODER_PREFIXES = ("prototype_estimator.", "psp_estimator.")

    def __init__(self, ckpt_path):
        super().__init__()
        self.encoder = pSpEncoder(model_path=None, arch="wp")
        self.linear = nn.Linear(9216, 9216)
        if str(ckpt_path).endswith(".safetensors"):
            from safetensors.torch import load_file
            sd = load_file(ckpt_path)
        else:  # a Lightning checkpoint of AttributeSwapPrototypeEstimation
            sd = torch.load(ckpt_path, map_location="cpu", weights_only=False, mmap=True)["state_dict"]
        enc = {}
        for prefix in self.ENCODER_PREFIXES:
            enc = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
            if enc:
                break
        if not enc:
            raise KeyError(f"{ckpt_path}: no estimator weights under {self.ENCODER_PREFIXES}")
        self.encoder.load_state_dict(enc)
        self.linear.load_state_dict({k[len("linear."):]: v for k, v in sd.items() if k.startswith("linear.")})

    def forward(self, x):
        w = self.encoder(x)
        return self.linear(w.reshape(w.size(0), -1))
