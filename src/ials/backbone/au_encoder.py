"""Frozen, differentiable Action Unit encoder used by L_AU-S.

Wraps the ME-GraphAU v2 multitask model shipped with py-feat (>= 2.1,
``feat.multitask.model_v2.MEGraphAUv2``), which predicts the presence probabilities of
20 AUs from a face chip. It is used as a loss, so gradients must reach the pixels; py-feat's
own inference wrapper runs under ``torch.inference_mode`` and cannot be used, so the
preprocessing is reproduced here.

Input: FFHQ-aligned images in [-1, 1]. The FFHQ face rectangle (the same one the FR
encoder sees) is cropped and resized to the 256px chip the model was trained on, then to
its 224px input. Absolute AU values are biased by the framing difference from py-feat's
RetinaFace chips; L_AU-S compares two identically framed images, which is unaffected.

The AU head is a clamped cosine, so an AU that is confidently absent reads exactly 0 and
passes no gradient.
"""

import json

import torch
import torch.nn.functional as F
from torch import nn

CHIP_SIZE = 256
MODEL_INPUT = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
FFHQ_FACE_BOX = (35, 223, 32, 220)  # top, bottom, left, right at 256x256
HF_REPO = "py-feat/face_multitask_v2"
WEIGHTS_FILE = "face_multitask_v28.safetensors"


def _import_model_classes():
    """Import py-feat's multitask model without its video decoder.

    ``import feat`` loads torchcodec, which fails to dlopen on hosts whose system ffmpeg
    it does not support. Nothing here decodes video, so on that specific failure
    torchcodec is replaced by a stub and the import retried.
    """
    import sys
    import traceback
    import types

    try:
        from feat.multitask.model_v2 import MEGraphAUv2, ModelV2Config

        return MEGraphAUv2, ModelV2Config
    except OSError as e:
        # the message names the missing shared object (e.g. libnvrtc), not torchcodec
        if not any("torchcodec" in f.filename for f in traceback.extract_tb(e.__traceback__)):
            raise
        for name in [m for m in sys.modules if m == "feat" or m.startswith(("feat.", "torchcodec"))]:
            del sys.modules[name]

    class _Stub(types.ModuleType):
        def __getattr__(self, name):
            if name.startswith("__"):
                raise AttributeError(name)
            return type(name, (), {})

    for name in ("torchcodec", "torchcodec._core", "torchcodec._core.ops", "torchcodec.decoders",
                 "torchcodec.encoders", "torchcodec._internally_replaced_utils"):
        sys.modules.setdefault(name, _Stub(name))
    from feat.multitask.model_v2 import MEGraphAUv2, ModelV2Config

    return MEGraphAUv2, ModelV2Config


def _load_weights(path):
    """(config, state_dict) from a .safetensors whose metadata carries the config JSON."""
    from safetensors import safe_open
    from safetensors.torch import load_file

    if path is None:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(repo_id=HF_REPO, filename=WEIGHTS_FILE)
    with safe_open(path, framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
    if "config" not in meta:
        raise RuntimeError(f"{path}: safetensors metadata has no 'config'")
    return json.loads(meta["config"]), load_file(path, device="cpu")


class AUEncoder(nn.Module):
    """[B, 3, H, W] in [-1, 1] -> [B, 20] AU presence probabilities in [0, 1]."""

    N_AU = 20

    def __init__(self, weights_path=None):
        """weights_path: ``face_multitask_v28.safetensors``; None downloads it from HF."""
        super().__init__()
        MEGraphAUv2, ModelV2Config = _import_model_classes()
        cfg_dict, state = _load_weights(weights_path)
        valid = set(ModelV2Config.__dataclass_fields__)
        cfg = ModelV2Config(
            **{k: v for k, v in cfg_dict.items() if k in valid and k not in ("pretrained", "use_head_v2")},
            pretrained=False,
            use_head_v2=cfg_dict.get("use_head_v2", False),
        )
        assert cfg.n_au == self.N_AU, f"checkpoint has {cfg.n_au} AUs"
        model = MEGraphAUv2(cfg)
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing or unexpected:
            raise RuntimeError(f"AU checkpoint mismatch: {len(missing)} missing, {len(unexpected)} unexpected")
        self.model = model.eval()
        for p in self.model.parameters():
            p.requires_grad = False
        self.register_buffer("_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, img):
        x = (img + 1) / 2
        if x.shape[-2:] != (CHIP_SIZE, CHIP_SIZE):
            x = F.interpolate(x, size=(CHIP_SIZE, CHIP_SIZE), mode="bilinear", align_corners=False)
        t, b, l, r = FFHQ_FACE_BOX
        x = F.interpolate(x[:, :, t:b, l:r], size=(CHIP_SIZE, CHIP_SIZE), mode="bilinear", align_corners=False)
        # antialias=True matches py-feat's TF.resize
        x = F.interpolate(x, size=(MODEL_INPUT, MODEL_INPUT), mode="bilinear", align_corners=False, antialias=True)
        x = (x - self._mean) / self._std
        return self.model(x)["p_au"]
