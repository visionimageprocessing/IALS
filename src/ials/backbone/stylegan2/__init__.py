import torch

from ials.backbone.stylegan2.model import Generator


def load_decoder(ckpt_path):
    """StyleGAN2-FFHQ generator and latent_avg out of a pSp checkpoint (psp_ffhq_encode.pt)."""
    # mmap: only decoder.* and latent_avg are needed out of the ~1.2 GB file
    try:
        ckpt = torch.load(ckpt_path, weights_only=False, map_location="cpu", mmap=True)
    except RuntimeError:  # legacy (non-zipfile) checkpoint, as distributed by pSp
        ckpt = torch.load(ckpt_path, weights_only=False, map_location="cpu")
    generator = Generator(1024, 512, 8, channel_multiplier=2)
    generator.load_state_dict({k[len("decoder."):]: v for k, v in ckpt["state_dict"].items()
                               if k.startswith("decoder.")})
    return generator, ckpt["latent_avg"].clone()
