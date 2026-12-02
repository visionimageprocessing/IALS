"""Per-identity tables (one vector per CelebA identity), stored as safetensors.

safetensors holds tensors only, so a table is three of them, row-aligned:

    ids     [N]       int64, the WebDataset ``json.identity`` of each row
    values  [N, ...]  the per-identity vector (a W+ latent, or an AdaFace class center)
    counts  [N]       int64, how many images each row was averaged over

Used for the target of L_PROTO (``celeba_ffhq_identity_centroids_psp_{train,valid}.safetensors``) and
the AdaFace kernel of L_ID / L_ID-S (``celeba_adaface_prototypes_{train,valid}.safetensors``).
"""

import torch
from safetensors.torch import load_file, save_file


def save_table(path, ids, values, counts):
    save_file({"ids": torch.as_tensor(ids, dtype=torch.long).contiguous(),
               "values": values.contiguous(),
               "counts": torch.as_tensor(counts, dtype=torch.long).contiguous()}, path)


def load_table(path):
    """-> (ids [N], values [N, ...], counts [N])"""
    t = load_file(path)
    return t["ids"], t["values"], t["counts"]
