"""Per-identity AdaFace prototypes for L_ID / L_ID-S (the fixed AdaFace kernel K).

    prototype[c] = L2-normalize( mean over the images x of identity c of f(x) / |f(x)| )

computed with the same FFHQ face crop -> 112px pool that the estimator applies to its
decoded faces, so the prototypes live in the space the generated faces are scored in.

Reads the CelebA WebDataset shards (``scripts/dataset/build_celeba_webdataset.py``) and
keys the prototypes by their ``json.identity``, the same numbering the training loop
uses. Train and valid are identity-disjoint and are written to separate files; the
estimator trains against the first and scores validation against the second.

Output (``ials.identity_tables``): ids [num_id], values [num_id, 512], counts [num_id]

    uv run python scripts/dataset/compute_celeba_adaface_prototypes.py \
        --shards ./data/celeba/webdataset_ffhq \
        --fr ./models/adaface/cvlface_adaface_ir101_webface12m.safetensors \
        --out-prefix ./models/celeba_adaface_prototypes
"""

import argparse
import glob
import os

import torch
import torch.nn.functional as F
import webdataset as wds
from torchvision import transforms

from ials.backbone.iresnet_adaface import build_model
from ials.identity_tables import save_table


@torch.no_grad()
def compute(shards, fr, pool, batch_size, num_workers, device):
    norm = transforms.Normalize([0.5] * 3, [0.5] * 3)
    dataset = (
        wds.WebDataset(shards, shardshuffle=False, empty_check=False)
        .decode("torch")
        .map_dict(jpg=norm)
        .map(lambda s: (s["jpg"], int(s["json"]["identity"])))
    )
    loader = wds.WebLoader(dataset, batch_size=batch_size, num_workers=num_workers)

    # normalize(sum) == normalize(mean), so accumulate sums of unit embeddings
    sums, counts = {}, {}
    n = 0
    for img, ident in loader:
        img = img.to(device)
        if img.shape[2] != 256:
            img = F.interpolate(img, size=256, mode="bilinear", align_corners=False)
        e = F.normalize(fr(pool(img[:, :, 35:223, 32:220])), p=2, dim=1).float().cpu()
        for k, c in enumerate(ident.tolist()):
            sums[c] = sums[c] + e[k] if c in sums else e[k].clone()
            counts[c] = counts.get(c, 0) + 1
        n += img.size(0)
        if n % (batch_size * 100) == 0:
            print(f"  {n} images", flush=True)

    ids = sorted(sums)
    prototypes = F.normalize(torch.stack([sums[c] for c in ids]), p=2, dim=1)
    c = torch.tensor([counts[i] for i in ids])
    print(f"  {n} images, {len(ids)} identities (images/id: min {int(c.min())}, max {int(c.max())}, "
          f"mean {c.float().mean():.1f})")
    return ids, prototypes, c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shards", required=True, help="directory with celeba-{train,valid}-*.tar")
    ap.add_argument("--fr", default="./models/adaface/cvlface_adaface_ir101_webface12m.safetensors")
    ap.add_argument("--out-prefix", default="./models/celeba_adaface_prototypes",
                    help="writes <prefix>_train.safetensors and <prefix>_valid.safetensors")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=8)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    fr = build_model("ir_101", args.fr, input_size=112).eval().to(device)
    pool = torch.nn.AdaptiveAvgPool2d((112, 112))

    shards_dir = os.path.expanduser(args.shards)
    out = {}
    for split in ("train", "valid"):
        shards = sorted(glob.glob(os.path.join(shards_dir, f"*-{split}-*.tar")))
        assert shards, f"no *-{split}-*.tar in {shards_dir}"
        print(f"{split}: {len(shards)} shards")
        out[split] = compute(shards, fr, pool, args.batch_size, args.num_workers, device)

    overlap = set(out["train"][0]) & set(out["valid"][0])
    assert not overlap, f"{len(overlap)} identities appear in both splits"

    os.makedirs(os.path.dirname(os.path.abspath(args.out_prefix)), exist_ok=True)
    for split, (ids, prototypes, counts) in out.items():
        path = f"{args.out_prefix}_{split}.safetensors"
        save_table(path, ids, prototypes, counts)
        print(f"wrote {path}: {tuple(prototypes.shape)}")


if __name__ == "__main__":
    main()
