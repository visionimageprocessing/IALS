"""Per-identity mean pSp latent of CelebA: the target of L_PROTO.

    w_bar[c] = mean over the images x of identity c of psi(x)       [18, 512]

psi is the frozen FFHQ pSp encoder; the latents are W+ residuals with respect to the
generator's latent_avg, like everything the estimator predicts. Every shard is read (train
and valid, written to separate files), so validation also has a target for each of its identities.

Reads the CelebA WebDataset shards (``scripts/dataset/build_celeba_webdataset.py``) and
keys the result by their ``json.identity``, the same numbering the training loop looks the
target up by.

Output (``ials.identity_tables``): ids [num_id], values [num_id, 18, 512], counts [num_id]

    uv run python scripts/dataset/compute_celeba_identity_prototypes.py \
        --shards ./data/celeba/webdataset_ffhq \
        --out-prefix ./models/celeba_ffhq_identity_centroids_psp
"""

import argparse
import glob
import os
from collections import defaultdict
from io import BytesIO

import torch
import webdataset as wds
from PIL import Image
from torchvision import transforms

from ials.backbone.psp.psp_encoders import pSpEncoder
from ials.identity_tables import save_table


@torch.no_grad()
def compute(shards, psi, batch_size, num_workers, device):
    tf = transforms.Compose([transforms.Resize((256, 256)), transforms.ToTensor(),
                             transforms.Normalize([0.5] * 3, [0.5] * 3)])
    dataset = (
        wds.WebDataset([f"file:{s}" for s in shards], shardshuffle=False, empty_check=False)
        .decode()  # json only; the jpg stays bytes and is decoded below
        .map_dict(jpg=lambda b: tf(Image.open(BytesIO(b)).convert("RGB")))
        .map(lambda s: (s["jpg"], s["json"]["identity"]))
    )
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, num_workers=num_workers, pin_memory=True)

    sums = defaultdict(lambda: torch.zeros(18, 512, dtype=torch.float64))
    counts = defaultdict(int)
    n = 0
    for img, ident in loader:
        w = psi(img.to(device)).cpu().to(torch.float64)
        for k, c in enumerate(ident.tolist()):
            sums[c] += w[k]
            counts[c] += 1
        n += img.size(0)
        if n % (batch_size * 200) == 0:
            print(f"  {n} images", flush=True)

    ids = sorted(sums)
    centroids = torch.stack([(sums[i] / counts[i]).to(torch.float32) for i in ids])
    c = torch.tensor([counts[i] for i in ids])
    print(f"  {n} images, {len(ids)} identities (images/id: min {int(c.min())}, max {int(c.max())}, "
          f"mean {c.float().mean():.1f})")
    return ids, centroids, c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shards", required=True, help="directory with celeba-{train,valid}-*.tar")
    ap.add_argument("--psp", default="./models/psp_ffhq_encode.pt", help="pSp checkpoint")
    ap.add_argument("--out-prefix", default="./models/celeba_ffhq_identity_centroids_psp",
                    help="writes <prefix>_train.safetensors and <prefix>_valid.safetensors")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=8)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    psi = pSpEncoder(model_path=args.psp, arch="wp").eval().to(device)

    shards_dir = os.path.expanduser(args.shards)
    out = {}
    for split in ("train", "valid"):
        shards = sorted(glob.glob(os.path.join(shards_dir, f"*-{split}-*.tar")))
        assert shards, f"no *-{split}-*.tar in {shards_dir}"
        print(f"{split}: {len(shards)} shards")
        out[split] = compute(shards, psi, args.batch_size, args.num_workers, device)

    overlap = set(out["train"][0]) & set(out["valid"][0])
    assert not overlap, f"{len(overlap)} identities appear in both splits"

    os.makedirs(os.path.dirname(os.path.abspath(args.out_prefix)), exist_ok=True)
    for split, (ids, centroids, counts) in out.items():
        path = f"{args.out_prefix}_{split}.safetensors"
        save_table(path, ids, centroids, counts)
        print(f"wrote {path}: {tuple(centroids.shape)}")

if __name__ == "__main__":
    main()
