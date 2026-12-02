"""Identity preservation of the synthesized faces (ACCV 2026 Workshop, Sec. 4.4, Fig. 5).

Whose identity does an IALS image carry: the anchor's, or that of the two images whose
residuals it interpolates? For N identities of the CelebA *valid* split, which the
estimator never saw, two photos are held each: the first is the input of the synthesis,
the second is kept for scoring, so a synthesis that merely reproduces its input earns
nothing. Triples (a, i, j) are three distinct people, and for every alpha we decode

    pooled   w_tilde_a + (1 - alpha) dw_i + alpha dw_j     IALS
    self     w_tilde_i + (1 - alpha) dw_i + alpha dw_j     self-anchored
    wplus    (1 - alpha) psi(x_a) + alpha psi(x_i)         W+ interpolation
    pixel    (1 - alpha) x_a + alpha x_i                   pixel blending

Every row is asked to keep the same face, the anchor a, so the competitors are the same
people throughout. A frozen recognizer scores each synthesized face against the held-out
photos of a, i and j; "success" is the fraction closer to a than to both i and j, and
"verify" the fraction above the 1% FAR threshold of the real impostor pairs.

The paper scores with ArcFace R100 (Glint360K, ``--fr arcface``), which shares neither its
loss nor its training data with the AdaFace IR101 that L_ID-S optimizes (``--fr adaface``).

    uv run python scripts/analysis/identity_preservation.py --fr arcface \
        --wds-dir ./data/celeba/webdataset_ffhq --out-json ./output/identity_arcface.json
"""

import argparse
import glob
import json
import os
from collections import defaultdict

import torch
import torch.nn.functional as F
import webdataset as wds
from torchvision import transforms

from ials.backbone.iresnet_adaface import build_model
from ials.backbone.stylegan2 import load_decoder
from ials.da.fewshot_synthesis import decompose

dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_grad_enabled(False)


def crop(img, pool):
    if img.shape[2] != 256:
        img = F.interpolate(img, 256, mode="bilinear", align_corners=False)
    return pool(img[:, :, 35:223, 32:220])


def build_recognizer(name, adaface_path, pool):
    """embed(img [B, 3, 256, 256] in [-1, 1]) -> L2-normalized [B, 512]"""
    if name == "adaface":
        fr = build_model("ir_101", adaface_path, input_size=112).eval().to(dev)
        return lambda img: F.normalize(fr(crop(img, pool)), dim=1)

    import onnxruntime as ort
    from insightface.utils import storage

    d = storage.ensure_available("models", "antelopev2", root=os.path.expanduser("~/.insightface"))
    # the antelopev2 zip extracts into a nested antelopev2/antelopev2/ directory
    hits = glob.glob(os.path.join(d, "**", "glintr100.onnx"), recursive=True)
    if not hits:
        raise SystemExit(f"glintr100.onnx not found under {d}")
    so = ort.SessionOptions()
    so.enable_cpu_mem_arena = False
    sess = ort.InferenceSession(hits[0], sess_options=so,
                                providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    print(f"arcface: {hits[0]} ({sess.get_providers()[0]})", flush=True)

    def embed(img):
        # insightface's get_feat() hands the network a BGR image with swapRB, so the
        # network itself consumes RGB in [-1, 1], which is what crop() produces
        e = sess.run(None, {iname: crop(img, pool).cpu().numpy().astype("float32")})[0]
        return F.normalize(torch.from_numpy(e).to(dev), dim=1)

    return embed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--estimator", default="./models/identity_prototype_estimator.safetensors")
    ap.add_argument("--psp-encoder", default="./models/psp_ffhq_encode.pt")
    ap.add_argument("--decoder", default="./models/psp_ffhq_encode.pt")
    ap.add_argument("--adaface", default="./models/adaface/cvlface_adaface_ir101_webface12m.safetensors")
    ap.add_argument("--wds-dir", required=True, help="CelebA WebDataset (*valid*.tar is read)")
    ap.add_argument("--n", type=int, default=256, help="identities, two photos each")
    ap.add_argument("--alphas", type=float, nargs="+",
                    default=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ap.add_argument("--fr", default="arcface", choices=["arcface", "adaface"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-json", default="./output/identity_preservation.json")
    args = ap.parse_args()

    pool = torch.nn.AdaptiveAvgPool2d((112, 112)).to(dev)
    norm = transforms.Normalize([0.5] * 3, [0.5] * 3)
    ds = (wds.WebDataset(sorted(glob.glob(os.path.join(os.path.expanduser(args.wds_dir), "*valid*.tar"))),
                         shardshuffle=False, empty_check=False)
          .decode("torch").map_dict(jpg=norm)
          .map(lambda s: (s["jpg"], int(s["json"]["identity"]))))
    by, complete = defaultdict(list), 0
    for jpg, i in ds:
        if len(by[i]) < 2:
            by[i].append(jpg)
            if len(by[i]) == 2:
                complete += 1
                if complete >= args.n:
                    break
    ids = [i for i in by if len(by[i]) == 2][:args.n]
    imgA = torch.stack([by[i][0] for i in ids]).to(dev)
    imgB = torch.stack([by[i][1] for i in ids]).to(dev)
    n = len(ids)
    print(f"N identities = {n}", flush=True)

    # triples of three distinct people: a = k, i = perm_i[k], j = perm_j[k]
    g = torch.Generator().manual_seed(args.seed)
    perm_i = (torch.arange(n) + 1 + torch.randperm(n, generator=g) % (n - 2)) % n
    perm_j = (perm_i + 1 + torch.randperm(n, generator=g) % (n - 2)) % n
    for _ in range(2):
        clash = (perm_j == torch.arange(n)) | (perm_j == perm_i)
        perm_j[clash] = (perm_j[clash] + 1) % n
    assert not bool(((perm_i == torch.arange(n)) | (perm_j == torch.arange(n)) | (perm_i == perm_j)).any())
    pi, pj = perm_i.to(dev), perm_j.to(dev)

    G, lat = load_decoder(args.decoder)
    G, lat = G.eval().to(dev), lat.to(dev)
    embed = build_recognizer(args.fr, args.adaface, pool)

    def femb(x, bs=32):
        return torch.cat([embed(x[k:k + bs]) for k in range(0, x.size(0), bs)])

    def decode_emb(w, bs=8):
        outs = []
        for k in range(0, w.size(0), bs):
            img, _ = G([w[k:k + bs] + lat], input_is_latent=True, randomize_noise=False)
            outs.append(embed(F.interpolate(img, 256, mode="bilinear", align_corners=False).clamp(-1, 1)))
        return torch.cat(outs)

    embA, embB = femb(imgA), femb(imgB)
    S = embA @ embB.t()
    tau = torch.quantile(S[~torch.eye(n, dtype=torch.bool, device=dev)], 0.99).item()
    genuine = S.diag().mean().item()
    print(f"tau at 1% FAR = {tau:.3f}   genuine (two real photos) = {genuine:.3f}", flush=True)

    proto, resid = decompose(imgA, args.psp_encoder, args.estimator, dev)
    w = proto + resid

    # reference levels: what the inversion round trip keeps, and what the prototype alone keeps
    ref_recon = (decode_emb(w) * embB).sum(1).mean().item()
    ref_proto = (decode_emb(proto) * embB).sum(1).mean().item()
    print(f"reference: inversion round trip {ref_recon:.3f}   prototype alone {ref_proto:.3f}", flush=True)

    out = {"n": n, "tau": tau, "genuine": genuine, "alphas": args.alphas, "ref_recon": ref_recon,
           "ref_proto": ref_proto, "fr": args.fr, "estimator": os.path.basename(args.estimator), "methods": {}}
    for method in ("pooled", "self", "wplus", "pixel"):
        rows = []
        for a in args.alphas:
            if method == "pixel":
                emb = femb((1 - a) * imgA + a * imgA[pi])
            else:
                if method == "pooled":
                    ww = proto + (1 - a) * resid[pi] + a * resid[pj]
                elif method == "self":
                    ww = proto[pi] + (1 - a) * resid[pi] + a * resid[pj]
                else:
                    ww = (1 - a) * w + a * w[pi]
                emb = decode_emb(ww)
            cos_a, cos_i, cos_j = (emb * embB).sum(1), (emb * embB[pi]).sum(1), (emb * embB[pj]).sum(1)
            nearest = torch.stack([cos_a, cos_i, cos_j]).argmax(0)
            rows.append({"alpha": a,
                         "nearest_a": (nearest == 0).float().mean().item(),
                         "nearest_i": (nearest == 1).float().mean().item(),
                         "nearest_j": (nearest == 2).float().mean().item(),
                         "cos_anchor": cos_a.mean().item(), "cos_i": cos_i.mean().item(),
                         "cos_j": cos_j.mean().item(),
                         "success": (cos_a > torch.maximum(cos_i, cos_j)).float().mean().item(),
                         "verify": (cos_a > tau).float().mean().item()})
            r = rows[-1]
            print(f"{method:7s} a={a:4.2f}  anchor {r['cos_anchor']:.3f}  i {r['cos_i']:.3f}  "
                  f"j {r['cos_j']:.3f}  success {r['success']:.3f}  verify {r['verify']:.3f}", flush=True)
        out["methods"][method] = rows

    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", args.out_json)


if __name__ == "__main__":
    main()
