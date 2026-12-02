"""Draw Fig. 5 of the ACCV 2026 Workshop paper from identity_preservation.py's json.

The self-anchored row is left out: it wears the residual donor's identity by construction
and sits at the floor for every alpha. At alpha = 0 the two baselines return the anchor
photograph itself, which is the ceiling of this test rather than a property of a method.

    uv run python scripts/analysis/plot_identity_preservation.py ./output/identity_arcface.json
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# name in the json -> (legend, colour, line style, marker)
CURVES = {
    "pooled": ("IALS (ours)", "#1f6fb4", "-", "o"),
    "wplus": ("W+ interpolation", "#4c9a4c", "--", None),
    "pixel": ("Pixel blending", "#8a8a8a", ":", None),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("json", help="written by scripts/analysis/identity_preservation.py")
    ap.add_argument("--out", default=None, help="output stem (default: identity_success beside the json)")
    ap.add_argument("--figsize", default="4.6,1.05", help="inches; the size used in the paper")
    args = ap.parse_args()

    d = json.load(open(args.json))
    alphas, methods = d["alphas"], d["methods"]
    out = args.out or os.path.join(os.path.dirname(args.json) or ".", "identity_success")

    w, h = (float(v) for v in args.figsize.split(","))
    fig, ax = plt.subplots(figsize=(w, h))
    for key, (label, colour, style, marker) in CURVES.items():
        ax.plot(alphas, [r["success"] for r in methods[key]], style, color=colour,
                marker=marker, ms=2.4, lw=1.2, label=label)
    ax.legend(fontsize=6.8, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False,
              handlelength=1.6, labelspacing=0.45, borderaxespad=0)
    ax.set_xlabel(r"mixing coefficient $\alpha$", fontsize=7.5, labelpad=1)
    ax.set_ylabel("closer to\nthe anchor", fontsize=7.5, labelpad=2)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.03, 1.06)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.tick_params(labelsize=6.5, length=2, pad=1)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout(pad=0.1)
    fig.savefig(out + ".pdf", bbox_inches="tight", pad_inches=0.01)
    fig.savefig(out + ".png", dpi=220, bbox_inches="tight", pad_inches=0.01)

    p = methods["pooled"]
    best = max(p, key=lambda r: r["success"])
    print(f"estimator {d['estimator']}, n={d['n']}, recognizer={d['fr']}")
    print(f"  IALS   alpha=0 {p[0]['success']:.3f}  peak {best['success']:.3f} at alpha={best['alpha']}  "
          f"alpha=1 {p[-1]['success']:.3f}")
    for key in ("wplus", "pixel"):
        print(f"  {key:6s} alpha=0 {methods[key][0]['success']:.3f}  alpha=1 {methods[key][-1]['success']:.3f}")
    print(f"  tau@1%FAR {d['tau']:.3f}  genuine {d['genuine']:.3f}  "
          f"inversion {d['ref_recon']:.3f}  prototype {d['ref_proto']:.3f}")
    print(f"wrote {out}.pdf")


if __name__ == "__main__":
    main()
