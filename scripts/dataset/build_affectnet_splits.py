"""Build the AffectNet splits of the paper from FFHQ-aligned images.

The image ids and expression labels of every split are listed in ``splits/affectnet/``:

    train_<K>per_class_seed<S>.csv   K images per class, K in {10, 25, 50, 100}, draws S = 0..4
    val.csv                          the validation set (all of it that could be aligned)

Each split is written as an ImageFolder of copies of the aligned images:

    <output>/train_<K>per_class_seed<S>/images_ffhq/<class>/<id>.jpg
    <output>/val_ffhq/<class>/<id>.jpg

Classes are AffectNet's eight expressions; the experiments use classes 0-6 (AffectNet-7)
and ignore 7 (contempt). Align the images first with scripts/dataset/align_ffhq.py:

    uv run python scripts/dataset/align_ffhq.py --input-dir <AffectNet>/train_set/images \
        --output-dir <AffectNet>/train_set/images_ffhq
    uv run python scripts/dataset/align_ffhq.py --input-dir <AffectNet>/val_set/images \
        --output-dir <AffectNet>/val_set/images_ffhq
    uv run python scripts/dataset/build_affectnet_splits.py \
        --train-images <AffectNet>/train_set/images_ffhq --val-images <AffectNet>/val_set/images_ffhq
"""

import argparse
import csv
import glob
import os
import shutil


def build(list_path, images_dir, out_dir):
    """Copy the images of one split list; returns (copied, missing ids)."""
    with open(list_path) as f:
        rows = list(csv.DictReader(f))
    copied, missing = 0, []
    for r in rows:
        src = os.path.join(images_dir, f"{r['image_id']}.jpg")
        if not os.path.exists(src):
            missing.append(r["image_id"])
            continue
        dst_dir = os.path.join(out_dir, r["expression"])
        os.makedirs(dst_dir, exist_ok=True)
        shutil.copy2(src, os.path.join(dst_dir, f"{r['image_id']}.jpg"))
        copied += 1
    return copied, missing


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-images", required=True, help="aligned AffectNet train_set images")
    ap.add_argument("--val-images", required=True, help="aligned AffectNet val_set images")
    ap.add_argument("--splits-dir", default="./splits/affectnet")
    ap.add_argument("--output", default="./data/affectnet")
    args = ap.parse_args()

    jobs = [(p, args.train_images, os.path.join(args.output, os.path.splitext(os.path.basename(p))[0], "images_ffhq"))
            for p in sorted(glob.glob(os.path.join(args.splits_dir, "train_*.csv")))]
    jobs.append((os.path.join(args.splits_dir, "val.csv"), args.val_images, os.path.join(args.output, "val_ffhq")))
    for list_path, images_dir, out_dir in jobs:
        if os.path.isdir(out_dir):
            print(f"exists, skipped: {out_dir}")
            continue
        copied, missing = build(list_path, images_dir, out_dir)
        note = f", {len(missing)} missing (e.g. {missing[:3]})" if missing else ""
        print(f"{out_dir}: {copied} images{note}")


if __name__ == "__main__":
    main()
