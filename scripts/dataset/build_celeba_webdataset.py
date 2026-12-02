#!/usr/bin/env python3
"""Convert CelebA FFHQ-aligned images to WebDataset format.

Reads FFHQ-aligned images and identity labels, writes WebDataset shards
as jpg + json({"identity": <int>}) pairs, split into train / valid by identity.

Usage:
    uv run python scripts/dataset/build_celeba_webdataset.py \
        --images-dir <CelebA>/img_celeba_ffhq \
        --identity-file <CelebA>/identity_CelebA.txt \
        --output-dir ./data/celeba/webdataset_ffhq \
        --num-train-shards 8 --num-valid-shards 2
"""

import argparse
import json
import os

import numpy as np
import webdataset as wds
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert CelebA FFHQ-aligned images to WebDataset"
    )
    parser.add_argument(
        "--images-dir",
        type=str,
        required=True,
        help="Directory containing FFHQ-aligned images",
    )
    parser.add_argument(
        "--identity-file",
        type=str,
        required=True,
        help="Path to identity_CelebA.txt",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Output directory for WebDataset shards",
    )
    parser.add_argument(
        "--num-train-shards",
        type=int,
        default=8,
        help="Number of training shards (default: 8)",
    )
    parser.add_argument(
        "--num-valid-shards",
        type=int,
        default=2,
        help="Number of validation shards (default: 2)",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.8,
        help="Train/valid split ratio (default: 0.8)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    return parser.parse_args()


def load_identities(identity_file):
    """Load filename -> identity mapping, remap to 0-indexed."""
    raw = {}
    with open(identity_file) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 2:
                raw[parts[0]] = int(parts[1])

    # Remap to 0-indexed
    unique_ids = sorted(set(raw.values()))
    id_map = {old: new for new, old in enumerate(unique_ids)}
    return {fname: id_map[oid] for fname, oid in raw.items()}, len(unique_ids)


def write_shards(samples, identities, images_dir, output_dir, prefix, num_shards):
    """Write samples to WebDataset shards."""
    total = len(samples)
    if total == 0:
        return 0

    per_shard = max(1, total // num_shards)
    written = 0

    for shard_idx in range(num_shards):
        start = shard_idx * per_shard
        end = total if shard_idx == num_shards - 1 else start + per_shard
        shard_samples = samples[start:end]

        shard_path = os.path.join(
            output_dir, f"celeba-{prefix}-{shard_idx:06d}.tar"
        )
        sink = wds.TarWriter(f"file:{shard_path}")

        for fname in tqdm(shard_samples, desc=f"{prefix} shard {shard_idx}"):
            img_path = os.path.join(images_dir, fname)
            if not os.path.exists(img_path):
                continue

            with open(img_path, "rb") as f:
                img_data = f.read()

            key = os.path.splitext(fname)[0]
            sample = {
                "__key__": key,
                "jpg": img_data,
                "json": json.dumps({"identity": identities[fname]}),
            }
            sink.write(sample)
            written += 1

        sink.close()
        print(f"  {prefix} shard {shard_idx}: {len(shard_samples)} samples")

    print(f"Created {num_shards} {prefix} shards ({written} samples)")
    return written


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    # Load identities
    identities, num_identities = load_identities(args.identity_file)
    print(f"Loaded {len(identities)} identity labels ({num_identities} unique)")

    # Collect available images
    image_files = sorted(
        f
        for f in os.listdir(args.images_dir)
        if f.endswith(".jpg") and f in identities
    )
    print(f"Found {len(image_files)} images with identity labels")

    # Split by identity (not by image) to ensure no identity leakage
    unique_ids = sorted(set(identities[f] for f in image_files))
    rng.shuffle(unique_ids)
    split_idx = int(len(unique_ids) * args.train_ratio)
    train_ids = set(unique_ids[:split_idx])
    valid_ids = set(unique_ids[split_idx:])
    print(f"Identity split: {len(train_ids)} train ids, {len(valid_ids)} valid ids")

    train_files = [f for f in image_files if identities[f] in train_ids]
    valid_files = [f for f in image_files if identities[f] in valid_ids]
    rng.shuffle(train_files)
    rng.shuffle(valid_files)
    print(f"Split: {len(train_files)} train, {len(valid_files)} valid")

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Save identity map
    identity_map_path = os.path.join(args.output_dir, "identity_map.json")
    with open(identity_map_path, "w") as f:
        json.dump(
            {"num_identities": num_identities, "source": "celeba"},
            f,
            indent=2,
        )

    # Write shards
    print("\nWriting train shards...")
    n_train = write_shards(
        train_files, identities, args.images_dir, args.output_dir,
        "train", args.num_train_shards,
    )
    print("\nWriting valid shards...")
    n_valid = write_shards(
        valid_files, identities, args.images_dir, args.output_dir,
        "valid", args.num_valid_shards,
    )

    # Save dataset info
    info = {
        "num_train_samples": n_train,
        "num_valid_samples": n_valid,
        "num_samples": n_train + n_valid,
        "num_identities": num_identities,
    }
    info_path = os.path.join(args.output_dir, "dataset_info.json")
    with open(info_path, "w") as f:
        json.dump(info, f, indent=2)
    print(f"\n{json.dumps(info, indent=2)}")


if __name__ == "__main__":
    main()
