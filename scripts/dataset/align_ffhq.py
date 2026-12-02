"""Align every face image of a directory the FFHQ way (256px, one face per image).

SFD finds the faces; the largest one is passed to FAN for 68 landmarks, and the FFHQ crop
is taken around them (``ials.alignment``). Images larger than 1024px are first shrunk so
that their longest side is 1024. Images where no face passes the detector's confidence are
skipped and listed in <output-dir>/skipped.txt. Images whose output already exists are not
redone, so an interrupted run can be resumed.

    uv run python scripts/dataset/align_ffhq.py \
        --input-dir ./data/affectnet/train_set/images --output-dir ./data/affectnet/train_set/images_ffhq

The SFD weights come from scripts/download_models.sh; the FAN weights are downloaded by torch
on first use.
"""

import argparse
import os
import os.path as osp

import cv2
import numpy as np
import torch
from tqdm import tqdm

from ials.alignment import LandmarksEstimation, align_crop_image, read_image_opencv

IMAGE_EXT = (".jpg", ".JPG", ".jpeg", ".png")
MAX_SIZE = 1024


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--size", type=int, default=256, help="side of the aligned image")
    ap.add_argument("--sfd", default="./models/sfd/s3fd-619a316812.pth", help="SFD face detector weights")
    args = ap.parse_args()

    input_dir = osp.abspath(osp.expanduser(args.input_dir))
    output_dir = osp.abspath(osp.expanduser(args.output_dir))
    os.makedirs(output_dir, exist_ok=True)
    skipped_file = osp.join(output_dir, "skipped.txt")
    images = sorted(osp.join(input_dir, f) for f in os.listdir(input_dir)
                    if osp.isfile(osp.join(input_dir, f)) and osp.splitext(f)[-1] in IMAGE_EXT)

    le = LandmarksEstimation(type="2D", path_to_detector=args.sfd)

    def skip(path, why):
        print(f"skipped {path}: {why}")
        with open(skipped_file, "a") as f:
            f.write(f"{path}\n")

    for path in tqdm(images, desc=f"aligning {len(images)} images"):
        out_path = osp.join(output_dir, osp.basename(path))
        if osp.exists(out_path):
            continue
        img = read_image_opencv(path).copy()
        h, w = img.shape[:2]
        if max(h, w) > MAX_SIZE:
            scale = MAX_SIZE / max(h, w)
            img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

        img_tensor = torch.tensor(np.transpose(img, (2, 0, 1))).float().cuda()
        with torch.no_grad():
            landmarks, _ = le.detect_landmarks(img_tensor.unsqueeze(0), detected_faces=None)
        lm = np.asarray(landmarks[0].detach().cpu().numpy())
        # NaN when no face passed the detector's confidence (see ials.alignment.landmarks)
        if not np.allclose(lm, np.round(lm), atol=1e-6):
            skip(path, "no face above the detector's confidence")
            continue
        try:
            aligned = align_crop_image(image=img, landmarks=lm, transform_size=args.size)
        except ValueError as e:
            skip(path, str(e))
            continue
        cv2.imwrite(out_path, cv2.cvtColor(aligned.copy(), cv2.COLOR_RGB2BGR))

    if osp.exists(skipped_file):
        with open(skipped_file) as f:
            print(f"skipped {len(f.read().splitlines())} images, listed in {skipped_file}")


if __name__ == "__main__":
    main()
