#!/bin/sh
# Fetch every weight file into ./models/ (and insightface's antelopev2 into
# ~/.insightface/models/). Run from the repository root after `uv sync`:
#
#   sh scripts/download_models.sh
#
# Files that already exist are left alone.
set -eu
cd "$(dirname "$0")/.."
mkdir -p models/adaface models/au

fetch_hf() {  # repo, file in the repo, destination
    if [ -f "$3" ]; then echo "exists: $3"; return; fi
    tmp=$(mktemp -d)
    uv run hf download "$1" "$2" --local-dir "$tmp"
    mv "$tmp/$2" "$3"
    rm -rf "$tmp"
    echo "wrote $3"
}

# This paper's files (https://huggingface.co/visionimageprocessing/IALS)
for f in identity_prototype_estimator \
         celeba_ffhq_identity_centroids_psp_train celeba_ffhq_identity_centroids_psp_valid \
         celeba_adaface_prototypes_train celeba_adaface_prototypes_valid; do
    fetch_hf visionimageprocessing/IALS "$f.safetensors" "models/$f.safetensors"
done

# pSp encoder + StyleGAN2-FFHQ generator (https://github.com/eladrich/pixel2style2pixel)
if [ -f models/psp_ffhq_encode.pt ]; then
    echo "exists: models/psp_ffhq_encode.pt"
else
    uv run --with gdown gdown 1bMTNWkh5LArlaWSc_wa8VKyq2V42T2z0 -O models/psp_ffhq_encode.pt
fi

# SFD face detector + 2D FAN landmarks for the alignment (face-alignment, BSD-3-Clause).
# FAN goes to torch's hub cache (~/.cache/torch/hub/checkpoints/).
mkdir -p models/sfd
if [ -f models/sfd/s3fd-619a316812.pth ]; then
    echo "exists: models/sfd/s3fd-619a316812.pth"
else
    curl -fL -o models/sfd/s3fd-619a316812.pth https://www.adrianbulat.com/downloads/python-fan/s3fd-619a316812.pth
fi
uv run python -c "from torch.hub import load_state_dict_from_url as f; \
f('https://www.adrianbulat.com/downloads/python-fan/2DFAN4-11f355bf06.pth.tar')" > /dev/null

# AdaFace IR50 WebFace4M / IR101 WebFace12M, CVLface releases (RGB input)
fetch_hf minchul/cvlface_adaface_ir50_webface4m model.safetensors models/adaface/cvlface_adaface_ir50_webface4m.safetensors
fetch_hf minchul/cvlface_adaface_ir101_webface12m model.safetensors models/adaface/cvlface_adaface_ir101_webface12m.safetensors

# AU encoder for L_AU-S (ME-GraphAU v2, py-feat)
fetch_hf py-feat/face_multitask_v2 face_multitask_v28.safetensors models/au/face_multitask_v28.safetensors

# ArcFace R100 Glint360K for the identity evaluation (insightface antelopev2, non-commercial use)
uv run python -c "import os; from insightface.utils import storage; \
print(storage.ensure_available('models', 'antelopev2', root=os.path.expanduser('~/.insightface')))"
