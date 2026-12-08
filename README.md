# IALS: Identity-Anchored Latent Synthesis

Official code for **"Identity-Anchored Latent Synthesis for Few-Shot Facial Attribute Estimation"**
(ACCV 2026, International Workshop on Learning from Small Data in Computer Vision, SmallData-CV 2026).

Ken Yoshizoe, Masayuki Tanaka

[Paper](https://openaccess.thecvf.com/content/ACCV2026W/SmallData-CV/html/Yoshizoe_Identity-Anchored_Latent_Synthesis_for_Few-Shot_Facial_Attribute_Estimation_ACCVW_2026_paper.html) | [PDF](https://openaccess.thecvf.com/content/ACCV2026W/SmallData-CV/papers/Yoshizoe_Identity-Anchored_Latent_Synthesis_for_Few-Shot_Facial_Attribute_Estimation_ACCVW_2026_paper.pdf) | [Supplementary](https://openaccess.thecvf.com/content/ACCV2026W/SmallData-CV/supplemental/Yoshizoe_Identity-Anchored_Latent_Synthesis_ACCVW_2026_supplemental.pdf) | [Project Page](https://www.vip.sc.eng.isct.ac.jp/proj/ffe/) | [Weights (Hugging Face)](https://huggingface.co/visionimageprocessing/IALS)

![IALS overview](assets/overview.jpg)

IALS synthesizes training images by recomposing latents: the identity prototype of an anchor image is combined with
the attribute residuals of two images that share a label, and the result is decoded with StyleGAN2.

## Setup

Tested on Linux x86_64 with NVIDIA GPUs. Packages are managed with [uv](https://docs.astral.sh/uv/).
The lock file pins PyTorch 2.7 built for CUDA 12.8 and resolves only on x86_64 Linux.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # if uv is not installed
uv sync
```

The StyleGAN2 CUDA ops (`fused`, `upfirdn2d`) are compiled with nvcc the first time they are imported.
This needs nvcc for the same CUDA version as torch (12.8) and `ninja`, which is installed into the venv
(put `.venv/bin` on `PATH`). If the ops cannot be built, a pure PyTorch fallback is used instead. It is
about 2.8× slower and uses about twice the memory. Set `IALS_STYLEGAN2_OP` to `auto` (default), `cuda`,
or `native` to choose.

The compiled ops are cached in `TORCH_EXTENSIONS_DIR` (default `~/.cache/torch_extensions`). Other
repositories that build extensions with the same names against a different torch can leave a stale `.so`
there, so a separate directory is safer.

## Pretrained models

All weights are downloaded into `./models/` by one script (run from the repository root after `uv sync`):

```bash
sh scripts/download_models.sh
```

**Our files**, hosted at [visionimageprocessing/IALS](https://huggingface.co/visionimageprocessing/IALS):

| File | Contents |
| --- | --- |
| `identity_prototype_estimator.safetensors` | The estimator used in the paper (`psp_prototype_estimation_full`, best epoch by `valid/loss`) |
| `celeba_ffhq_identity_centroids_psp_{train,valid}.safetensors` | Mean pSp latent of each CelebA identity, the target of L_PROTO ([`compute_celeba_identity_prototypes.py`](scripts/dataset/compute_celeba_identity_prototypes.py)) |
| `celeba_adaface_prototypes_{train,valid}.safetensors` | AdaFace class kernels for L_ID / L_ID-S ([`compute_celeba_adaface_prototypes.py`](scripts/dataset/compute_celeba_adaface_prototypes.py)) |

The last four files are needed only to retrain the estimator.

**Third-party weights**:

| File | Used for | Source |
| --- | --- | --- |
| `psp_ffhq_encode.pt` | pSp encoder and the StyleGAN2-FFHQ generator | [pixel2style2pixel](https://github.com/eladrich/pixel2style2pixel) |
| `adaface/cvlface_adaface_ir50_webface4m.safetensors` | Backbone of the few-shot classifier | [minchul/cvlface_adaface_ir50_webface4m](https://huggingface.co/minchul/cvlface_adaface_ir50_webface4m) |
| `adaface/cvlface_adaface_ir101_webface12m.safetensors` | L_ID / L_ID-S and the identity evaluation | [minchul/cvlface_adaface_ir101_webface12m](https://huggingface.co/minchul/cvlface_adaface_ir101_webface12m) |
| `au/face_multitask_v28.safetensors` | AU encoder for L_AU-S (ME-GraphAU) | [py-feat/face_multitask_v2](https://huggingface.co/py-feat/face_multitask_v2) |
| `sfd/s3fd-619a316812.pth`, 2D-FAN | Face alignment | [face-alignment](https://github.com/1adrianb/face-alignment) |
| `~/.insightface/models/antelopev2/` | ArcFace for the identity evaluation (non-commercial) | [insightface](https://github.com/deepinsight/insightface) |

## Datasets

Configs read data from `./data/`. Obtain the original datasets from their providers and follow their terms of use.

| Dataset | Used for |
| --- | --- |
| [AffectNet](https://mohammadmahoor.com/pages/databases/affectnet/) | Few-shot expression recognition (AffectNet-7) |
| [CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) (`img_celeba` and `identity_CelebA.txt`) | Training the estimator, identity evaluation |

### 1. Face alignment

Every image is aligned to 256 px in the FFHQ way: S3FD detection, 68 landmarks from 2D-FAN, and the
FFHQ crop. When an image contains several faces, the largest one is used. Images with no confident
detection are skipped and listed in `<output-dir>/skipped.txt`. The code in
[`src/ials/alignment/`](src/ials/alignment/) is taken from
[FFHQFaceAlignment](https://github.com/chi0tzp/FFHQFaceAlignment) (default reflect padding), and the
paper's data were made with it.

```bash
uv run python scripts/dataset/align_ffhq.py --input-dir <AffectNet>/train_set/images --output-dir <AffectNet>/train_set/images_ffhq
uv run python scripts/dataset/align_ffhq.py --input-dir <AffectNet>/val_set/images --output-dir <AffectNet>/val_set/images_ffhq
uv run python scripts/dataset/align_ffhq.py --input-dir <CelebA>/img_celeba --output-dir <CelebA>/img_celeba_ffhq
```

### 2. AffectNet splits

The image IDs and labels of the paper's splits are listed in [`splits/affectnet/`](splits/affectnet/):
K = 10, 25, 50, and 100 images per class with five draws each, plus the validation set. The following
script copies the aligned images into these splits:

```bash
uv run python scripts/dataset/build_affectnet_splits.py \
    --train-images <AffectNet>/train_set/images_ffhq --val-images <AffectNet>/val_set/images_ffhq
```

This creates `data/affectnet/train_<K>per_class_seed<S>/images_ffhq/<class>/` and
`data/affectnet/val_ffhq/<class>/`. The experiments use classes 0–6 (AffectNet-7) and ignore class 7 (contempt).

### 3. CelebA

CelebA is split by identity into 8,141 training and 2,036 held-out identities and written as a WebDataset:

```bash
uv run python scripts/dataset/build_celeba_webdataset.py \
    --images-dir <CelebA>/img_celeba_ffhq --identity-file <CelebA>/identity_CelebA.txt \
    --output-dir ./data/celeba/webdataset_ffhq
```

## Reproducing the paper

All training runs go through `main.py` with Hydra:

```bash
uv run python main.py --config-name <CONFIG_NAME> [overrides...]
```

Logs and metrics are written to `./logs/<project_name>/<run_id>/`. They are saved as CSV by default.
To log to Weights & Biases as well, add `'trainer.logger=[csv,wandb]'`.

### Table 1: few-shot AffectNet-7

One run trains on one split. Set `datamodule.shots` (10, 25, 50, or 100) and `datamodule.split_seed`
(0–4). The paper reports `valid/best_accuracy` (the maximum over 30 epochs), averaged over the five splits.

```bash
uv run python main.py --config-name affectnet_fewshot_ials datamodule.shots=10 datamodule.split_seed=0
```

| Method | Config |
| --- | --- |
| Baseline (no DA) | `affectnet_fewshot_none` |
| Color Jitter | `affectnet_fewshot_colorjitter` |
| Random Erasing | `affectnet_fewshot_erasing` |
| RandAugment | `affectnet_fewshot_randaugment` |
| Mixup | `affectnet_fewshot_mixup` |
| CutMix | `affectnet_fewshot_cutmix` |
| MixAugment | `affectnet_fewshot_mixaugment` |
| Style-mix | `affectnet_fewshot_stylemix` |
| **IALS (ours)** | `affectnet_fewshot_ials` |

### Table 3: ablations (K = 10)

| Row | How to run |
| --- | --- |
| Estimator trained with L_PROTO + L_ID | Train an estimator with `psp_prototype_estimation_proto_id`, then run `affectnet_fewshot_ials model.identity_prototype_ckpt_path=<its checkpoint>` |
| Estimator trained with L_PROTO | Same, with `psp_prototype_estimation_proto` |
| Self-anchored synthesis | `affectnet_fewshot_self_anchored` |
| α fixed to 0 | `affectnet_fewshot_ials_alpha0` |
| W+ interpolation | `affectnet_fewshot_latent_interp` |

### Training the identity prototype estimator (Sec. 3.2)

```bash
uv run python main.py --config-name psp_prototype_estimation_full
```

The paper's run used 2 GPUs (DDP) with a batch size of 16 per GPU for 24 epochs. The checkpoint with the
lowest `valid/loss` is used downstream. `model.identity_prototype_ckpt_path` accepts either the Lightning
checkpoint or a `.safetensors` file.

### Identity preservation (Sec. 4.4, Fig. 5)

```bash
uv run python scripts/analysis/identity_preservation.py --fr arcface \
    --wds-dir ./data/celeba/webdataset_ffhq --out-json ./output/identity_arcface.json
uv run python scripts/analysis/plot_identity_preservation.py ./output/identity_arcface.json
```

## License

The code and the files we release on Hugging Face are licensed under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (see [LICENSE](LICENSE)), for
non-commercial use only.

This repository also includes code from other projects, which remains under its original license:

| Code | Origin | License |
| --- | --- | --- |
| `src/ials/backbone/psp/` | [pixel2style2pixel](https://github.com/eladrich/pixel2style2pixel), [InsightFace_Pytorch](https://github.com/TreB1eN/InsightFace_Pytorch) | MIT |
| `src/ials/backbone/stylegan2/model.py`, `op/*.py` | [rosinality/stylegan2-pytorch](https://github.com/rosinality/stylegan2-pytorch) | MIT |
| `src/ials/backbone/stylegan2/op/*.cpp`, `*.cu` | [NVlabs/stylegan2](https://github.com/NVlabs/stylegan2) | NVIDIA Source Code License-NC (non-commercial) |
| `src/ials/backbone/iresnet_adaface.py` | [AdaFace](https://github.com/mk-minchul/AdaFace) | MIT |
| `src/ials/alignment/sfd/`, `fan_model/`, `landmarks.py` | [face-alignment](https://github.com/1adrianb/face-alignment) via [FFHQFaceAlignment](https://github.com/chi0tzp/FFHQFaceAlignment) | BSD-3-Clause |
| `src/ials/alignment/ffhq.py` | [ffhq-dataset](https://github.com/NVlabs/ffhq-dataset) via [FFHQFaceAlignment](https://github.com/chi0tzp/FFHQFaceAlignment) | CC BY-NC-SA 4.0 |

Pretrained weights and datasets are subject to the terms of their providers. In particular, the
insightface antelopev2 models are for non-commercial research only.

## Acknowledgements

This paper is based on results obtained from the BRIDGE Program (R7-H05), implemented by the Cabinet Office,
Government of Japan. This study was carried out using the TSUBAME4.0 supercomputer at Institute of Science Tokyo.

This code builds on the following projects. We thank their authors for making them available.

- [pixel2style2pixel](https://github.com/eladrich/pixel2style2pixel) for the pSp encoder and its pretrained FFHQ model
- [rosinality/stylegan2-pytorch](https://github.com/rosinality/stylegan2-pytorch) and [NVlabs/stylegan2](https://github.com/NVlabs/stylegan2) for StyleGAN2
- [AdaFace](https://github.com/mk-minchul/AdaFace) and [CVLface](https://github.com/mk-minchul/CVLface) for the face recognition backbones and their weights
- [Py-Feat](https://github.com/cosanlab/py-feat) for the ME-GraphAU action unit model
- [insightface](https://github.com/deepinsight/insightface) for the ArcFace model used in the evaluation
- [face-alignment](https://github.com/1adrianb/face-alignment), [FFHQFaceAlignment](https://github.com/chi0tzp/FFHQFaceAlignment), and [ffhq-dataset](https://github.com/NVlabs/ffhq-dataset) for the face alignment
- [CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) and [AffectNet](https://mohammadmahoor.com/pages/databases/affectnet/) for the datasets

## Citation

```bibtex
@InProceedings{Yoshizoe_2026_ACCV,
    author    = {Yoshizoe, Ken and Tanaka, Masayuki},
    title     = {Identity-Anchored Latent Synthesis for Few-Shot Facial Attribute Estimation},
    booktitle = {Proceedings of the Asian Conference on Computer Vision (ACCV) Workshops},
    month     = {December},
    year      = {2026},
    pages     = {538-548}
}
```
