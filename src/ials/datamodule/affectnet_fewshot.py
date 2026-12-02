"""AffectNet-7 K-shot split + the full validation set, held in memory as uint8 tensors.

Layout (``scripts/dataset/build_affectnet_splits.py``):
    <path>/train_<K>per_class_seed<S>/images_ffhq/<class>/*.jpg     FFHQ-aligned 256px
    <path>/val_ffhq/<class>/*.jpg

Training batches are not produced here: the few-shot module builds every epoch's training
set itself (real images plus that epoch's synthetic ones) and indexes into it, so the
training loader only yields step indices.
"""

import glob
import os

import torch
from lightning.pytorch import LightningDataModule
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms


def load_split(root, classes):
    """<root>/<class>/*.jpg -> ([N, 3, H, W] uint8, [N] labels)"""
    to_t = transforms.PILToTensor()
    imgs, labels = [], []
    for c in classes:
        files = sorted(glob.glob(os.path.join(root, str(c), "*")))
        assert files, f"no images in {os.path.join(root, str(c))}"
        for f in files:
            imgs.append(to_t(Image.open(f).convert("RGB")))
            labels.append(c)
    return torch.stack(imgs), torch.tensor(labels)


class AffectNetFewShotDataModule(LightningDataModule):
    def __init__(self, path, shots, split_seed, val_dir="val_ffhq", num_classes=7, val_batch_size=64):
        super().__init__()
        self.path = os.path.expanduser(path)
        self.split_seed = split_seed
        self.train_dir = f"train_{shots}per_class_seed{split_seed}/images_ffhq"
        self.val_dir = val_dir
        self.classes = list(range(num_classes))
        self.val_batch_size = val_batch_size
        self.train_x = self.train_y = self.val_x = self.val_y = None

    def setup(self, stage=None):
        if self.train_x is None:
            self.train_x, self.train_y = load_split(os.path.join(self.path, self.train_dir), self.classes)
            self.val_x, self.val_y = load_split(os.path.join(self.path, self.val_dir), self.classes)
            print(f"train {tuple(self.train_x.shape)} from {self.train_dir}, val {tuple(self.val_x.shape)}")

    def train_dataloader(self):
        # Step indices only: the module builds every epoch's training set (real plus that
        # epoch's synthetic images) in on_train_epoch_start and slices it per step.
        return DataLoader(list(range(self.trainer.lightning_module.steps_per_epoch)), batch_size=None)

    def val_dataloader(self):
        return DataLoader(TensorDataset(self.val_x, self.val_y), batch_size=self.val_batch_size, shuffle=False)
