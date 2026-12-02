import os
import glob

import torch
from lightning.pytorch import LightningDataModule
from hydra.utils import instantiate
import webdataset as wds


class CelebAWDSDataModule(LightningDataModule):
    """WebDataset datamodule for FFHQ-aligned CelebA (scripts/dataset/build_celeba_webdataset.py).

    Provides (img, identity) tuples where img is FFHQ-aligned 256px.
    Train/valid are split by identity (separate shard files).
    The training shards are resampled, so that every DDP rank sees the same number of batches.
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.cfg.path = os.path.expanduser(self.cfg.path)
        train_pattern = getattr(self.cfg, "train_pattern", "*-train-*.tar")
        valid_pattern = getattr(self.cfg, "valid_pattern", "*-valid-*.tar")
        self._train_filenames = sorted(
            [
                os.path.basename(f)
                for f in glob.glob(os.path.join(self.cfg.path, train_pattern))
            ]
        )
        self._val_filenames = sorted(
            [
                os.path.basename(f)
                for f in glob.glob(os.path.join(self.cfg.path, valid_pattern))
            ]
        )
        self.num_train_samples = self.cfg.num_train_samples

    def setup(self, stage=None):
        train_shards = [f"file:{self.cfg.path}/{f}" for f in self._train_filenames]
        valid_shards = [f"file:{self.cfg.path}/{f}" for f in self._val_filenames]

        transform_train = instantiate(self.cfg.train.transforms[0])
        transform_valid = instantiate(self.cfg.valid.transforms[0])

        def extract_identity(sample):
            sample["identity"] = sample["json"]["identity"]
            return sample

        # WebDataset's shuffling is not covered by seed_everything by default, so the sample
        # order changes between runs with the same config and seed. Two places are fixed here.
        seed = int(getattr(self.cfg, "seed", 0))

        train_base = wds.WebDataset(
            train_shards,
            resampled=True,
            shardshuffle=False,
            seed=seed,
            nodesplitter=wds.split_by_node,
            empty_check=False,
        )
        # (1) With resampled=True the shards are picked by ResampledShards, which does not
        #     receive the seed given to WebDataset() (webdataset/compat.py). With the default
        #     deterministic=False it seeds itself from the PID, time_ns and os.urandom
        #     (webdataset/shardlists.py), so switch it to deterministic mode.
        shard_stage = train_base.pipeline[0]
        assert isinstance(shard_stage, wds.ResampledShards), type(shard_stage)
        shard_stage.deterministic = True
        shard_stage.seed = seed

        self.train_dataset = (
            train_base
            # (2) Without a seed, .shuffle() seeds itself from the PID and the time
            #     (_shuffle in webdataset/filters.py). detshuffle shuffles by seed + epoch, so
            #     the order still changes every epoch but is reproducible.
            .compose(wds.detshuffle(1000, seed=seed))
            .decode("torch")
            .map_dict(**{"jpg": transform_train})
            .map(extract_identity)
            .to_tuple("jpg", "identity")
        )

        self.valid_dataset = (
            wds.WebDataset(
                valid_shards,
                shardshuffle=False,
                seed=seed,
                nodesplitter=wds.split_by_node,
                empty_check=False,
            )
            .decode("torch")
            .map_dict(**{"jpg": transform_valid})
            .map(extract_identity)
            .to_tuple("jpg", "identity")
        )

    def _get_world_size(self):
        if os.environ.get("WORLD_SIZE") is not None:
            return int(os.environ["WORLD_SIZE"])
        if torch.distributed.is_initialized():
            return torch.distributed.get_world_size()
        return 1

    def train_dataloader(self):
        world_size = self._get_world_size()
        steps_per_epoch = self.num_train_samples // world_size // self.cfg.batch_size
        return (
            wds.WebLoader(
                self.train_dataset,
                batch_size=self.cfg.batch_size,
                num_workers=self.cfg.num_workers,
                persistent_workers=self.cfg.num_workers > 0,
                pin_memory=True,
                drop_last=True,
            )
            .with_epoch(steps_per_epoch)
            .with_length(steps_per_epoch, silent=True)
        )

    def val_dataloader(self):
        return wds.WebLoader(
            self.valid_dataset,
            batch_size=self.cfg.batch_size,
            num_workers=self.cfg.num_workers,
            persistent_workers=self.cfg.num_workers > 0,
            pin_memory=True,
        )

    def test_dataloader(self):
        return self.val_dataloader()
