import lightning.pytorch as pl
import hydra
from omegaconf import OmegaConf, DictConfig, ListConfig
import os
import torch
import time
import wandb

@hydra.main(config_path="./config", config_name="affectnet_fewshot_none", version_base=None)
def main(config: DictConfig):
    if 'seed' in config:
        pl.seed_everything(config.seed, workers=True)  # random, numpy, torch
        # additional seed settings
        os.environ['PYTHONHASHSEED'] = str(config.seed)
        torch.cuda.manual_seed(config.seed)
        torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision(config.trainer.float32_matmul_precision if 'float32_matmul_precision' in config.trainer else 'high')

    # Determine run_id and log directory
    run_id = None
    if 'wandb' in config.trainer.logger:
        if 'run_id' in config and config.run_id:
            run_id = config.run_id
        else:
            run_id = wandb.util.generate_id()
    else:
        run_id = config.run_id if 'run_id' in config else time.strftime('%Y%m%d%H%M%S')

    # set run_id in config for logging
    config_dict = OmegaConf.to_container(config, resolve=True)
    config_dict['run_id'] = run_id
    config = OmegaConf.create(config_dict)

    log_dir = os.path.join('./logs', config.project_name, run_id)
    os.makedirs(log_dir, exist_ok=True)
    print(f"Log directory: {log_dir}")

    loggers = []
    for logger_name in config.trainer.logger:
        if logger_name == 'wandb':
            wandb_logger = pl.loggers.WandbLogger(
                save_dir=log_dir,
                project=config.project_name,
                name=config.run_name,
                id=run_id,
                group=str(config.group_id) if 'group_id' in config else None,
                config=OmegaConf.to_container(config, resolve=True)
            )
            loggers.append(wandb_logger)
        elif logger_name == 'csv':
            loggers.append(pl.loggers.CSVLogger(
                save_dir=log_dir,
                name='' # Save directly to log_dir
            ))
        else:
            raise ValueError('Invalid logger name')

    callbacks = []
    for callback in config.trainer.callbacks:
        if callback['_target_'] == 'lightning.pytorch.callbacks.ModelCheckpoint':
            # Force ModelCheckpoint to save in log_dir
            callbacks.append(hydra.utils.instantiate(callback, dirpath=os.path.join(log_dir, 'checkpoints')))
        else:
            callbacks.append(hydra.utils.instantiate(callback))

    trainer = pl.Trainer(strategy=getattr(config.trainer, 'strategy', "auto"),
                         precision=config.trainer.precision if 'precision' in config.trainer else 'bf16-mixed',
                         logger=loggers,
                         callbacks=callbacks,
                         max_epochs=config.trainer.max_epochs if 'max_epochs' in config.trainer else -1,
                         min_epochs=config.trainer.min_epochs if 'min_epochs' in config.trainer else None,
                         max_steps=config.trainer.max_steps if 'max_steps' in config.trainer else -1,
                         min_steps=config.trainer.min_steps if 'min_steps' in config.trainer else None,
                         check_val_every_n_epoch=config.trainer.check_val_every_n_epoch if 'check_val_every_n_epoch' in config.trainer else 1,
                         val_check_interval=config.trainer.val_check_interval if 'val_check_interval' in config.trainer else 1.0,
                         num_sanity_val_steps=config.trainer.num_sanity_val_steps if 'num_sanity_val_steps' in config.trainer else 2,
                         gradient_clip_val=config.trainer.gradient_clip_val if 'gradient_clip_val' in config.trainer else None,
                         gradient_clip_algorithm=config.trainer.gradient_clip_algorithm if 'gradient_clip_algorithm' in config.trainer else 'norm',
                         log_every_n_steps=config.trainer.log_every_n_steps if 'log_every_n_steps' in config.trainer else 50,
                         default_root_dir=log_dir,
                         deterministic=config.trainer.deterministic if 'deterministic' in config.trainer else True,
                         use_distributed_sampler=config.trainer.use_distributed_sampler if 'use_distributed_sampler' in config.trainer else True,
                         enable_checkpointing=config.trainer.enable_checkpointing if 'enable_checkpointing' in config.trainer else True)

    datamodule = None
    if 'datamodule' in config:
        datamodule = hydra.utils.instantiate(config.datamodule, _recursive_=False)

    modes = []
    if type(config.mode) == str:
        modes = [config.mode]
    elif type(config.mode) == ListConfig:
        modes = config.mode
    else:
        raise ValueError('Invalid mode type')

    # Save config to log directory
    config_path = os.path.join(log_dir, 'config.yaml')
    with open(config_path, 'w') as f:
        OmegaConf.save(config, f)

    if 'train' in modes:
        trainer.fit(
            model=hydra.utils.instantiate(config.model, _recursive_=False),
            datamodule=datamodule,
            ckpt_path=config.ckpt_path if 'ckpt_path' in config and config.ckpt_path else None)
        if 'test' in modes:
            # Use the best checkpoint if ModelCheckpoint produced one; otherwise
            # fall back to the in-memory model at the end of training.
            test_ckpt = None
            cb = getattr(trainer, 'checkpoint_callback', None)
            if cb is not None and getattr(cb, 'best_model_path', ''):
                test_ckpt = 'best'
            trainer.test(model=None, datamodule=datamodule, ckpt_path=test_ckpt, verbose=True)
    elif 'test' in modes:
        trainer.test(model=hydra.utils.instantiate(config.model, _recursive_=False), datamodule=datamodule,
                     ckpt_path=config.ckpt_path if 'ckpt_path' in config and config.ckpt_path else None, verbose=True)

    if 'export' in modes:
        model = hydra.utils.instantiate(config.model, _recursive_=False)
        if 'ckpt_path' in config and config.ckpt_path:
            state = torch.load(config.ckpt_path, map_location='cpu', weights_only=False)
            if 'state_dict' in state:
                model.load_state_dict(state['state_dict'])
            else:
                model.load_state_dict(state)
        backbone = model.model if hasattr(model, 'model') else model
        if hasattr(backbone, 'net'):
            backbone = backbone.net
        torch.save(backbone.state_dict(), config.export_path)
        print(f'Backbone exported to {config.export_path}')


if __name__ == '__main__':
    main()
