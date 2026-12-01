from hydra.utils import instantiate
from lightning.pytorch import Trainer
from omegaconf import DictConfig

def instantiate_logger(cfg: DictConfig):
    return instantiate(cfg.logger)

def instantiate_callbacks(cfg: DictConfig) -> list:
    return [instantiate(cb) for cb in cfg.callbacks.values()]

def instantiate_trainer(cfg: DictConfig, logger, callbacks: list) -> Trainer:
    return instantiate(cfg.trainer, logger=logger, callbacks=callbacks)
