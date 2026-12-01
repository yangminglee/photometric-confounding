import os
import torch
from omegaconf import DictConfig, open_dict

def configure_hardware(cfg: DictConfig) -> None:
    with open_dict(cfg):
        if torch.cuda.is_available():
            cfg.trainer.accelerator = 'cuda'
            cfg.datamodule.num_workers = min(8, os.cpu_count() or 1)
            cfg.datamodule.pin_memory = True
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
        elif torch.backends.mps.is_available():
            cfg.trainer.accelerator = 'mps'
            cfg.datamodule.num_workers = min(8, os.cpu_count() or 1)
            cfg.datamodule.pin_memory = False
        else:
            cfg.trainer.accelerator = 'cpu'
            cfg.datamodule.num_workers = 0
            cfg.datamodule.pin_memory = False
