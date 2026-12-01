import os
import sys
from datetime import datetime
import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from lightning.pytorch import seed_everything
from omegaconf import DictConfig, OmegaConf
from src.utils.hardware import configure_hardware
from src.utils.instantiators import instantiate_callbacks, instantiate_logger, instantiate_trainer

class _Tee:

    def __init__(self, stream, file):
        self._stream = stream
        self._file = file

    def write(self, data):
        self._stream.write(data)
        self._file.write(data)
        self._file.flush()

    def flush(self):
        self._stream.flush()
        self._file.flush()

    def __getattr__(self, name):
        return getattr(self._stream, name)

def _resolve_run_name(logger) -> str:
    exp = getattr(logger, 'experiment', None)
    name = getattr(exp, 'name', None)
    if name:
        return str(name)
    version = getattr(logger, 'version', None)
    if version is not None:
        base = getattr(logger, 'name', None) or 'run'
        return '{}_{}'.format(base, version)
    return datetime.now().strftime('run_%Y%m%d_%H%M%S')

def _crosslink_run_dirs(run_dir: str, hydra_dir: str, run_name: str) -> None:
    os.makedirs(run_dir, exist_ok=True)
    try:
        with open(os.path.join(hydra_dir, 'wandb_run_name.txt'), 'w') as f:
            f.write(run_name + '\n')
    except OSError:
        pass
    link = os.path.join(run_dir, 'hydra')
    try:
        if not os.path.lexists(link):
            os.symlink(os.path.abspath(hydra_dir), link)
    except OSError:
        pass

def _redirect_checkpoint_dirs(cfg: DictConfig, run_dir: str) -> None:
    OmegaConf.set_struct(cfg, False)
    for cb in cfg.callbacks.values():
        if 'dirpath' in cb and cb.dirpath is not None:
            cb.dirpath = os.path.join(run_dir, os.path.basename(str(cb.dirpath)))
    OmegaConf.set_struct(cfg, True)

@hydra.main(version_base=None, config_path='../conf', config_name='default')
def main(cfg: DictConfig) -> None:
    out_dir = HydraConfig.get().runtime.output_dir
    _console = open(os.path.join(out_dir, 'console.log'), 'a', buffering=1)
    sys.stdout = _Tee(sys.stdout, _console)
    sys.stderr = _Tee(sys.stderr, _console)
    print(f'Setting seed to {cfg.seed}')
    seed_everything(cfg.seed, workers=False)
    configure_hardware(cfg)
    logger = instantiate_logger(cfg)
    run_name = _resolve_run_name(logger)
    run_dir = os.path.join(cfg.path.logs, 'runs', run_name)
    _redirect_checkpoint_dirs(cfg, run_dir)
    _crosslink_run_dirs(run_dir, out_dir, run_name)
    print(f'Per-run artifacts -> {run_dir}  (weights/ + hydra -> {out_dir})')
    print('Instantiating datamodule...')
    datamodule = instantiate(cfg.datamodule)
    print('Instantiating model...')
    model = instantiate(cfg.model)
    model.gt_depths = datamodule.gt_depths
    callbacks = instantiate_callbacks(cfg)
    print('Instantiating trainer...')
    trainer = instantiate_trainer(cfg, logger, callbacks)
    print('Starting training...')
    trainer.fit(model=model, datamodule=datamodule)
if __name__ == '__main__':
    main()
