import os
import torch
from lightning.pytorch.callbacks import Callback

class PerModelCheckpoint(Callback):

    def __init__(self, dirpath, save_optimizer=True):
        super().__init__()
        self.dirpath = dirpath
        self.save_optimizer = save_optimizer

    def _save_group(self, trainer, pl_module, folder):
        os.makedirs(folder, exist_ok=True)
        for name, model in pl_module.models.items():
            to_save = dict(model.state_dict())
            if name == 'depth_model':
                to_save['height'] = pl_module.opt.height
                to_save['width'] = pl_module.opt.width
                to_save['use_stereo'] = pl_module.opt.use_stereo
            torch.save(to_save, os.path.join(folder, '{}.pth'.format(name)))
        if self.save_optimizer and trainer.optimizers:
            opts = trainer.optimizers
            phase1 = opts[1] if len(opts) > 1 else opts[0]
            torch.save(phase1.state_dict(), os.path.join(folder, 'adam.pth'))

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.sanity_checking or getattr(trainer, 'fast_dev_run', False):
            return
        epoch = trainer.current_epoch
        self._save_group(trainer, pl_module, os.path.join(self.dirpath, 'weights_{}'.format(epoch)))
        self._save_group(trainer, pl_module, os.path.join(self.dirpath, 'weights_last'))
