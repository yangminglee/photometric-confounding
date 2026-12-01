import os
import numpy as np
from lightning.pytorch import LightningDataModule
from torch.utils.data import DataLoader
import src.pipeline_core_modules
from datasets.scared_dataset import SCAREDRAWDataset as SCAREDDataset
from utils.utils import readlines
from src.datamodules.adaptive_baseline import load_or_compute_baseline_map
_SPLITS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'splits')

class ScaredDataModule(LightningDataModule):

    def __init__(self, data_path: str, split: str='endovis', eval_split: str='endovis', height: int=256, width: int=320, frame_ids=(0, -1, 1), num_scales: int=4, batch_size: int=8, eval_batch_size: int=1, num_workers: int=8, pin_memory: bool=True, img_ext: str='.png', splits_dir: str=None, gt_path: str=None, use_adaptive_baseline: bool=False, baseline_proxy: str='displacement', baseline_threshold: float=4.0, baseline_min_k: int=1, baseline_max_k: int=8, baseline_cache_dir: str=None, baseline_max_samples: int=None):
        super().__init__()
        self.data_path = data_path
        self.split = split
        self.eval_split = eval_split
        self.height = height
        self.width = width
        self.frame_ids = list(frame_ids)
        self.num_scales = num_scales
        self.batch_size = batch_size
        self.eval_batch_size = eval_batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.img_ext = img_ext
        self.splits_dir = splits_dir or _SPLITS_DIR
        self.use_adaptive_baseline = use_adaptive_baseline
        self.baseline_proxy = baseline_proxy
        self.baseline_threshold = baseline_threshold
        self.baseline_min_k = baseline_min_k
        self.baseline_max_k = baseline_max_k
        self.baseline_cache_dir = baseline_cache_dir
        self.baseline_max_samples = baseline_max_samples
        self.gt_path = gt_path or os.path.join(self.splits_dir, self.eval_split, 'gt_depths.npz')
        self.gt_depths = np.load(self.gt_path, fix_imports=True, encoding='latin1')['data']
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
        self._printed_counts = False

    def _filenames(self, name):
        fpath = os.path.join(self.splits_dir, self.split, '{}_files.txt'.format(name))
        return readlines(fpath)

    def _build_baseline_map(self, split_name):
        if not self.use_adaptive_baseline:
            return None
        split_path = os.path.join(self.splits_dir, self.split, '{}_files.txt'.format(split_name))
        cache_dir = self.baseline_cache_dir or os.path.join(self.splits_dir, self.split, 'baseline_cache')
        return load_or_compute_baseline_map(self.data_path, split_path, cache_dir, proxy=self.baseline_proxy, threshold=self.baseline_threshold, min_k=self.baseline_min_k, max_k=self.baseline_max_k, size=(self.width, self.height), img_ext=self.img_ext, max_samples=self.baseline_max_samples)

    def setup(self, stage=None):
        if self.train_dataset is None:
            self.train_dataset = SCAREDDataset(self.data_path, self._filenames('train'), self.height, self.width, self.frame_ids, self.num_scales, is_train=True, img_ext=self.img_ext, baseline_map=self._build_baseline_map('train'))
        if self.val_dataset is None:
            self.val_dataset = SCAREDDataset(self.data_path, self._filenames('val'), self.height, self.width, self.frame_ids, self.num_scales, is_train=False, img_ext=self.img_ext, baseline_map=self._build_baseline_map('val'))
        if self.test_dataset is None:
            self.test_dataset = SCAREDDataset(self.data_path, self._filenames('test'), self.height, self.width, [0], self.num_scales, is_train=False, img_ext=self.img_ext)
        if not self._printed_counts:
            print('Using split:\n  ', self.split)
            print('There are {:d} training items, {:d} validation items and {:d} testing items\n'.format(len(self.train_dataset), len(self.val_dataset), len(self.test_dataset)))
            self._printed_counts = True

    def train_dataloader(self):
        if self.val_dataset is not None:
            iter(DataLoader(self.val_dataset, self.batch_size, shuffle=False, num_workers=1, pin_memory=self.pin_memory, drop_last=True))
        return DataLoader(self.train_dataset, self.batch_size, shuffle=True, num_workers=self.num_workers, pin_memory=self.pin_memory, drop_last=True)

    def val_dataloader(self):
        return DataLoader(self.test_dataset, self.eval_batch_size, shuffle=False, num_workers=1, pin_memory=self.pin_memory, drop_last=False)

    def test_dataloader(self):
        return self.val_dataloader()

    def val_loss_dataloader(self):
        return DataLoader(self.val_dataset, self.batch_size, shuffle=False, num_workers=1, pin_memory=self.pin_memory, drop_last=True)
