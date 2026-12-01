import os
import sys
import torch
import torch.nn as nn
_DEFAULT_IAT_DIR = os.path.join(os.path.dirname(__file__), '_iat_repo')

def _build_iat_class(iat_dir):
    iat_dir = os.path.normpath(iat_dir)
    if not os.path.isdir(iat_dir):
        raise FileNotFoundError(f"[IATWrapper] IAT repo not found at '{iat_dir}'. Pass iat_repo_path=... (or set IAT_REPO_PATH) to the IAT_enhance directory.")
    inserted = False
    if iat_dir not in sys.path:
        sys.path.insert(0, iat_dir)
        inserted = True
    try:
        from model.IAT_main import IAT as _IAT
    finally:
        if inserted:
            sys.path.remove(iat_dir)
    return _IAT

class IATWrapper(nn.Module):

    def __init__(self, pretrained_path=None, freeze=True, device=None, iat_repo_path=None):
        super().__init__()
        iat_dir = iat_repo_path or os.environ.get('IAT_REPO_PATH') or _DEFAULT_IAT_DIR
        IAT = _build_iat_class(iat_dir)
        self.model = IAT(in_dim=3, with_global=True, type='lol')
        self.freeze = freeze
        if pretrained_path and os.path.isfile(pretrained_path):
            state = torch.load(pretrained_path, map_location='cpu' if device is None else device)
            _DEAD = torch.finfo(torch.float32).tiny
            _fresh = {k: v.clone() for k, v in self.model.state_dict().items()}
            _n = 0
            for _k in list(state):
                if state[_k].is_floating_point() and state[_k].abs().max() < _DEAD and (_fresh[_k].abs().max() >= _DEAD):
                    state[_k] = _fresh[_k]
                    _n += 1
            print(f'[IATWrapper] repaired {_n} uninitialised local_net tensors')
            self.model.load_state_dict(state)
            print(f'[IATWrapper] Loaded pretrained weights from {pretrained_path}')
        else:
            print('[IATWrapper] WARNING: no pretrained path found — using random init.')
        if freeze:
            for p in self.model.parameters():
                p.requires_grad = False
            self.model.eval()

    def forward(self, x):
        _, _, img_high = self.model(x)
        return img_high

    def train(self, mode=True):
        if self.freeze:
            return super().train(False)
        return super().train(mode)
