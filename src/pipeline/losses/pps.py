import torch
import torch.nn.functional as F

def _grayscale(img):
    w = torch.tensor([0.2989, 0.587, 0.114], device=img.device, dtype=img.dtype)
    return torch.matmul(img.permute(0, 2, 3, 1), w).unsqueeze(1)

def _backproject(D, K):
    B, _, H, W = D.shape
    v, u = torch.meshgrid(torch.arange(H, device=D.device, dtype=D.dtype), torch.arange(W, device=D.device, dtype=D.dtype), indexing='ij')
    pix = torch.stack([u, v, torch.ones_like(u)], 0).reshape(3, -1)
    rays = (torch.inverse(K.float()) @ pix.float()).to(D.dtype)
    return rays.reshape(B, 3, H, W) * D

def _normals(X):
    c = X.size(1)
    sx = 0.5 * torch.tensor([[0.0, 0, 0], [-1, 0, 1], [0, 0, 0]], device=X.device, dtype=X.dtype).view(1, 1, 3, 3).repeat(c, 1, 1, 1)
    sy = 0.5 * torch.tensor([[0.0, 1, 0], [0, 0, 0], [0, -1, 0]], device=X.device, dtype=X.dtype).view(1, 1, 3, 3).repeat(c, 1, 1, 1)
    dp_du = F.conv2d(X, sx, padding=1, groups=c)
    dp_dv = F.conv2d(X, sy, padding=1, groups=c)
    return F.normalize(torch.cross(dp_du, dp_dv, dim=1), dim=1, eps=1e-08)

def pps_corr_loss(D, img, K, spec_thresh=0.98):
    X = _backproject(D, K)
    dist2 = (X * X).sum(1, keepdim=True).clamp(min=1e-08)
    L = -X / dist2.sqrt()
    N = _normals(X)
    a = -torch.log(dist2)
    a = (a - a.min()) / (a.max() - a.min() + 1e-08)
    dot = torch.clamp((L * N).sum(1, keepdim=True), -1, 1)
    pps = dot * a
    ig = _grayscale(img)
    keep = 1.0 - (ig > spec_thresh).float()
    i_f = (ig * keep).flatten(2)
    p_f = (pps * keep).flatten(2)
    i_c = i_f - i_f.mean(dim=2, keepdim=True)
    p_c = p_f - p_f.mean(dim=2, keepdim=True)
    corr = (i_c * p_c).sum(2) / (i_c.pow(2).sum(2).sqrt() * p_c.pow(2).sum(2).sqrt() + 1e-08)
    return 1.0 - corr.mean()
