import torch
from torch.utils.checkpoint import checkpoint as ckpt
import src.pipeline_core_modules
import models.iat as iat_module
from utils.layers import get_smooth_loss
from src.pipeline.appearance.base import AppearanceStrategy

class IATAppearance(AppearanceStrategy):
    name = 'iat'

    def build_models(self, opt):
        return {'iat': iat_module.IATWrapper(pretrained_path=opt.iat_pretrained_path, freeze=opt.freeze_iat, iat_repo_path=opt.get('iat_repo_path', None))}

    def phase1_trainable_params(self, models):
        return []

    def phase1_param_groups(self, models, opt):
        if not opt.freeze_iat:
            return [{'params': list(models['iat'].parameters()), 'lr': opt.iat_lr}]
        return []

    def set_train_0(self, models, opt):
        models['iat'].eval()
        for p in models['iat'].parameters():
            p.requires_grad = False

    def set_train(self, models, opt):
        if opt.freeze_iat:
            models['iat'].eval()
        else:
            models['iat'].train()
            for p in models['iat'].parameters():
                p.requires_grad = True

    def set_eval(self, models):
        models['iat'].eval()

    def compute_losses_0(self, lit, inputs, outputs):
        opt = lit.opt
        losses = {}
        total_loss = 0
        with torch.no_grad():
            iat_target_0 = lit.models['iat'](inputs['color', 0, 0])
        for scale in opt.scales:
            loss = 0
            loss_smooth_registration = 0
            loss_registration = 0
            color = inputs['color', 0, scale]
            for frame_id in opt.frame_ids[1:]:
                occu_mask_backward = outputs['occu_mask_backward', 0, frame_id].detach()
                loss_smooth_registration += get_smooth_loss(outputs['position', scale, frame_id], color)
                iat_registration = ckpt(lit.models['iat'], outputs['registration', scale, frame_id], use_reentrant=False)
                loss_registration += (lit.compute_reprojection_loss(iat_registration, iat_target_0) * occu_mask_backward).sum() / occu_mask_backward.sum()
            loss += loss_registration / 2.0
            loss += opt.position_smoothness * (loss_smooth_registration / 2.0) / 2 ** scale
            total_loss += loss
            losses['loss/{}'.format(scale)] = loss
        total_loss /= lit.num_scales
        losses['loss'] = total_loss
        return losses

    def compute_losses(self, lit, inputs, outputs):
        opt = lit.opt
        losses = {}
        total_loss = 0
        with torch.no_grad():
            iat_target = lit.models['iat'](inputs['color', 0, 0])
        for scale in opt.scales:
            loss = 0
            loss_reprojection = 0
            disp = outputs['disp', scale]
            color = inputs['color', 0, scale]
            for frame_id in opt.frame_ids[1:]:
                occu_mask_backward = outputs['occu_mask_backward', 0, frame_id].detach()
                iat_source = ckpt(lit.models['iat'], outputs['color', frame_id, scale], use_reentrant=False)
                loss_reprojection += (lit.compute_reprojection_loss(iat_source, iat_target) * occu_mask_backward).sum() / occu_mask_backward.sum()
            mean_disp = disp.mean(2, True).mean(3, True)
            norm_disp = disp / (mean_disp + 1e-07)
            smooth_loss = get_smooth_loss(norm_disp, color)
            loss += loss_reprojection / 2.0
            loss += opt.disparity_smoothness * smooth_loss / 2 ** scale
            total_loss += loss
            losses['loss/{}'.format(scale)] = loss
        total_loss /= lit.num_scales
        losses['loss'] = total_loss
        return losses

    def log_images(self, lit, inputs, outputs, j, s, frame_id):
        if s != 0:
            return
        with torch.no_grad():
            iat_log_src = lit.models['iat'](outputs['color', frame_id, s])
            iat_log_tgt = lit.models['iat'](inputs['color', 0, s])
        lit._log_image('iat_source_{}_{}/{}'.format(frame_id, s, j), iat_log_src[j].data, lit.step)
        lit._log_image('iat_target_{}_{}/{}'.format(frame_id, s, j), iat_log_tgt[j].data, lit.step)

    def summary(self, models):
        mode = 'frozen' if not any((p.requires_grad for p in models['iat'].parameters())) else 'unfrozen'
        return 'IATAppearance (iat, {})'.format(mode)
