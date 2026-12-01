import torch
import torch.nn.functional as F
import src.pipeline_core_modules
import models.encoders as encoders
import models.decoders as decoders
from utils.layers import get_smooth_loss, get_smooth_bright
from src.pipeline.appearance.base import AppearanceStrategy

class AppearanceFlowAppearance(AppearanceStrategy):
    name = 'appearance_flow'

    def build_models(self, opt):
        transform_encoder = encoders.ResnetEncoder(opt.num_layers, opt.weights_init == 'pretrained', num_input_images=2)
        transform = decoders.TransformDecoder(transform_encoder.num_ch_enc, opt.scales)
        return {'transform_encoder': transform_encoder, 'transform': transform}

    def phase1_trainable_params(self, models):
        return list(models['transform_encoder'].parameters()) + list(models['transform'].parameters())

    def phase1_param_groups(self, models, opt):
        return []

    def set_train_0(self, models, opt):
        for p in models['transform_encoder'].parameters():
            p.requires_grad = False
        for p in models['transform'].parameters():
            p.requires_grad = False
        models['transform_encoder'].eval()
        models['transform'].eval()

    def set_train(self, models, opt):
        for p in models['transform_encoder'].parameters():
            p.requires_grad = True
        for p in models['transform'].parameters():
            p.requires_grad = True
        models['transform_encoder'].train()
        models['transform'].train()

    def set_eval(self, models):
        models['transform_encoder'].eval()
        models['transform'].eval()

    def predict(self, lit, inputs, outputs, f_i):
        opt = lit.opt
        transform_input = [outputs['registration', 0, f_i], inputs['color', 0, 0]]
        transform_inputs = lit.models['transform_encoder'](torch.cat(transform_input, 1))
        outputs_2 = lit.models['transform'](transform_inputs)
        for scale in opt.scales:
            outputs['transform', scale, f_i] = outputs_2['transform', scale]
            outputs['transform', 'high', scale, f_i] = F.interpolate(outputs['transform', scale, f_i], [opt.height, opt.width], mode='bilinear', align_corners=True)
            outputs['refined', scale, f_i] = outputs['transform', 'high', scale, f_i] * outputs['occu_mask_backward', 0, f_i].detach() + inputs['color', 0, 0]
            outputs['refined', scale, f_i] = torch.clamp(outputs['refined', scale, f_i], min=0.0, max=1.0)

    def compute_losses_0(self, lit, inputs, outputs):
        opt = lit.opt
        losses = {}
        total_loss = 0
        for scale in opt.scales:
            loss = 0
            loss_smooth_registration = 0
            loss_registration = 0
            color = inputs['color', 0, scale]
            for frame_id in opt.frame_ids[1:]:
                occu_mask_backward = outputs['occu_mask_backward', 0, frame_id].detach()
                loss_smooth_registration += get_smooth_loss(outputs['position', scale, frame_id], color)
                loss_registration += (lit.compute_reprojection_loss(outputs['registration', scale, frame_id], outputs['refined', scale, frame_id].detach()) * occu_mask_backward).sum() / occu_mask_backward.sum()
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
        for scale in opt.scales:
            loss = 0
            loss_reprojection = 0
            loss_transform = 0
            loss_cvt = 0
            disp = outputs['disp', scale]
            color = inputs['color', 0, scale]
            for frame_id in opt.frame_ids[1:]:
                occu_mask_backward = outputs['occu_mask_backward', 0, frame_id].detach()
                loss_reprojection += (lit.compute_reprojection_loss(outputs['color', frame_id, scale], outputs['refined', scale, frame_id]) * occu_mask_backward).sum() / occu_mask_backward.sum()
                loss_transform += (torch.abs(outputs['refined', scale, frame_id] - outputs['registration', 0, frame_id].detach()).mean(1, True) * occu_mask_backward).sum() / occu_mask_backward.sum()
                loss_cvt += get_smooth_bright(outputs['transform', 'high', scale, frame_id], inputs['color', 0, 0], outputs['registration', scale, frame_id].detach(), occu_mask_backward)
            mean_disp = disp.mean(2, True).mean(3, True)
            norm_disp = disp / (mean_disp + 1e-07)
            smooth_loss = get_smooth_loss(norm_disp, color)
            loss += loss_reprojection / 2.0
            loss += opt.transform_constraint * (loss_transform / 2.0)
            loss += opt.transform_smoothness * (loss_cvt / 2.0)
            loss += opt.disparity_smoothness * smooth_loss / 2 ** scale
            total_loss += loss
            losses['loss/{}'.format(scale)] = loss
        total_loss /= lit.num_scales
        losses['loss'] = total_loss
        return losses

    def log_images(self, lit, inputs, outputs, j, s, frame_id):
        lit._log_image('brightness_{}_{}/{}'.format(frame_id, s, j), outputs['transform', 'high', s, frame_id][j].data, lit.step)
        lit._log_image('refined_{}_{}/{}'.format(frame_id, s, j), outputs['refined', s, frame_id][j].data, lit.step)

    def summary(self, models):
        return 'AppearanceFlowAppearance (appearance_flow: transform_encoder + transform)'
