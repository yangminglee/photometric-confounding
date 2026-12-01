import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from lightning.pytorch import LightningModule
import src.pipeline_core_modules
import models.encoders as encoders
import models.decoders as decoders
import models.endodac as endodac
from utils.utils import *
from utils.layers import *
import cv2

class LitEndoDAC(LightningModule):

    def __init__(self, opt, appearance):
        super().__init__()
        self.opt = opt
        self.appearance = appearance
        self.automatic_optimization = False
        self.save_hyperparameters('opt')
        assert self.opt.height % 32 == 0, "'height' must be a multiple of 32"
        assert self.opt.width % 32 == 0, "'width' must be a multiple of 32"
        self.models = nn.ModuleDict()
        self.parameters_to_train = []
        self.parameters_to_train_0 = []
        self.num_scales = len(self.opt.scales)
        self.num_input_frames = len(self.opt.frame_ids)
        self.num_pose_frames = 2 if self.opt.pose_model_input == 'pairs' else self.num_input_frames
        assert self.opt.frame_ids[0] == 0, 'frame_ids must start with 0'
        self.use_pose_net = not (self.opt.use_stereo and self.opt.frame_ids == [0])
        if self.opt.use_stereo:
            self.opt.frame_ids.append('s')
        self.models['depth_model'] = endodac.endodac(backbone_size='base', r=self.opt.lora_rank, lora_type=self.opt.lora_type, image_shape=(224, 280), pretrained_path=self.opt.pretrained_path, residual_block_indexes=self.opt.residual_block_indexes, include_cls_token=self.opt.include_cls_token, da_version=self.opt.get('da_version', 'v2'))
        self.parameters_to_train += list(filter(lambda p: p.requires_grad, self.models['depth_model'].parameters()))
        self.models['position_encoder'] = encoders.ResnetEncoder(self.opt.num_layers, self.opt.weights_init == 'pretrained', num_input_images=2)
        self.parameters_to_train_0 += list(self.models['position_encoder'].parameters())
        self.models['position'] = decoders.PositionDecoder(self.models['position_encoder'].num_ch_enc, self.opt.scales)
        self.parameters_to_train_0 += list(self.models['position'].parameters())
        self.models.update(self.appearance.build_models(self.opt))
        self.parameters_to_train += self.appearance.phase1_trainable_params(self.models)
        if self.use_pose_net:
            if self.opt.pose_model_type == 'separate_resnet':
                self.models['pose_encoder'] = encoders.ResnetEncoder(self.opt.num_layers, self.opt.weights_init == 'pretrained', num_input_images=self.num_pose_frames)
                self.parameters_to_train += list(self.models['pose_encoder'].parameters())
                self.models['pose'] = decoders.PoseDecoder(self.models['pose_encoder'].num_ch_enc, num_input_features=1, num_frames_to_predict_for=2)
            elif self.opt.pose_model_type == 'shared':
                self.models['pose'] = decoders.PoseDecoder(self.models['encoder'].num_ch_enc, self.num_pose_frames)
            elif self.opt.pose_model_type == 'posecnn':
                self.models['pose'] = decoders.PoseCNN(self.num_input_frames if self.opt.pose_model_input == 'all' else 2)
            self.parameters_to_train += list(self.models['pose'].parameters())
            if self.opt.learn_intrinsics:
                self.models['intrinsics_head'] = decoders.IntrinsicsHead(self.models['pose_encoder'].num_ch_enc)
                self.parameters_to_train += list(self.models['intrinsics_head'].parameters())
        if not self.opt.no_ssim:
            self.ssim = SSIM()
        self.spatial_transform = SpatialTransformer((self.opt.height, self.opt.width))
        self.get_occu_mask_backward = get_occu_mask_backward((self.opt.height, self.opt.width))
        self.get_occu_mask_bidirection = get_occu_mask_bidirection((self.opt.height, self.opt.width))
        self.backproject_depth = {}
        self.project_3d = {}
        self.position_depth = {}
        _scale_helpers = []
        for scale in self.opt.scales:
            h = self.opt.height // 2 ** scale
            w = self.opt.width // 2 ** scale
            self.backproject_depth[scale] = BackprojectDepth(self.opt.batch_size, h, w)
            self.project_3d[scale] = Project3D(self.opt.batch_size, h, w)
            self.position_depth[scale] = optical_flow((h, w), self.opt.batch_size, h, w)
            _scale_helpers += [self.backproject_depth[scale], self.project_3d[scale], self.position_depth[scale]]
        self._scale_helpers = nn.ModuleList(_scale_helpers)
        self.depth_metric_names = ['de/abs_rel', 'de/sq_rel', 'de/rmse', 'de/log_rmse', 'da/a1', 'da/a2', 'da/a3']
        self.step = 0
        self.log_frequency = int(self.opt.get('log_frequency', 400))
        self.start_time = None
        self.num_total_steps = 0
        self._t_batch_start = None
        self._val_iter = None
        self._val_pred_depths = []
        self.gt_depths = None
        self._overlay_writers = {}

    def set_train_0(self):
        for param in self.models['position_encoder'].parameters():
            param.requires_grad = True
        for param in self.models['position'].parameters():
            param.requires_grad = True
        for param in self.models['depth_model'].parameters():
            param.requires_grad = False
        for param in self.models['pose_encoder'].parameters():
            param.requires_grad = False
        for param in self.models['pose'].parameters():
            param.requires_grad = False
        if self.opt.learn_intrinsics:
            for param in self.models['intrinsics_head'].parameters():
                param.requires_grad = False
        self.models['position_encoder'].train()
        self.models['position'].train()
        self.models['depth_model'].eval()
        self.models['pose_encoder'].eval()
        self.models['pose'].eval()
        self.appearance.set_train_0(self.models, self.opt)
        if self.opt.learn_intrinsics:
            self.models['intrinsics_head'].eval()

    def set_train(self):
        for param in self.models['position_encoder'].parameters():
            param.requires_grad = False
        for param in self.models['position'].parameters():
            param.requires_grad = False
        for name, param in self.models['depth_model'].named_parameters():
            if 'seed_' not in name:
                param.requires_grad = True
        warm_up = self.step < self.opt.warm_up_step
        endodac.mark_only_part_as_trainable(self.models['depth_model'], warm_up=warm_up)
        for param in self.models['pose_encoder'].parameters():
            param.requires_grad = True
        for param in self.models['pose'].parameters():
            param.requires_grad = True
        if self.opt.learn_intrinsics:
            for param in self.models['intrinsics_head'].parameters():
                param.requires_grad = True
        self.models['position_encoder'].eval()
        self.models['position'].eval()
        self.models['depth_model'].train()
        self.models['pose_encoder'].train()
        self.models['pose'].train()
        self.appearance.set_train(self.models, self.opt)
        if self.opt.learn_intrinsics:
            self.models['intrinsics_head'].train()

    def set_eval(self):
        self.models['depth_model'].eval()
        self.appearance.set_eval(self.models)
        self.models['pose_encoder'].eval()
        self.models['pose'].eval()
        if self.opt.learn_intrinsics:
            self.models['intrinsics_head'].eval()

    def process_batch_0(self, inputs):
        outputs = {}
        outputs.update(self.predict_poses_0(inputs))
        losses = self.compute_losses_0(inputs, outputs)
        return (outputs, losses)

    def predict_poses_0(self, inputs):
        outputs = {}
        if self.num_pose_frames == 2:
            pose_feats = {f_i: inputs['color_aug', f_i, 0] for f_i in self.opt.frame_ids}
            for f_i in self.opt.frame_ids[1:]:
                if f_i != 's':
                    inputs_all = [pose_feats[f_i], pose_feats[0]]
                    inputs_all_reverse = [pose_feats[0], pose_feats[f_i]]
                    position_inputs = self.models['position_encoder'](torch.cat(inputs_all, 1))
                    position_inputs_reverse = self.models['position_encoder'](torch.cat(inputs_all_reverse, 1))
                    outputs_0 = self.models['position'](position_inputs)
                    outputs_1 = self.models['position'](position_inputs_reverse)
                    for scale in self.opt.scales:
                        outputs['position', scale, f_i] = outputs_0['position', scale]
                        outputs['position', 'high', scale, f_i] = F.interpolate(outputs['position', scale, f_i], [self.opt.height, self.opt.width], mode='bilinear', align_corners=True)
                        outputs['registration', scale, f_i] = self.spatial_transform(inputs['color', f_i, 0], outputs['position', 'high', scale, f_i])
                        outputs['position_reverse', scale, f_i] = outputs_1['position', scale]
                        outputs['position_reverse', 'high', scale, f_i] = F.interpolate(outputs['position_reverse', scale, f_i], [self.opt.height, self.opt.width], mode='bilinear', align_corners=True)
                        outputs['occu_mask_backward', scale, f_i], _ = self.get_occu_mask_backward(outputs['position_reverse', 'high', scale, f_i])
                        outputs['occu_map_bidirection', scale, f_i] = self.get_occu_mask_bidirection(outputs['position', 'high', scale, f_i], outputs['position_reverse', 'high', scale, f_i])
                    self.appearance.predict(self, inputs, outputs, f_i)
        return outputs

    def compute_losses_0(self, inputs, outputs):
        return self.appearance.compute_losses_0(self, inputs, outputs)

    def process_batch(self, inputs):
        outputs = self.models['depth_model'](inputs['color_aug', 0, 0])
        if self.use_pose_net:
            outputs.update(self.predict_poses(inputs, outputs))
        self.generate_images_pred(inputs, outputs)
        losses = self.compute_losses(inputs, outputs)
        return (outputs, losses)

    def predict_poses(self, inputs, disps):
        outputs = {}
        if self.num_pose_frames == 2:
            pose_feats = {f_i: inputs['color_aug', f_i, 0] for f_i in self.opt.frame_ids}
            for f_i in self.opt.frame_ids[1:]:
                if f_i != 's':
                    inputs_all = [pose_feats[f_i], pose_feats[0]]
                    inputs_all_reverse = [pose_feats[0], pose_feats[f_i]]
                    position_inputs = self.models['position_encoder'](torch.cat(inputs_all, 1))
                    position_inputs_reverse = self.models['position_encoder'](torch.cat(inputs_all_reverse, 1))
                    outputs_0 = self.models['position'](position_inputs)
                    outputs_1 = self.models['position'](position_inputs_reverse)
                    for scale in self.opt.scales:
                        outputs['position', scale, f_i] = outputs_0['position', scale]
                        outputs['position', 'high', scale, f_i] = F.interpolate(outputs['position', scale, f_i], [self.opt.height, self.opt.width], mode='bilinear', align_corners=True)
                        outputs['registration', scale, f_i] = self.spatial_transform(inputs['color', f_i, 0], outputs['position', 'high', scale, f_i])
                        outputs['position_reverse', scale, f_i] = outputs_1['position', scale]
                        outputs['position_reverse', 'high', scale, f_i] = F.interpolate(outputs['position_reverse', scale, f_i], [self.opt.height, self.opt.width], mode='bilinear', align_corners=True)
                        outputs['occu_mask_backward', scale, f_i], outputs['occu_map_backward', scale, f_i] = self.get_occu_mask_backward(outputs['position_reverse', 'high', scale, f_i])
                        outputs['occu_map_bidirection', scale, f_i] = self.get_occu_mask_bidirection(outputs['position', 'high', scale, f_i], outputs['position_reverse', 'high', scale, f_i])
                    self.appearance.predict(self, inputs, outputs, f_i)
                    pose_inputs = [self.models['pose_encoder'](torch.cat(inputs_all, 1))]
                    axisangle, translation, intermediate_feature = self.models['pose'](pose_inputs)
                    if self.opt.learn_intrinsics:
                        cam_K = self.models['intrinsics_head'](intermediate_feature, self.opt.width, self.opt.height)
                        inv_K = torch.inverse(cam_K)
                        outputs['K', 0] = cam_K
                        outputs['inv_K', 0] = inv_K
                    outputs['axisangle', 0, f_i] = axisangle
                    outputs['translation', 0, f_i] = translation
                    outputs['cam_T_cam', 0, f_i] = transformation_from_parameters(axisangle[:, 0], translation[:, 0])
        return outputs

    def generate_images_pred(self, inputs, outputs):
        for scale in self.opt.scales:
            disp = outputs['disp', scale]
            if self.opt.v1_multiscale:
                source_scale = scale
            else:
                disp = F.interpolate(disp, [self.opt.height, self.opt.width], mode='bilinear', align_corners=True)
            _, depth = disp_to_depth(disp, self.opt.min_depth, self.opt.max_depth)
            outputs['depth', 0, scale] = depth
            source_scale = 0
            if not self.opt.learn_intrinsics:
                cam_K = inputs['K', source_scale]
                inv_K = inputs['inv_K', source_scale]
            else:
                cam_K = outputs['K', source_scale]
                inv_K = outputs['inv_K', source_scale]
            for i, frame_id in enumerate(self.opt.frame_ids[1:]):
                if frame_id == 's':
                    T = inputs['stereo_T']
                else:
                    T = outputs['cam_T_cam', 0, frame_id]
                if self.opt.pose_model_type == 'posecnn':
                    axisangle = outputs['axisangle', 0, frame_id]
                    translation = outputs['translation', 0, frame_id]
                    inv_depth = 1 / depth
                    mean_inv_depth = inv_depth.mean(3, True).mean(2, True)
                    T = transformation_from_parameters(axisangle[:, 0], translation[:, 0] * mean_inv_depth[:, 0], frame_id < 0)
                cam_points = self.backproject_depth[source_scale](depth, inv_K)
                pix_coords = self.project_3d[source_scale](cam_points, cam_K, T)
                outputs['sample', frame_id, scale] = pix_coords
                outputs['color', frame_id, scale] = F.grid_sample(inputs['color', frame_id, source_scale], outputs['sample', frame_id, scale], padding_mode='border', align_corners=True)
                outputs['position_depth', scale, frame_id] = self.position_depth[source_scale](cam_points, cam_K, T)

    def compute_reprojection_loss(self, pred, target):
        abs_diff = torch.abs(target - pred)
        l1_loss = abs_diff.mean(1, True)
        if self.opt.no_ssim:
            reprojection_loss = l1_loss
        else:
            ssim_loss = self.ssim(pred, target).mean(1, True)
            reprojection_loss = 0.85 * ssim_loss + 0.15 * l1_loss
        return reprojection_loss

    def compute_losses(self, inputs, outputs):
        return self.appearance.compute_losses(self, inputs, outputs)

    def on_fit_start(self):
        total = trainable = nontrainable = 0
        for _, param in self.models['depth_model'].named_parameters():
            n = int(np.prod(param.size()))
            total += n
            if param.requires_grad:
                trainable += n
            else:
                nontrainable += n
        print(f'Total params: {total}')
        print(f'Trainable params: {trainable}')
        print(f'Non-trainable params: {nontrainable}')
        if total:
            print(f'Trainable params ratio: {100 * trainable / total}%')

    def on_train_start(self):
        self.start_time = time.time()
        try:
            batches = int(self.trainer.num_training_batches)
        except Exception:
            batches = 0
        self.num_total_steps = batches * int(self.trainer.max_epochs)

    def _val(self):
        dm = getattr(self.trainer, 'datamodule', None)
        if self._val_iter is None:
            if dm is None or not hasattr(dm, 'val_loss_dataloader'):
                return
            self._val_iter = iter(dm.val_loss_dataloader())
        self.set_eval()
        try:
            inputs = next(self._val_iter)
        except StopIteration:
            self._val_iter = iter(self.trainer.datamodule.val_loss_dataloader())
            inputs = next(self._val_iter)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            _, losses = self.process_batch(inputs)
        print(f"Validation Step {self.step}: Loss = {losses['loss'].item():.5f}")
        self._log_scalar('val/loss', losses['loss'].item(), self.step)
        for s in self.opt.scales:
            self._log_scalar('val/loss_{}'.format(s), losses['loss/{}'.format(s)].item(), self.step)
        self._log_loss_overlay('val', losses)
        self.set_train()

    def on_train_epoch_start(self):
        print('Training')

    def training_step(self, batch, batch_idx):
        before_op_time = time.time()
        opt0, opt1 = self.optimizers()
        self.set_train_0()
        _, losses_0 = self.process_batch_0(batch)
        opt0.zero_grad()
        self.manual_backward(losses_0['loss'])
        opt0.step()
        self.set_train()
        outputs, losses = self.process_batch(batch)
        opt1.zero_grad()
        self.manual_backward(losses['loss'])
        opt1.step()
        if batch_idx % self.log_frequency == 0:
            duration = time.time() - before_op_time
            self._log_scalars(losses)
            self._log_time(batch_idx, duration, losses['loss'].detach().cpu().item())
            self._log_train_images(batch, outputs)
            self._val()
        self.step += 1
        return losses['loss']

    def _log_scalar(self, tag, value, step):
        for lg in self.loggers or []:
            exp = getattr(lg, 'experiment', None)
            if exp is not None and hasattr(exp, 'add_scalar'):
                exp.add_scalar(tag, float(value), step)
            elif hasattr(lg, 'log_metrics'):
                lg.log_metrics({tag: float(value)}, step=self.trainer.global_step)

    def _log_image(self, tag, img, step):
        for lg in self.loggers or []:
            exp = getattr(lg, 'experiment', None)
            if exp is not None and hasattr(exp, 'add_image'):
                exp.add_image(tag, img, step)
            elif hasattr(lg, 'log_image'):
                lg.log_image(key=tag, images=[img.detach().cpu()], step=self.trainer.global_step)

    def _log_scalars(self, losses):
        self._log_scalar('train/loss', losses['loss'].item(), self.step)
        for s in self.opt.scales:
            self._log_scalar('train/loss_{}'.format(s), losses['loss/{}'.format(s)].item(), self.step)
        self._log_loss_overlay('train', losses)

    def _log_loss_overlay(self, split, losses):
        if split not in self._overlay_writers:
            tb_dir = next((lg.log_dir for lg in self.loggers or [] if hasattr(lg, 'log_dir') and hasattr(getattr(lg, 'experiment', None), 'add_scalar')), None)
            if tb_dir is not None:
                from torch.utils.tensorboard import SummaryWriter
                self._overlay_writers[split] = SummaryWriter(os.path.join(tb_dir, split))
            else:
                self._overlay_writers[split] = None
        w = self._overlay_writers[split]
        if w is None:
            return
        w.add_scalar('loss', losses['loss'].item(), self.step)
        for s in self.opt.scales:
            w.add_scalar('loss_{}'.format(s), losses['loss/{}'.format(s)].item(), self.step)
        w.flush()

    def _log_train_images(self, inputs, outputs):
        for j in range(min(4, self.opt.batch_size)):
            for s in self.opt.scales:
                for frame_id in self.opt.frame_ids[1:]:
                    if s == 0:
                        self._log_image('occu_mask_backward_{}_{}/{}'.format(frame_id, s, j), outputs['occu_mask_backward', s, frame_id][j].data, self.step)
                    self.appearance.log_images(self, inputs, outputs, j, s, frame_id)
                self._log_image('disp_{}/{}'.format(s, j), normalize_image(outputs['disp', s][j]), self.step)

    def _log_time(self, batch_idx, duration, loss):
        samples_per_sec = self.opt.batch_size / duration if duration > 0 else 0.0
        time_sofar = time.time() - self.start_time
        training_time_left = (self.num_total_steps / self.step - 1.0) * time_sofar if self.step > 0 and self.num_total_steps > 0 else 0
        print(f'Training Step {self.step}: Loss = {loss:.5f}')
        print_string = 'epoch {:>3} | batch {:>6} | examples/s: {:5.1f}' + ' | loss: {:.5f} | time elapsed: {} | time left: {}'
        print(print_string.format(self.current_epoch, batch_idx, samples_per_sec, loss, sec_to_hm_str(time_sofar), sec_to_hm_str(training_time_left)))

    def on_train_epoch_end(self):
        sch0, sch1 = self.lr_schedulers()
        sch0.step()
        sch1.step()

    def on_validation_epoch_start(self):
        print('Evaluating')
        self._val_pred_depths = []

    def validation_step(self, batch, batch_idx):
        input_color = batch['color', 0, 0]
        if self.opt.post_process:
            input_color = torch.cat((input_color, torch.flip(input_color, [3])), 0)
        output = self.models['depth_model'](input_color)
        _, pred_depth = disp_to_depth(output['disp', 0], self.opt.min_depth, self.opt.max_depth)
        pred_depth = pred_depth[:, 0].cpu().detach().numpy()
        self._val_pred_depths.append(pred_depth)

    def on_validation_epoch_end(self):
        if not self._val_pred_depths or self.gt_depths is None:
            return
        MIN_DEPTH, MAX_DEPTH = (0.001, 150)
        pred_depths = np.concatenate(self._val_pred_depths)
        errors, ratios = ([], [])
        for i in range(pred_depths.shape[0]):
            gt_depth = self.gt_depths[i]
            gt_height, gt_width = gt_depth.shape[:2]
            pred_depth = cv2.resize(pred_depths[i], (gt_width, gt_height))
            mask = np.logical_and(gt_depth > MIN_DEPTH, gt_depth < MAX_DEPTH)
            pred_depth = pred_depth[mask]
            gt_depth = gt_depth[mask]
            pred_depth *= self.opt.pred_depth_scale_factor
            if not self.opt.disable_median_scaling:
                ratio = np.median(gt_depth) / np.median(pred_depth)
                ratios.append(ratio)
                pred_depth *= ratio
            pred_depth[pred_depth < MIN_DEPTH] = MIN_DEPTH
            pred_depth[pred_depth > MAX_DEPTH] = MAX_DEPTH
            errors.append(compute_errors(gt_depth, pred_depth))
        if not self.opt.disable_median_scaling and ratios:
            ratios_arr = np.array(ratios)
            med = np.median(ratios_arr)
            print(' Scaling ratios | med: {:0.3f} | std: {:0.3f}'.format(med, np.std(ratios_arr / med)))
        mean_errors = np.array(errors).mean(0)
        print('\n  ' + ('{:>8} | ' * 7).format('abs_rel', 'sq_rel', 'rmse', 'rmse_log', 'a1', 'a2', 'a3'))
        print(('&{: 8.3f}  ' * 7).format(*mean_errors.tolist()) + '\\\\')
        for tag, val in zip(self.depth_metric_names, mean_errors):
            self.log(tag, float(val), sync_dist=True)
        self._val_pred_depths = []

    def configure_optimizers(self):
        extra_groups = self.appearance.phase1_param_groups(self.models, self.opt)
        if extra_groups:
            model_optimizer = optim.Adam([{'params': self.parameters_to_train, 'lr': self.opt.learning_rate}] + extra_groups)
        else:
            model_optimizer = optim.Adam(self.parameters_to_train, self.opt.learning_rate)
        model_lr_scheduler = optim.lr_scheduler.StepLR(model_optimizer, self.opt.scheduler_step_size, 0.1)
        model_optimizer_0 = optim.Adam(self.parameters_to_train_0, 0.0001)
        model_lr_scheduler_0 = optim.lr_scheduler.StepLR(model_optimizer_0, self.opt.scheduler_step_size, 0.1)
        return ({'optimizer': model_optimizer_0, 'lr_scheduler': model_lr_scheduler_0}, {'optimizer': model_optimizer, 'lr_scheduler': model_lr_scheduler})
