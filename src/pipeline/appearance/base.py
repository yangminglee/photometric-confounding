from __future__ import annotations

class AppearanceStrategy:
    name = 'appearance'

    def build_models(self, opt):
        raise NotImplementedError

    def phase1_trainable_params(self, models):
        return []

    def phase1_param_groups(self, models, opt):
        return []

    def set_train_0(self, models, opt):
        raise NotImplementedError

    def set_train(self, models, opt):
        raise NotImplementedError

    def set_eval(self, models):
        raise NotImplementedError

    def predict(self, lit, inputs, outputs, f_i):
        return None

    def compute_losses_0(self, lit, inputs, outputs):
        raise NotImplementedError

    def compute_losses(self, lit, inputs, outputs):
        raise NotImplementedError

    def log_images(self, lit, inputs, outputs, j, s, frame_id):
        return None

    def summary(self, models):
        return self.name
