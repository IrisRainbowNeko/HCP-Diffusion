from rainbowneko.train.loss import LossContainer
from typing import Dict, Any
from torch import Tensor

import torch
class DiffusionLossContainer(LossContainer):
    def __init__(self, loss, weight=1.0, key_map=None):
        key_map = key_map or getattr(loss, '_key_map', None) or ('pred.model_pred -> 0', 'pred.target -> 1')
        super().__init__(loss, weight, key_map)
        self.target_type = getattr(loss, 'target_type', None)

    def get_target(self, model_pred, x_0, noise, x_t, timesteps, noise_sampler, **kwargs):
        # Get target
        target = noise_sampler.get_target(x_0, x_t, timesteps, eps=noise, target_type=self.target_type)

        # Convert pred_type for target_type
        pred = noise_sampler.pred_for_target(model_pred, x_t, timesteps, eps=noise, target_type=self.target_type)
        
        def stat(name, tensor):
            if not torch.is_floating_point(tensor):
                print(f"[{name}] dtype={tensor.dtype}, not float, skip")
                return
            print(f"[{name}]: dtype={tensor.dtype}, shape={tensor.shape}, "
                f"NaN={torch.isnan(tensor).any().item()}, Inf={torch.isinf(tensor).any().item()}, "
                f"min={tensor.min().item():.4f}, max={tensor.max().item():.4f}, "
                f"mean={tensor.mean().item():.4f}, std={tensor.std().item():.4f}")
        
        # 打印每个变量
        # stat("model_pred", model_pred)
        # stat("x_0", x_0)
        # stat("noise", noise)
        # stat("x_t", x_t)
        # stat("timesteps", timesteps)
        # stat("pred", pred)
        # stat("target", target)
        return pred, target
    
    def forward(self, pred:Dict[str,Any], inputs:Dict[str,Any]) -> Tensor:
        pred_cvt, target = self.get_target(**pred)
        pred['model_pred'] = pred_cvt
        pred['target'] = target
        loss = super().forward(pred, inputs) # [B,*,*,*]
        # print("pred: ", torch.isnan(pred_cvt).any(), "target: ", torch.isnan(target).any(), "loss: ", loss.shape)
        return loss.mean()