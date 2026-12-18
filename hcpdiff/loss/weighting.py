from rainbowneko.utils import add_dims
from rainbowneko.train.loss import FullInputLoss
from torch import nn
from typing import Callable
import torch

class LossWeight(nn.Module, FullInputLoss):
    def __init__(self, loss: Callable):
        super().__init__()
        self.loss = loss

    def get_c_out(self, pred):
        t = pred['timesteps']
        noise_sampler = pred['noise_sampler']
        return noise_sampler.sigma_scheduler.c_out(t)

    def get_weight(self, pred, inputs):
        '''

        :param input: [B,C,H,W]
        :param target: [B,C,H,W]
        :return: [B,1,1,1] or [B,C,H,W]
        '''
        raise NotImplementedError

    def forward(self, pred, inputs, _full_pred, _full_inputs):
        '''
        weight: [B,1,1,1] or [B,C,H,W]
        loss: [B,*,*,*]
        '''
        return self.get_weight(_full_pred, _full_inputs)*self.loss(pred, inputs)

class LossMapWeight(LossWeight):
    def __init__(self, loss: Callable, normalize: bool = False):
        super().__init__(loss)
        self.normalize = normalize

    def get_weight(self, pred, inputs):
        ndim = pred['model_pred'].ndim
        loss_map = inputs['loss_map'].float()
        if ndim == 4:
            if self.normalize:
                loss_map /= loss_map.mean(dim=(1,2), keepdim=True)
            return loss_map.unsqueeze(1)
        elif ndim == 3:
            if self.normalize:
                loss_map /= loss_map.mean(dim=1, keepdim=True)
            return loss_map.unsqueeze(-1)

class LossMapPadWeight(LossWeight):
    def __init__(self, loss: Callable, normalize=False, pad_value=0.01, is_CE=False):
        super().__init__(loss)
        self.normalize = normalize
        self.pad_value = pad_value
        self.is_CE = is_CE

    def get_weight(self, pred, inputs):
        ndim = pred['model_pred'].ndim
        loss_map = inputs['loss_map'].float()  # [B, L] or [B, H, W]
        pad_mask = inputs['data_pad_mask'].float()  # 1 for pad, 0 for non-pad
        # print(f"in lossweight: {pad_mask.shape} , {pad_mask}")
        eps = 1e-12

        if ndim == 4:
            B = loss_map.shape[0]
            if self.normalize:
                loss_map = loss_map / (loss_map.mean(dim=(1,2), keepdim=True) + eps)

            participating = (loss_map > 0).float()
            orig_sum = (loss_map * participating).view(B, -1).sum(dim=1, keepdim=True)

            # 初始权重
            weight = loss_map * participating

            # 找到参与的 pad / 非 pad
            pad_part = (participating * pad_mask)      # 参与 & pad
            nonpad_part = (participating * (1 - pad_mask))  # 参与 & 非pad

            # 先把 pad 参与位置设为 pad_value
            weight = torch.where(pad_part.bool(),
                                 torch.tensor(self.pad_value, device=weight.device),
                                 weight)

            # 计算缺失的权重
            new_sum = weight.view(B, -1).sum(dim=1, keepdim=True)
            diff = orig_sum - new_sum

            # 平均分给非 pad 参与位置
            cnt_nonpad = nonpad_part.view(B, -1).sum(dim=1, keepdim=True)
            delta = diff / (cnt_nonpad + eps)
            weight = weight + nonpad_part * delta.view(B, 1, 1)

            return weight.unsqueeze(1)  # [B, 1, H, W]

        elif ndim == 3:
            B = loss_map.shape[0]
            if self.normalize:
                loss_map = loss_map / (loss_map.mean(dim=1, keepdim=True) + eps)

            participating = (loss_map > 0).float()
            orig_sum = (loss_map * participating).sum(dim=1, keepdim=True)

            weight = loss_map * participating
            pad_part = (participating * pad_mask)
            nonpad_part = (participating * (1 - pad_mask))

            weight = torch.where(pad_part.bool(),
                                 torch.tensor(self.pad_value, device=weight.device),
                                 weight)

            new_sum = weight.sum(dim=1, keepdim=True)
            diff = orig_sum - new_sum

            cnt_nonpad = nonpad_part.sum(dim=1, keepdim=True)
            delta = diff / (cnt_nonpad + eps)

            weight = weight + nonpad_part * delta
            if self.is_CE:
                return weight
            return weight.unsqueeze(-1)  # [B, L, 1]

        else:
            raise ValueError(f"Unsupported pred ndim: {ndim}")


class SNRWeight(LossWeight):
    def get_weight(self, pred, inputs):
        noise_sampler = pred['noise_sampler']
        c_out = self.get_c_out(pred)
        target_type = getattr(self.loss, 'target_type', None) or noise_sampler.target_type
        if target_type == 'eps':
            w_snr = 1
        elif target_type == "x0":
            w_snr = (1./c_out**2).float()
        elif target_type == "velocity":
            w_snr = (1./(1-c_out)**2).float()
        else:
            raise ValueError(f"{self.__class__.__name__} is not support for target_type {target_type}")

        return add_dims(w_snr, pred['model_pred'].ndim-1)

class MinSNRWeight(LossWeight):
    def __init__(self, loss: Callable, gamma: float = 1.):
        super().__init__(loss)
        self.gamma = gamma

    def get_weight(self, pred, inputs):
        noise_sampler = pred['noise_sampler']
        c_out = self.get_c_out(pred)
        target_type = getattr(self.loss, 'target_type', None) or noise_sampler.target_type
        if target_type == 'eps':
            w_snr = (self.gamma*c_out**2).clip(max=1).float()
        elif target_type == "x0":
            w_snr = (1./c_out**2).clip(max=self.gamma).float()
        elif target_type == "velocity":
            w_v = 1/(1-c_out)**2
            w_snr = (self.gamma*c_out**2/w_v).clip(max=w_v).float()
        else:
            raise ValueError(f"{self.__class__.__name__} is not support for target_type {target_type}")

        return add_dims(w_snr, pred['model_pred'].ndim-1)

class EDMWeight(LossWeight):
    def __init__(self, loss: Callable, gamma: float = 1.):
        super().__init__(loss)
        self.gamma = gamma

    def get_weight(self, pred, inputs):
        c_out = self.get_c_out(pred)
        noise_sampler = pred['noise_sampler']
        target_type = getattr(self.loss, 'target_type', None) or noise_sampler.target_type
        if target_type == 'edm':
            w_snr = 1
        elif target_type == "x0":
            w_snr = (1./c_out**2).float()
        else:
            raise ValueError(f"{self.__class__.__name__} is not support for target_type {target_type}")

        return add_dims(w_snr, pred['model_pred'].ndim-1)
