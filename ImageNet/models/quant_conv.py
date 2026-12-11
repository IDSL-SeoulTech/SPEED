import torch.nn.init as init
import torch
import torch.nn as nn
import torch.nn.functional as F
from enum import Enum
import math
import numpy as np
import matplotlib.pyplot as plt
from torch.autograd import Variable,Function
import math
from torch import linalg as LA


class Quant_Conv2d(nn.Conv2d):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, bias=True, dilation=1):
        super().__init__(in_channels=in_planes, out_channels=out_planes, kernel_size=kernel_size, stride=stride, padding=padding, bias=bias)
        self.stride = stride
        self.weight_quant = Qweight.apply
        self.act_quant = Qact.apply
        self.bit = 8                
        
    def forward(self,x):
        q_w = self.weight_quant(self.weight, self.bit)
        q_a = self.act_quant(x, self.bit)
        y = F.conv2d(q_a, q_w, self.bias, self.stride, self.padding, self.dilation, self.groups)
        return y


class Quant_Linear(nn.Linear):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__(in_features=in_features, out_features=out_features, bias=bias)
        self.weight_quant= Qweight.apply
        self.act_quant = Qact.apply
        self.bit = 8

    def forward(self, x):
        q_w = self.weight_quant(self.weight, self.bit)
        q_a = self.act_quant(x, self.bit)
        return F.linear(q_a, q_w, self.bias)


class Qweight(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, bit):
        ctx.save_for_backward(x)
        ctx.bit = bit

        max_val = x.max()
        min_val = x.min()
        bits = 2.0 ** bit - 1
        scale = (max_val - min_val) / bits

        q = torch.round(x / scale) * scale
        return q

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors

        # 가장 단순한 STE: grad_output 그대로 통과
        grad_x = grad_output.clone()
        grad_bit = None   # bit는 학습 안 하니까

        return grad_x, grad_bit


class Qact(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, bit):
        ctx.save_for_backward(x)
        ctx.bit = bit

        max_val = x.max()
        bits = 2.0 ** bit - 1
        scale = max_val / bits

        q = torch.round(x / scale) * scale
        return q

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors

        # 예: 0 ~ max_val 구간만 gradient 통과시키고 밖은 막고 싶으면 여기서 마스킹도 가능
        grad_x = grad_output.clone()
        # grad_x[x < 0] = 0
        # grad_x[x > x.max()] = 0

        grad_bit = None
        return grad_x, grad_bit