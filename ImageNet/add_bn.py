import torch, torchvision
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from collections import defaultdict

import torch.backends.cudnn as cudnn
import argparse
import datetime
import os
from torch.autograd import Variable
from torchvision import datasets, transforms

parser = argparse.ArgumentParser(description='Prune Yolact')

parser.add_argument('--path', default='weights/', help='Directory for load weight.')
parser.add_argument('--save', default='pruned/', type=str, metavar='PATH', help='path to save pruned model (default : pruned_weights/')
args = parser.parse_args()

torch.cuda.current_device()


use_jit = torch.cuda.device_count() <= 1
if not use_jit:
    print('Multiple GPUs detected! Turning off JIT.')

ScriptModuleWrapper = torch.jit.ScriptModule if use_jit else nn.Module
script_method_wrapper = torch.jit.script_method if use_jit else lambda fn, _rcn=None: fn

path = args.path
print('path :', path)

print(torch.cuda.is_available())


weight = torch.load(path)
for key in list(weight.keys()):
    if 'conv' in key and key.endswith('weight'):
        N, C, _, _ = weight[key].shape
        loc = key.find('0.c') + 2
        num = key.find('.weight') - 1
        bn_wt = key[:loc] + 'bn' + key[num] + '.weight'
        bn_bias = key[:loc] + 'bn' + key[num] + '.bias'
        bn_mean = key[:loc] + 'bn' + key[num] + '.running_mean'
        bn_var = key[:loc] + 'bn' + key[num] + '.running_var'

        weight[bn_wt] = torch.ones(N).type(torch.cuda.FloatTensor)
        weight[bn_bias] = torch.zeros(N).type(torch.cuda.FloatTensor)
        weight[bn_mean] = torch.ones(N).type(torch.cuda.FloatTensor)
        weight[bn_var] = torch.zeros(N).type(torch.cuda.FloatTensor)

torch.save(weight, os.path.join(args.save, 'VGG16_BN.pth'))