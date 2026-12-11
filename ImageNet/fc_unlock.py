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
parser.add_argument('--path2', default='weights/', help='Directory for load weight.')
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
origin_wt = torch.load(args.path2)

for key in list(weight.keys()):
    if 'module.layer1.0.conv1' in key:
        pass
    # elif 'fg_conv' in key:
    #     loc = key.find('fg_conv')
    #     c_name = key[:loc] + key[loc+3:]
    #     weight[c_name] += weight[key]
    #     weight.pop(key)

# weight['module.fc2.weight'] += weight['module.fg_fc2.weight']
# weight['module.fc3.weight'] += weight['module.fg_fc3.weight']

name_fc2 = 'module.fc2.weight'
name_fc3 = 'module.fc3.weight'

# weight.pop('module.fg_fc2.weight')
# weight.pop('module.fg_fc3.weight')

non_zero_fc2 = weight['module.fc2.weight'] != 0
non_zero_fc3 = weight['module.fc3.weight'] != 0


glb_fc = torch.zeros(4096*5096).type(torch.cuda.FloatTensor)
glb_fc[:4096 * 4096] = origin_wt['module.fc2.weight'].reshape(-1).abs()
glb_fc[-4096000:] = origin_wt['module.fc3.weight'].reshape(-1).abs()
glb_fc, _ = glb_fc.sort()
glb_thres_fc = glb_fc[-13045760]

fc_cluster = 8

origin_fc2 = origin_wt[name_fc2]
o_n, i_n = origin_wt[name_fc2].shape[0], origin_wt[name_fc2].shape[1]
num_clust = o_n // fc_cluster
tmp_weight = origin_wt[name_fc2].reshape(-1).abs()
mask = torch.tensor(tmp_weight.gt(glb_thres_fc))
local_rate = 1 - mask.sum() / (4096 * 4096)
print('fc2 PR :', local_rate)
PI = int(4096 * local_rate)
if (PI % 8) >= (8 / 2):
    PI += (8 - PI % 8)
else:
    PI = PI - PI % 8
print('fc2 PI :', PI)
tmp_weight = tmp_weight.reshape(num_clust, fc_cluster, -1).sum(dim=1)
for i in range(num_clust):
    _, sorted_idx = tmp_weight[i].sort()
    prune_idx = sorted_idx[:PI]
    origin_fc2[i * fc_cluster : (i + 1) * fc_cluster, prune_idx] = 0


origin_fc3 = origin_wt[name_fc3]
o_n, i_n = origin_wt[name_fc3].shape[0], origin_wt[name_fc3].shape[1]
num_clust = o_n // fc_cluster
tmp_weight = origin_fc3.reshape(-1).abs()
mask = torch.tensor(tmp_weight.gt(glb_thres_fc))
local_rate = 1 - mask.sum() / 4096000
print('fc3 PR :', local_rate)
PI = int(4096 * local_rate)
if (PI % 8) >= (8 / 2):
    PI += (8 - PI % 8)
else:
    PI = PI - PI % 8
print('fc3 PI :', PI)
tmp_weight = tmp_weight.reshape(num_clust, fc_cluster, -1).sum(dim=1)
for i in range(num_clust):
    _, sorted_idx = tmp_weight[i].sort()
    prune_idx = sorted_idx[:PI]
    origin_fc3[i * fc_cluster : (i + 1) * fc_cluster, prune_idx] = 0


idx_fc2 = torch.ones(weight[name_fc2].shape).type(torch.cuda.FloatTensor)
mask_p_fc2 = weight[name_fc2] != 0
mask_o_fc2 = origin_fc2 != 0
idx_p_fc2 = idx_fc2 * mask_p_fc2
idx_o_fc2 = idx_fc2 * mask_o_fc2
idx_fc2 = idx_o_fc2 + idx_p_fc2
idx_new_fc2 = idx_fc2 == 1.0
origin_fc2 = nn.init.xavier_uniform_(origin_fc2) / 10
origin_fc2 *= idx_new_fc2

weight[name_fc2] += origin_fc2


idx_fc3 = torch.ones(weight[name_fc3].shape).type(torch.cuda.FloatTensor)
mask_p_fc3 = weight[name_fc3] != 0
mask_o_fc3 = origin_fc3 != 0
idx_p_fc3 = idx_fc3 * mask_p_fc3
idx_o_fc3 = idx_fc3 * mask_o_fc3
idx_fc3 = idx_o_fc3 + idx_p_fc3
idx_new_fc3 = idx_fc3 == 1.0
origin_fc3 = nn.init.xavier_uniform_(origin_fc3) / 10
origin_fc3 *= idx_new_fc3

weight[name_fc3] += origin_fc3


torch.save(weight, os.path.join(args.save, 'VGG16_unlock_FC_2560.pth'))