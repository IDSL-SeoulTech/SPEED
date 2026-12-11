import torch, torchvision
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.resnet import Bottleneck
import numpy as np
from itertools import product
from math import sqrt
from typing import List
from collections import defaultdict

import torch.backends.cudnn as cudnn
import argparse
import datetime
import os
from torch.autograd import Variable
from torchvision import datasets, transforms
import pandas as pd
import matplotlib.pyplot as plt


parser = argparse.ArgumentParser(description='Prune Yolact')

parser.add_argument('--path', default='weights/', help='Directory for load weight.')
parser.add_argument('--path2', default='weights/', help='Directory for load weight.')
parser.add_argument('--path3', default='weights/', help='Directory for load weight.')
parser.add_argument('--save', default='figure/', type=str, metavar='PATH', help='path to save pruned model (default : pruned_weights/')
parser.add_argument('--fnum', default=0, type=int, help = '1 : mode 1by1 Conv and 3by3 \n0 : Prune all layers')
args = parser.parse_args()

torch.cuda.current_device()


use_jit = torch.cuda.device_count() <= 1
if not use_jit:
    print('Multiple GPUs detected! Turning off JIT.')

ScriptModuleWrapper = torch.jit.ScriptModule if use_jit else nn.Module
script_method_wrapper = torch.jit.script_method if use_jit else lambda fn, _rcn=None: fn


# 전역 폰트 사이즈 설정
plt.rcParams.update({'font.size': 14})

# 사용할 weight 파일 경로와 label, 색상을 리스트에 저장
paths = [args.path, args.path2, args.path3]
labels = ['Vanilla', 'AKM Training 1', 'AKM Training 2']
colors = ['blue', 'green', 'orange']  # 각 파일별 선 색상

# 공통 변수: 특정 layer의 key, 특정 filter index, 그룹 크기
layer_key = 'backbone.layers1.1.conv1.weight'
vanilla_key = 'backbone.layers.1.1.conv1.weight'
filter_idx = args.fnum
group_size = 16

plt.figure(figsize=(10, 6))

# for 문을 돌면서 각 weight 파일에 대해 처리
for i, p in enumerate(paths):
    weights = torch.load(p)
    if i == 0:
        data = weights[vanilla_key]  # shape: [N, C, H, W]
    else:
        data = weights[layer_key]  # shape: [N, C, H, W]
    # 특정 filter 선택 (예: 0번 filter)
    filter_data = data[filter_idx]  # shape: [C, H, W]
    
    # 각 kernel(입력 채널)별 L1 norm 계산
    l1_norms = filter_data.abs().view(filter_data.shape[0], -1).sum(dim=1)
    l1_norms = l1_norms.cpu().detach().numpy()
    
    num_kernels = len(l1_norms)
    num_groups = int(np.ceil(num_kernels / group_size))
    
    grouped_norms = []
    group_indices = []  # 각 그룹의 시작 index (0, 16, 32, …)
    for j in range(num_groups):
        start = j * group_size
        end = min((j + 1) * group_size, num_kernels)
        group_sum = l1_norms[start:end].sum()  # 그룹 내 kernel들의 L1 norm 합계
        grouped_norms.append(group_sum)
        group_indices.append(start)
    
    grouped_norms = np.array(grouped_norms)
    group_indices = np.array(group_indices)
    
    # FG: 해당 weight 파일에서 filter의 kernel 개수를 group_size로 나눈 값
    FG = filter_idx // group_size

    # 꺾은 선형 그래프로 플롯 (각 파일별 선은 지정한 색상과 원형 마커로 표시)
    plt.plot(group_indices, grouped_norms, marker='o', linestyle='-', color=colors[i], label=labels[i])
    # FG 그룹 표시: 해당 점만 빨간색 마커로 오버플로팅 (범례에는 label 없이 표시)
    plt.plot(group_indices[FG], grouped_norms[FG], marker='o', markersize=7, linestyle='None', color='red')

# 축, 범례, 타이틀 등 폰트 사이즈 조정
plt.xlabel('Kernel Group Start Index', fontsize=16)
plt.ylabel('Summed L1 Norm', fontsize=16)
plt.title(f'Grouped L1 Norm of {filter_idx}-th Filter (Groups of {group_size} Kernels)', fontsize=18)
plt.xticks(group_indices, labels=[f'{x}' for x in group_indices], fontsize=14)
plt.yticks(fontsize=14)
# plt.ylim(0, 8.0)  # y축 최대값 5.5 고정
plt.legend()

plt.savefig(os.path.join(args.save, f'Layer1.1 CONV1 WT F{filter_idx} Grouped Kernel L1 Norm.png'))
plt.show()