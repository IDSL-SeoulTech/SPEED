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
args = parser.parse_args()


path = args.path
print('path :', path)

total=0
#weights = torch.load(path)
#weight = weights['weight']
weight = torch.load(path)
g_size = 8

for key in list(weight.keys()):
    if key.find('conv') > 0 and key.startswith('module.layer'):
        N, C = weight[key].shape[0], weight[key].shape[1]
        g_num = N // g_size
        eh_C = C // g_size
        print(key)
        for i in range(g_num):
            LS_kernel = weight[key][i * g_size : (i + 1) * g_size, i * eh_C : (i + 1) * g_size].clone()
            total_num = LS_kernel.reshape(-1).shape[0]
            pruned_num = (LS_kernel.view(-1) == 0).sum()
            print('LS kernel PR :', '%.2f' %((pruned_num/total_num) * 100), '%')
        print()

print()
print('Finished')
print()