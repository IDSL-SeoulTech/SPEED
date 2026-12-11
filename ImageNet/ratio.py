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
parser.add_argument('--mode', default=2, type=int)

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

total_3x3 = 0
total_1x1 = 0
total = 0
actual_3x3 = 0
actual_1x1 = 0
actual = 0
state_dict = torch.load(path)

for key in list(state_dict.keys()):
  if key.endswith('weight'):
     layer_total = state_dict[key].reshape(-1).shape[0]
     layer_remain = (state_dict[key].reshape(-1) != 0).sum()
     K_C = state_dict[key].shape[1]
     print(key, '\t', '%.2f' %((1 - layer_remain/layer_total)*100), '%')


  

# actual_1x1 = int(actual_1x1)
# actual_3x3 = int(actual_3x3)
# actual = int(actual)
# total = int(total)
# print('total 3by3 :', total_3x3)
# print('total 1by1 :', total_1x1)
# print('total :', total)

# print('actual 1by1 :', actual_1x1, '\tpruning ratio :', '%.1f' %((actual_1x1/total_1x1)*100),'%')
# print('actual 3by3 :', actual_3x3, '\tpruning ratio :', '%.1f' %((actual_3x3/total_3x3)*100),'%')
# print('actual :', actual, '\tpruning ratio :', '%.1f' %((actual/total)*100),'%')
# print()
print('Finished')
print()