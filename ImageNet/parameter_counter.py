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
parser.add_argument('--mode', default=0, type=int)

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
actual_3x3 = 0
actual_1x1 = 0
total = 0
actual = 0
state_dict = torch.load(path)

#BN weight & bias
if args.mode==1:
  for key in list(state_dict.keys()):
    if key.endswith('num_batches_tracked'):
      pass
    elif key.endswith('weight') and ((key.find('conv1')>0) or (key.find('conv3')>0)) and key.startswith('module.layer'):
      total += state_dict[key].shape[0] * state_dict[key].shape[1]
      actual += (state_dict[key].view(-1) == 0).sum()
    elif key.endswith('weight') and (key.find('conv2')>0):
      total += state_dict[key].shape[0] * state_dict[key].shape[1] * state_dict[key].shape[2] * state_dict[key].shape[3]
      actual += (state_dict[key].view(-1) == 0).sum()
    elif key.startswith('module.conv1.weight'):
      total += state_dict[key].shape[0] * state_dict[key].shape[1] * state_dict[key].shape[2] * state_dict[key].shape[3]
      actual += (state_dict[key].view(-1) == 0).sum()
    elif key.endswith('downsample.0.weight'):
      total += state_dict[key].shape[0] * state_dict[key].shape[1]
      actual += (state_dict[key].view(-1) == 0).sum()
    elif key.find('downsample')>0:
      total += state_dict[key].shape[0]
      actual += (state_dict[key].view(-1) == 0).sum()
    elif key.endswith('fc.weight'):
      total += state_dict[key].shape[0] * state_dict[key].shape[1]
      actual += (state_dict[key].view(-1) == 0).sum()
    elif key.endswith('fc.bias'):
      total += state_dict[key].shape[0]
      actual += (state_dict[key].view(-1) == 0).sum()
    elif key.find('bn')>0 and ((key.find('weight')>0) or (key.find('bias')>0)):
      total += state_dict[key].shape[0]
      actual += (state_dict[key].view(-1) == 0).sum()
      
  print('total parameters num :', total)
  print('remained paramters num :', int(total - actual))
  print('pruned ratio :', '%.1f' %((actual/total)*100), '%')

#Excep FC          
elif args.mode==2:
  for key in list(state_dict.keys()):
    if key.endswith('num_batches_tracked'):
      pass
    elif key.endswith('weight') and ((key.find('conv1')>0) or (key.find('conv3')>0)) and key.startswith('module.layer'):
      total += state_dict[key].shape[0] * state_dict[key].shape[1]
      actual += (state_dict[key].view(-1) == 0).sum()
    elif key.endswith('weight') and (key.find('conv2')>0):
      total += state_dict[key].shape[0] * state_dict[key].shape[1] * state_dict[key].shape[2] * state_dict[key].shape[3]
      actual += (state_dict[key].view(-1) == 0).sum()
    elif key.startswith('module.conv1.weight'):
      total += state_dict[key].shape[0] * state_dict[key].shape[1] * state_dict[key].shape[2] * state_dict[key].shape[3]
      actual += (state_dict[key].view(-1) == 0).sum()
    elif key.endswith('downsample.0.weight'):
      total += state_dict[key].shape[0] * state_dict[key].shape[1]
      actual += (state_dict[key].view(-1) == 0).sum()
    elif key.find('downsample')>0:
      total += state_dict[key].shape[0]
      actual += (state_dict[key].view(-1) == 0).sum()
    elif key.find('bn')>0:
      total += state_dict[key].shape[0]
      actual += (state_dict[key].view(-1) == 0).sum()
      
  print('total parameters num :', total)
  print('remained paramters num :', int(total - actual))
  print('pruned ratio :', '%.1f' %((actual/total)*100), '%')
  
  
#Except BN Parameters
elif args.mode==3:
  for key in list(state_dict.keys()):
    if (key.find('bn')>0) or (key.find('bias')>0):
      pass
    else:
      total += state_dict[key].view(-1).shape[0]
      actual += (state_dict[key].view(-1) == 0).sum()
  
  print('total parameters num :', total)
  print('remained paramters num :', int(total - actual))
  print('pruned ratio :', '%.1f' %((actual/total)*100), '%')


#Whole Parameters
elif args.mode==4:
    total_cnn = 0
    total_fc = 4096*25089+4096*4097+1000*4097
    remain_cnn = 0
    remain_fc = 0
    for key in list(state_dict.keys()):
        if 'conv' in key:
            total_cnn += state_dict[key].view(-1).shape[0]
            remain_cnn += (state_dict[key].view(-1) != 0).sum()
        elif 'fc' in key:
            # total_fc += state_dict[key].view(-1).shape[0]
            remain_fc += (state_dict[key].view(-1) != 0).sum()
    
  
    print('total parameters num :', total_fc + total_cnn)
    print('remained paramters num :', int(remain_fc + remain_cnn))
    print('pruned ratio :', '%.2f' %((1 - (remain_cnn + remain_fc)/(total_fc + total_cnn))*100), '%')
    print('CNN total / remain / PR (%) :', total_cnn, '\t/', int(remain_cnn), '\t/','%.2f' %((1 - remain_cnn/total_cnn)*100), '%')
    print('FC  total / remain / PR (%) :', total_fc, '\t/', int(remain_fc), '\t/','%.2f' %((1 - remain_fc/total_fc)*100), '%')
    

#Whole Parameters
else:
    for key in list(state_dict.keys()):
      if key.endswith('num_batches_tracked'):
          pass
      elif key.find('classifier') > 0:
          pass
      else:
          total += state_dict[key].view(-1).shape[0]
          actual += (state_dict[key].view(-1) == 0).sum()
  
    print('total parameters num :', total)
    print('remained paramters num :', int(total - actual))
    print('pruned ratio :', '%.1f' %((actual/total)*100), '%')

  

print()
print('Finished')
print()