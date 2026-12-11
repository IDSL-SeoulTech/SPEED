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
parser.add_argument('--save', default='weights/', help='Directory for load weight.')
parser.add_argument('--mode', default=1, type=int, help = '1 : mode 1by1 Conv and 3by3 \n0 : Prune all layers')
parser.add_argument('--name', default='50',type=str)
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

total=0
#weights = torch.load(path)
#state_dict = weights['state_dict']
weight = torch.load(path)
cluster_size = 16

#ResNet-50
if args.mode == 1:
    for key in list(weight.keys()):
        if key.startswith('module.layer1.0.conv1.'):
            pass
        else:
            if key.find('conv') > 0 and key.startswith('module.layer') and key.endswith('weight'):
                N, C, H, W = weight[key].shape[0], weight[key].shape[1], weight[key].shape[2], weight[key].shape[3] 
                ## Find Mask ##
                mask = weight[key] != 0
                print(key, '\n', mask[0,0:2,:,:])
                loc_conv = key.find('conv')
                name = key[:loc_conv] + 'fg_' + key[loc_conv:]
                fg_a_conv_wt = torch.zeros(N, C, H, W).type(torch.cuda.FloatTensor)
                fg_a_conv_wt = nn.init.xavier_uniform_(fg_a_conv_wt) / 1000
                fg_a_conv_wt *= mask
                weight[name] = fg_a_conv_wt.clone()
            
            elif key.find('conv') > 0 and key.startswith('module.layer') and key.endswith('bias'):
                N= weight[key].shape[0]
                loc_conv = key.find('conv')
                name = key[:loc_conv] + 'fg_' + key[loc_conv:]
                fg_a_conv_wt = torch.zeros(N).type(torch.cuda.FloatTensor)
                weight[name] = fg_a_conv_wt.clone()

    torch.save(weight, os.path.join(args.save, 'VGG16_FG_FT_WT.pth'))


###################
#### VGG16 FT #####
###################
elif args.mode == 2:
    for key in list(weight.keys()):
        if 'module.layer1.0.conv1.weight' in key:
            pass

        elif 'conv' in key and key.endswith('weight'):
            N, C, H, W = weight[key].shape[0], weight[key].shape[1], weight[key].shape[2], weight[key].shape[3] 
            ## Find Mask ##
            mask = weight[key] != 0
            print(key, '\n', mask[0,0:2,:,:])

            loc = key.find('0.conv') + 2
            name = key[:loc] + 'fg_' + key[loc:]
            print(name)
            fg_a_conv_wt = torch.zeros(N, C, H, W).type(torch.cuda.FloatTensor)
            fg_a_conv_wt = nn.init.xavier_uniform_(fg_a_conv_wt) / 1000
            fg_a_conv_wt *= mask
            # print('fg_a_conv_wt \n', fg_a_conv_wt[0, 0:2, :, :])
            # scale_factor = weight[key].abs().sum().mean() / fg_a_conv_wt.abs().sum().mean()
            # fg_a_conv_wt *= scale_factor
            # if key.endswith('conv3.weight'):
            #     print(name, 'CN :', cluster_num, fg_a_conv_wt.shape)
            # weight[name] = nn.init.xavier_uniform_(fg_a_conv_wt)
            weight[name] = fg_a_conv_wt.clone()
        
        elif 'fc2.weight' in key:
            o_N, i_N = weight[key].shape[0], weight[key].shape[1] 
            mask = weight[key] != 0
            print(key, '\n', mask[0,0:2])
            name = 'module.fg_fc2.weight'
            wt = weight[key].clone()
            fg_a_fc_wt = torch.zeros(o_N, i_N).type(torch.cuda.FloatTensor)
            fg_a_fc_wt = nn.init.xavier_uniform_(fg_a_fc_wt) / 100
            fg_a_fc_wt *= mask
            weight[name] = fg_a_fc_wt
        
        elif 'fc3.weight' in key:
            o_N, i_N = weight[key].shape[0], weight[key].shape[1] 
            mask = weight[key] != 0
            print(key, '\n', mask[0,0:2])
            name = 'module.fg_fc3.weight'
            wt = weight[key].clone()
            fg_a_fc_wt = torch.zeros(o_N, i_N).type(torch.cuda.FloatTensor)
            fg_a_fc_wt = nn.init.xavier_uniform_(fg_a_fc_wt) / 100
            fg_a_fc_wt *= mask
            weight[name] = fg_a_fc_wt


    torch.save(weight, os.path.join(args.save, 'VGG16_4096_FG_FT_WT.pth'))

print()
print('Finished')
print()