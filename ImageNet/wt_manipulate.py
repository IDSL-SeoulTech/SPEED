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

total=0
#weights = torch.load(path)
#weight = weights['weight']
weight = torch.load(path)
new_weight = {}
cluster_size = 16

for key in list(weight.keys()):
    
    if key.find('features.0.') > 0:        
        if key.endswith('weight'):
            name = 'module.layer1.0.conv1.weight'
        elif key.endswith('bias'):
            name = 'module.layer1.0.conv1.bias'
               
        new_weight[name] = weight[key].clone()
    
    elif key.find('features.2.') > 0:        
        if key.endswith('weight'):
            N, C, H, W = weight[key].shape[0], weight[key].shape[1], weight[key].shape[2], weight[key].shape[3]
            cluster_num = N // cluster_size
            fg_wt = torch.zeros(N, C // cluster_num, H, W).type(torch.cuda.FloatTensor)
            name = 'module.layer1.0.conv2.weight'
            name2 = 'module.layer1.0.fg_conv2.weight'
            print('fg_wt :', fg_wt.shape)
            fg_wt = nn.init.xavier_uniform(fg_wt)
        elif key.endswith('bias'):
            name = 'module.layer1.0.conv2.bias'
            name2 = 'module.layer1.0.fg_conv2.bias'
            fg_wt = torch.zeros(weight[key].shape).type(torch.cuda.FloatTensor)
               
        new_weight[name] = weight[key].clone()
        new_weight[name2] = fg_wt.clone()

    elif key.find('features.5.') > 0:        
        if key.endswith('weight'):
            N, C, H, W = weight[key].shape[0], weight[key].shape[1], weight[key].shape[2], weight[key].shape[3]
            cluster_num = N // cluster_size
            fg_wt = torch.zeros(N, C // cluster_num, H, W).type(torch.cuda.FloatTensor)
            name = 'module.layer2.0.conv1.weight'
            name2 = 'module.layer2.0.fg_conv1.weight'
            fg_wt = nn.init.xavier_uniform(fg_wt)
        elif key.endswith('bias'):
            name = 'module.layer2.0.conv1.bias'
            name2 = 'module.layer2.0.fg_conv1.bias'
            fg_wt = torch.zeros(weight[key].shape).type(torch.cuda.FloatTensor)
               
        new_weight[name] = weight[key].clone()
        new_weight[name2] = fg_wt.clone()

    elif key.find('features.7.') > 0:        
        if key.endswith('weight'):
            N, C, H, W = weight[key].shape[0], weight[key].shape[1], weight[key].shape[2], weight[key].shape[3]
            cluster_num = N // cluster_size
            fg_wt = torch.zeros(N, C // cluster_num, H, W).type(torch.cuda.FloatTensor)
            name = 'module.layer2.0.conv2.weight'
            name2 = 'module.layer2.0.fg_conv2.weight'
            fg_wt = nn.init.xavier_uniform(fg_wt)
        elif key.endswith('bias'):
            name = 'module.layer2.0.conv2.bias'
            name2 = 'module.layer2.0.fg_conv2.bias'
            fg_wt = torch.zeros(weight[key].shape).type(torch.cuda.FloatTensor)
               
        new_weight[name] = weight[key].clone()
        new_weight[name2] = fg_wt.clone()

    elif key.find('features.10.') > 0:        
        if key.endswith('weight'):
            N, C, H, W = weight[key].shape[0], weight[key].shape[1], weight[key].shape[2], weight[key].shape[3]
            cluster_num = N // cluster_size
            fg_wt = torch.zeros(N, C // cluster_num, H, W).type(torch.cuda.FloatTensor)
            name = 'module.layer3.0.conv1.weight'
            name2 = 'module.layer3.0.fg_conv1.weight'
            fg_wt = nn.init.xavier_uniform(fg_wt)
        elif key.endswith('bias'):
            name = 'module.layer3.0.conv1.bias'
            name2 = 'module.layer3.0.fg_conv1.bias'
            fg_wt = torch.zeros(weight[key].shape).type(torch.cuda.FloatTensor)
               
        new_weight[name] = weight[key].clone()
        new_weight[name2] = fg_wt.clone()
    
    elif key.find('features.12.') > 0:        
        if key.endswith('weight'):
            N, C, H, W = weight[key].shape[0], weight[key].shape[1], weight[key].shape[2], weight[key].shape[3]
            cluster_num = N // cluster_size
            fg_wt = torch.zeros(N, C // cluster_num, H, W).type(torch.cuda.FloatTensor)
            name = 'module.layer3.0.conv2.weight'
            name2 = 'module.layer3.0.fg_conv2.weight'
            fg_wt = nn.init.xavier_uniform(fg_wt)
        elif key.endswith('bias'):
            name = 'module.layer3.0.conv2.bias'
            name2 = 'module.layer3.0.fg_conv2.bias'
            fg_wt = torch.zeros(weight[key].shape).type(torch.cuda.FloatTensor)
               
        new_weight[name] = weight[key].clone()
        new_weight[name2] = fg_wt.clone()
        
    elif key.find('features.14.') > 0:        
        if key.endswith('weight'):
            N, C, H, W = weight[key].shape[0], weight[key].shape[1], weight[key].shape[2], weight[key].shape[3]
            cluster_num = N // cluster_size
            fg_wt = torch.zeros(N, C // cluster_num, H, W).type(torch.cuda.FloatTensor)
            name = 'module.layer3.0.conv3.weight'
            name2 = 'module.layer3.0.fg_conv3.weight'
            fg_wt = nn.init.xavier_uniform(fg_wt)
        elif key.endswith('bias'):
            name = 'module.layer3.0.conv3.bias'
            name2 = 'module.layer3.0.fg_conv3.bias'
            fg_wt = torch.zeros(weight[key].shape).type(torch.cuda.FloatTensor)
               
        new_weight[name] = weight[key].clone()
        new_weight[name2] = fg_wt.clone()

    elif key.find('features.17.') > 0:        
        if key.endswith('weight'):
            N, C, H, W = weight[key].shape[0], weight[key].shape[1], weight[key].shape[2], weight[key].shape[3]
            cluster_num = N // cluster_size
            fg_wt = torch.zeros(N, C // cluster_num, H, W).type(torch.cuda.FloatTensor)
            name = 'module.layer4.0.conv1.weight'
            name2 = 'module.layer4.0.fg_conv1.weight'
            fg_wt = nn.init.xavier_uniform(fg_wt)
        elif key.endswith('bias'):
            name = 'module.layer4.0.conv1.bias'
            name2 = 'module.layer4.0.fg_conv1.bias'
            fg_wt = torch.zeros(weight[key].shape).type(torch.cuda.FloatTensor)
               
        new_weight[name] = weight[key].clone()
        new_weight[name2] = fg_wt.clone()
    
    elif key.find('features.19.') > 0:        
        if key.endswith('weight'):
            N, C, H, W = weight[key].shape[0], weight[key].shape[1], weight[key].shape[2], weight[key].shape[3]
            cluster_num = N // cluster_size
            fg_wt = torch.zeros(N, C // cluster_num, H, W).type(torch.cuda.FloatTensor)
            name = 'module.layer4.0.conv2.weight'
            name2 = 'module.layer4.0.fg_conv2.weight'
            fg_wt = nn.init.xavier_uniform(fg_wt)
        elif key.endswith('bias'):
            name = 'module.layer4.0.conv2.bias'
            name2 = 'module.layer4.0.fg_conv2.bias'
            fg_wt = torch.zeros(weight[key].shape).type(torch.cuda.FloatTensor)
               
        new_weight[name] = weight[key].clone()
        new_weight[name2] = fg_wt.clone()

    elif key.find('features.21.') > 0:        
        if key.endswith('weight'):
            N, C, H, W = weight[key].shape[0], weight[key].shape[1], weight[key].shape[2], weight[key].shape[3]
            cluster_num = N // cluster_size
            fg_wt = torch.zeros(N, C // cluster_num, H, W).type(torch.cuda.FloatTensor)
            name = 'module.layer4.0.conv3.weight'
            name2 = 'module.layer4.0.fg_conv3.weight'
            fg_wt = nn.init.xavier_uniform(fg_wt)
        elif key.endswith('bias'):
            name = 'module.layer4.0.conv3.bias'
            name2 = 'module.layer4.0.fg_conv3.bias'
            fg_wt = torch.zeros(weight[key].shape).type(torch.cuda.FloatTensor)
               
        new_weight[name] = weight[key].clone()
        new_weight[name2] = fg_wt.clone()

    elif key.find('features.24.') > 0:        
        if key.endswith('weight'):
            N, C, H, W = weight[key].shape[0], weight[key].shape[1], weight[key].shape[2], weight[key].shape[3]
            cluster_num = N // cluster_size
            fg_wt = torch.zeros(N, C // cluster_num, H, W).type(torch.cuda.FloatTensor)
            name = 'module.layer5.0.conv1.weight'
            name2 = 'module.layer5.0.fg_conv1.weight'
            fg_wt = nn.init.xavier_uniform(fg_wt)
        elif key.endswith('bias'):
            name = 'module.layer5.0.conv1.bias'
            name2 = 'module.layer5.0.fg_conv1.bias'
            fg_wt = torch.zeros(weight[key].shape).type(torch.cuda.FloatTensor)
               
        new_weight[name] = weight[key].clone()
        new_weight[name2] = fg_wt.clone()

    elif key.find('features.26.') > 0:        
        if key.endswith('weight'):
            N, C, H, W = weight[key].shape[0], weight[key].shape[1], weight[key].shape[2], weight[key].shape[3]
            cluster_num = N // cluster_size
            fg_wt = torch.zeros(N, C // cluster_num, H, W).type(torch.cuda.FloatTensor)
            name = 'module.layer5.0.conv2.weight'
            name2 = 'module.layer5.0.fg_conv2.weight'
            fg_wt = nn.init.xavier_uniform(fg_wt)
        elif key.endswith('bias'):
            name = 'module.layer5.0.conv2.bias'
            name2 = 'module.layer5.0.fg_conv2.bias'
            fg_wt = torch.zeros(weight[key].shape).type(torch.cuda.FloatTensor)
               
        new_weight[name] = weight[key].clone()
        new_weight[name2] = fg_wt.clone()

    elif key.find('features.28.') > 0:        
        if key.endswith('weight'):
            N, C, H, W = weight[key].shape[0], weight[key].shape[1], weight[key].shape[2], weight[key].shape[3]
            cluster_num = N // cluster_size
            fg_wt = torch.zeros(N, C // cluster_num, H, W).type(torch.cuda.FloatTensor)
            name = 'module.layer5.0.conv3.weight'
            name2 = 'module.layer5.0.fg_conv3.weight'
            fg_wt = nn.init.xavier_uniform(fg_wt)
        elif key.endswith('bias'):
            name = 'module.layer5.0.conv3.bias'
            name2 = 'module.layer5.0.fg_conv3.bias'
            fg_wt = torch.zeros(weight[key].shape).type(torch.cuda.FloatTensor)
               
        new_weight[name] = weight[key].clone()
        new_weight[name2] = fg_wt.clone()
    
    else:
        new_weight[key] = weight[key].clone()

torch.save(new_weight, os.path.join(args.save, 'VGG16_GC.pth'))

print()
print('Finished')
print()