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

# weight['module.classifier.0.weight'] = torch.zeros([1000, 512]).type(torch.cuda.FloatTensor)
# nn.init.xavier_uniform_(weight['module.classifier.0.weight'])
# weight['module.classifier.0.bias'] = torch.zeros([1000]).type(torch.cuda.FloatTensor)
# # nn.init.zeros_(weight['module.classifier.0.bias'])

# weight['module.classifier.3.weight'] = torch.zeros([1000, 1000]).type(torch.cuda.FloatTensor)
# nn.init.xavier_uniform_(weight['module.classifier.3.weight'])
# weight['module.classifier.3.bias'] = torch.zeros([1000]).type(torch.cuda.FloatTensor)
# # nn.init.zeros_(weight['module.classifier.3.bias'])

# weight['module.classifier.6.weight'] = torch.zeros([1000, 1000]).type(torch.cuda.FloatTensor)
# nn.init.xavier_uniform_(weight['module.classifier.6.weight'])
# weight['module.classifier.6.bias'] = torch.zeros([1000]).type(torch.cuda.FloatTensor)
# # nn.init.zeros_(weight['module.classifier.6.bias'])

weight['module.layer1.0.conv1.weight'] = weight['module.features.0.weight']
weight.pop('module.features.0.weight')
weight['module.layer1.0.conv1.bias'] = weight['module.features.0.bias']
weight.pop('module.features.0.bias')

weight['module.layer1.0.conv2.weight'] = weight['module.features.2.weight']
weight.pop('module.features.2.weight')     
weight['module.layer1.0.conv2.bias'] = weight['module.features.2.bias']
weight.pop('module.features.2.bias')


weight['module.layer2.0.conv1.weight'] = weight['module.features.5.weight']
weight.pop('module.features.5.weight')
weight['module.layer2.0.conv1.bias'] = weight['module.features.5.bias']
weight.pop('module.features.5.bias')

weight['module.layer2.0.conv2.weight'] = weight['module.features.7.weight']
weight.pop('module.features.7.weight')     
weight['module.layer2.0.conv2.bias'] = weight['module.features.7.bias']
weight.pop('module.features.7.bias')


weight['module.layer3.0.conv1.weight'] = weight['module.features.10.weight']
weight.pop('module.features.10.weight')
weight['module.layer3.0.conv1.bias'] = weight['module.features.10.bias']
weight.pop('module.features.10.bias')

weight['module.layer3.0.conv2.weight'] = weight['module.features.12.weight']
weight.pop('module.features.12.weight')     
weight['module.layer3.0.conv2.bias'] = weight['module.features.12.bias']
weight.pop('module.features.12.bias')

weight['module.layer3.0.conv3.weight'] = weight['module.features.14.weight']
weight.pop('module.features.14.weight')     
weight['module.layer3.0.conv3.bias'] = weight['module.features.14.bias']
weight.pop('module.features.14.bias')


weight['module.layer4.0.conv1.weight'] = weight['module.features.17.weight']
weight.pop('module.features.17.weight')
weight['module.layer4.0.conv1.bias'] = weight['module.features.17.bias']
weight.pop('module.features.17.bias')

weight['module.layer4.0.conv2.weight'] = weight['module.features.19.weight']
weight.pop('module.features.19.weight')     
weight['module.layer4.0.conv2.bias'] = weight['module.features.19.bias']
weight.pop('module.features.19.bias')

weight['module.layer4.0.conv3.weight'] = weight['module.features.21.weight']
weight.pop('module.features.21.weight')     
weight['module.layer4.0.conv3.bias'] = weight['module.features.21.bias']
weight.pop('module.features.21.bias')


weight['module.layer5.0.conv1.weight'] = weight['module.features.24.weight']
weight.pop('module.features.24.weight')
weight['module.layer5.0.conv1.bias'] = weight['module.features.24.bias']
weight.pop('module.features.24.bias')

weight['module.layer5.0.conv2.weight'] = weight['module.features.26.weight']
weight.pop('module.features.26.weight')     
weight['module.layer5.0.conv2.bias'] = weight['module.features.26.bias']
weight.pop('module.features.26.bias')

weight['module.layer5.0.conv3.weight'] = weight['module.features.28.weight']
weight.pop('module.features.28.weight')     
weight['module.layer5.0.conv3.bias'] = weight['module.features.28.bias']
weight.pop('module.features.28.bias')

torch.save(weight, os.path.join(args.save, 'VGG16_4096_DS.pth'))

print()
print('Finished')
print()