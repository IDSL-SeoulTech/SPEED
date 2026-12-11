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
parser.add_argument('--cluster_size', default=16, type=int, help = '8 : mode 1by1 Conv and 3by3 \n0 : Prune all layers')
parser.add_argument('--save', default='pruned/', type=str, metavar='PATH', help='path to save pruned model (default : pruned_weights/')
parser.add_argument('--mode', default=1, type=int, help = '1 : mode 1by1 Conv and 3by3 \n0 : Prune all layers')
parser.add_argument('--name', default='18',type=str)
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

if args.mode == 1:
    c_size = args.cluster_size
    for key in list(weight.keys()):
        if key.find('.fg_conv') > 0 and key.startswith('module.layer') and key.endswith('weight'):
            N, C = weight[key].shape[0], weight[key].shape[1]
            cluster_num = N // c_size
            loc_fg = key.find('fg_')
            name = key[:loc_fg] + key[loc_fg + 3 :]
            wt = weight[name].clone()
            enh_wt = weight[key].clone()
            enh_C = enh_wt.shape[1]

            print(key, '-> \t', name)
            for i in range(cluster_num):
                wt[i * c_size : (i + 1) * c_size, i * enh_C : (i + 1) * enh_C] += enh_wt[i * c_size : (i + 1) * c_size]
            
            new_weight.pop(name)
            new_weight[name] = wt.clone()
        
        elif key.find('.fg_conv') > 0 and key.startswith('module.layer') and key.endswith('bias'):
            loc_fg = key.find('fg_')
            name = key[:loc_fg] + key[loc_fg + 3 :]
            wt = weight[name].clone()
            enh_wt = weight[key].clone()
            print(key, '-> \t', name)
            wt += enh_wt
            
            new_weight.pop(name)
            new_weight[name] = wt.clone()
        
        else:
            print(key)
            new_weight[key] = weight[key].clone()

        torch.save(new_weight, os.path.join(args.save, 'VGG16_Merge_L1S.pth'))


elif args.mode == 2:
    c_size = args.cluster_size
    for key in list(weight.keys()):
        if (key.find('.po_conv1') > 0 or key.find('.po_conv3') > 0) and key.startswith('module.layer'):
            N, C = weight[key].shape[0], weight[key].shape[1]
            cluster_num = N // c_size
            name = key[:-15] + key[-12:]
            wt = weight[name].clone()
            enh_wt = weight[key].clone()
            enh_C = enh_wt.shape[1]

            print(key, '-> \t', name)
            for i in range(cluster_num):
                wt[i * c_size : (i + 1) * c_size, i * enh_C : (i + 1) * enh_C] += enh_wt[i * c_size : (i + 1) * c_size]
            
            new_weight[name] = wt.clone()
        
        elif key.find('.po_conv2') > 0 and key.startswith('module.layer'):
            N, C = weight[key].shape[0], weight[key].shape[1]
            cluster_num = N // c_size
            name = key[:-15] + key[-12:]
            wt = weight[name].clone()
            enh_wt = weight[key].clone()
            enh_C = enh_wt.shape[1]

            print(key, '-> \t', name)
            for i in range(cluster_num):
                wt[i * c_size : (i + 1) * c_size, i * enh_C : (i + 1) * enh_C] += enh_wt[i * c_size : (i + 1) * c_size] / 9
            
            new_weight[name] = wt.clone()
        
        elif key.endswith('dwconv.weight'):
            N, C = weight[key].shape[0], weight[key].shape[1]
            c_num = N // c_size
            wt = weight[key].clone()
            enh_name = key[:16] + 'dw_po_conv.weight'
            enh_wt = weight[enh_name].clone()
            enh_C = enh_wt.shape[1]

            name = key[:16] + 'downsample.0.weight'
            
            print(key, '-> \t', name)
            print('N :', N, 'C :', C, 'c_num :', c_num, '\n')
            for i in range(c_num):
                wt[i * c_size : (i + 1) * c_size, i * enh_C : (i + 1) * enh_C] += enh_wt[i * c_size : (i + 1) * c_size]
            new_weight[name] = wt.clone()
        
        elif key.find('dwbn') > 0:
            name = key[:16] + 'downsample.1' + key[20:]
            new_weight[name] = weight[key].clone()
            print(name)

        elif key.find('.bn') > 0:
            new_weight[key] = weight[key].clone()
            print(key)

        elif key.startswith('module.conv1.weight'):
            new_weight[key] = weight[key].clone()
            print(key)

        elif key.startswith('module.fc.'):
            new_weight[key] = weight[key].clone()
            print(key)


        torch.save(new_weight, os.path.join(args.save, 'ResNet50_Merged_1x1_CONV.pth'))
        
elif args.mode == 3:
    c_size = args.cluster_size
    for key in list(weight.keys()):
        if key.startswith('module.layer3.') or key.startswith('module.layer4.'):
            if key.find('.fg_conv') > 0:
                N, C = weight[key].shape[0], weight[key].shape[1]
                cluster_num = N // c_size
                name = key[:-15] + key[-12:]
                wt = weight[name].clone()
                enh_wt = weight[key].clone()
                enh_C = enh_wt.shape[1]

                print(key, '-> \t', name)
                for i in range(cluster_num):
                    wt[i * c_size : (i + 1) * c_size, i * enh_C : (i + 1) * enh_C] += enh_wt[i * c_size : (i + 1) * c_size]
                
                new_weight[name] = wt.clone()
            
            elif key.endswith('dwconv.weight'):
                N, C = weight[key].shape[0], weight[key].shape[1]
                c_num = N // c_size
                wt = weight[key].clone()
                enh_name = key[:16] + 'dw_fg_conv.weight'
                enh_wt = weight[enh_name].clone()
                enh_C = enh_wt.shape[1]

                name = key[:16] + 'downsample.0.weight'
                
                print(key, '-> \t', name)
                print('N :', N, 'C :', C, 'c_num :', c_num, '\n')
                for i in range(c_num):
                    wt[i * c_size : (i + 1) * c_size, i * enh_C : (i + 1) * enh_C] += enh_wt[i * c_size : (i + 1) * c_size]
                new_weight[name] = wt.clone()
            
            elif key.find('dwbn') > 0:
                name = key[:16] + 'downsample.1' + key[20:]
                new_weight[name] = weight[key].clone()
                print(name)

            elif key.find('.bn') > 0:
                new_weight[key] = weight[key].clone()
                print(key)

        else:
            new_weight[key] = weight[key].clone()
            print(key)



        torch.save(new_weight, os.path.join(args.save, 'ResNet'+str(args.name)+'_Merge_L1S.pth'))



##  VGG-16 Double Magnitude Strengthen Merging  ##
elif args.mode == 4:
    c_size = args.cluster_size
    for key in list(weight.keys()):
        if key.find('.fg_conv') > 0 and key.startswith('module.layer') and key.endswith('weight'):
            print(key)
            N, C = weight[key].shape[0], weight[key].shape[1]
            cluster_num = N // c_size
            loc_fg = key.find('fg_')
            origin_name = key[:loc_fg] + key[loc_fg + 3:]
            name_fg2 = key[:loc_fg + 2] + '2_' + key[loc_fg + 3:]
            origin_wt = weight[origin_name].clone()
            fg_wt = weight[key].clone()
            fg2_wt = weight[name_fg2]
            enh_C = fg_wt.shape[1]

            print(key, '-> \t', origin_name, '\n\t\t\t\t\t', name_fg2)
            for i in range(cluster_num):
                origin_wt[i * c_size : (i + 1) * c_size, i * C : (i + 1) * C] += fg_wt[i * c_size : (i + 1) * c_size] + fg2_wt[i * c_size : (i + 1) * c_size]
            
            weight[origin_name] = origin_wt.clone()
            weight.pop(key)
            weight.pop(name_fg2)
        
        elif key.find('.fg_conv') > 0 and key.startswith('module.layer') and key.endswith('bias'):
            print(key)
            N = weight[key].shape[0]
            cluster_num = N // c_size
            loc_fg = key.find('fg_')
            origin_name = key[:loc_fg] + key[loc_fg + 3:]
            name_fg2 = key[:loc_fg + 2] + '2_' + key[loc_fg + 3:]
            origin_wt = weight[origin_name].clone()
            fg_wt = weight[key].clone()
            fg2_wt = weight[name_fg2]

            print(key, '-> \t', origin_name, '\n\t\t\t\t\t', name_fg2)
            origin_wt += fg_wt + fg2_wt
            
            weight[origin_name] = origin_wt.clone()
            weight.pop(key)
            weight.pop(name_fg2)

        torch.save(weight, os.path.join(args.save, 'VGG16_Merge_L1S.pth'))


##  VGG-16 Double Magnitude Strengthen Merging (CNN & FC Layer)  ##
elif args.mode == 5:
    c_size = args.cluster_size
    for key in list(weight.keys()):
        if key.find('.fg_conv') > 0 and key.startswith('module.layer') and key.endswith('weight'):
            print(key)
            N, C = weight[key].shape[0], weight[key].shape[1]
            cluster_num = N // c_size
            loc_fg = key.find('fg_')
            origin_name = key[:loc_fg] + key[loc_fg + 3:]
            name_fg2 = key[:loc_fg + 2] + '2_' + key[loc_fg + 3:]
            origin_wt = weight[origin_name].clone()
            fg_wt = weight[key].clone()
            fg2_wt = weight[name_fg2]
            enh_C = fg_wt.shape[1]

            print(key, '-> \t', origin_name, '\n\t\t\t\t\t', name_fg2)
            for i in range(cluster_num):
                origin_wt[i * c_size : (i + 1) * c_size, i * C : (i + 1) * C] += fg_wt[i * c_size : (i + 1) * c_size] + fg2_wt[i * c_size : (i + 1) * c_size]
            
            weight[origin_name] = origin_wt.clone()
            weight.pop(key)
            weight.pop(name_fg2)
        
        elif key.find('.fg_conv') > 0 and key.startswith('module.layer') and key.endswith('bias'):
            print(key)
            N = weight[key].shape[0]
            cluster_num = N // c_size
            loc_fg = key.find('fg_')
            origin_name = key[:loc_fg] + key[loc_fg + 3:]
            name_fg2 = key[:loc_fg + 2] + '2_' + key[loc_fg + 3:]
            origin_wt = weight[origin_name].clone()
            fg_wt = weight[key].clone()
            fg2_wt = weight[name_fg2]

            print(key, '-> \t', origin_name, '\n\t\t\t\t\t', name_fg2)
            origin_wt += fg_wt + fg2_wt
            
            weight[origin_name] = origin_wt.clone()
            weight.pop(key)
            weight.pop(name_fg2)

        elif 'fc2.weight' in key:
            module_name = 'module.fc2_parts.'
            for i in range(8):
                name = module_name + str(i) +'.weight'
                weight[key][i*512:(i+1)*512, i*512:(i+1)*512] = weight[name]
                weight.pop(name)

        elif 'fc3.weight' in key:
            module_name = 'module.fc3_parts.'
            for i in range(8):
                name = module_name + str(i) +'.weight'
                weight[key][i*125:(i+1)*125, i*512:(i+1)*512] = weight[name]
                weight.pop(name)

        torch.save(weight, os.path.join(args.save, 'VGG16_Merge_CNN_FC_STR.pth'))


print()
print('Finished')
print()