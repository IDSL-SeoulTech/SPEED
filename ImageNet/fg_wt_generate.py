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

#VGG16 Double Strengthen
if args.mode == 1:
    for key in list(weight.keys()):
        if key.find('conv') > 0 and key.startswith('module.layer') and key.endswith('weight'):
            if key.find('conv1') > 0 and key.startswith('module.layer1.0'):
                pass
            else:
                N, C, H, W = weight[key].shape[0], weight[key].shape[1], weight[key].shape[2], weight[key].shape[3] 
                cluster_num = N // cluster_size
                loc_conv = key.find('conv')
                name  = key[:loc_conv] + 'fg_' + key[loc_conv:]
                name2 = key[:loc_conv] + 'fg2_' + key[loc_conv:]
                fg_a_conv_wt = torch.zeros(N, C // cluster_num, H, W).type(torch.cuda.FloatTensor)
                fg_a_conv_wt = nn.init.xavier_uniform_(fg_a_conv_wt)
                fg_b_conv_wt = torch.zeros(N, C // cluster_num, H, W).type(torch.cuda.FloatTensor)
                fg_b_conv_wt = nn.init.xavier_uniform_(fg_b_conv_wt)

                print(key, '\tmodule conv')
                print(name)
                weight[name] = fg_a_conv_wt.clone()
                weight[name2] = fg_b_conv_wt.clone()


        elif key.find('conv') > 0 and key.startswith('module.layer') and key.endswith('bias'):
            if key.find('conv1') > 0 and key.startswith('module.layer1.0'):
                pass
            else:
                loc_conv = key.find('conv')
                name  = key[:loc_conv] + 'fg_' + key[loc_conv:]
                name2 = key[:loc_conv] + 'fg2_' + key[loc_conv:]
                fg_a_conv_wt = torch.zeros(N).type(torch.cuda.FloatTensor)
                fg_b_conv_wt = torch.zeros(N).type(torch.cuda.FloatTensor)

                print(key, '\tmodule conv')
                print(name)
                weight[name] = fg_a_conv_wt.clone()
                weight[name2] = fg_b_conv_wt.clone()

        elif 'classifier' in key:
            if '.0.' in key:
                if 'weight' in key:
                    weight['module.fc1.weight'] = weight[key]
                    weight.pop(key)
                else:
                    weight['module.fc1.bias'] = weight[key]
                    weight.pop(key)
            elif '.3.' in key:
                if 'weight' in key:
                    weight['module.fc2.weight'] = weight[key]
                    weight.pop(key)
                    
                    weight['module.fc2_parts.0.weight'] = torch.zeros([512, 512]).type(torch.cuda.FloatTensor)
                    weight['module.fc2_parts.1.weight'] = torch.zeros([512, 512]).type(torch.cuda.FloatTensor)
                    weight['module.fc2_parts.2.weight'] = torch.zeros([512, 512]).type(torch.cuda.FloatTensor)
                    weight['module.fc2_parts.3.weight'] = torch.zeros([512, 512]).type(torch.cuda.FloatTensor)
                    weight['module.fc2_parts.4.weight'] = torch.zeros([512, 512]).type(torch.cuda.FloatTensor)
                    weight['module.fc2_parts.5.weight'] = torch.zeros([512, 512]).type(torch.cuda.FloatTensor)
                    weight['module.fc2_parts.6.weight'] = torch.zeros([512, 512]).type(torch.cuda.FloatTensor)
                    weight['module.fc2_parts.7.weight'] = torch.zeros([512, 512]).type(torch.cuda.FloatTensor)
                    
                    nn.init.xavier_uniform_(weight['module.fc2_parts.0.weight'])
                    nn.init.xavier_uniform_(weight['module.fc2_parts.1.weight'])
                    nn.init.xavier_uniform_(weight['module.fc2_parts.2.weight'])
                    nn.init.xavier_uniform_(weight['module.fc2_parts.3.weight'])
                    nn.init.xavier_uniform_(weight['module.fc2_parts.4.weight'])
                    nn.init.xavier_uniform_(weight['module.fc2_parts.5.weight'])
                    nn.init.xavier_uniform_(weight['module.fc2_parts.6.weight'])
                    nn.init.xavier_uniform_(weight['module.fc2_parts.7.weight'])

                else:
                    weight['module.fc2.bias'] = weight[key]
                    weight.pop(key)
            elif '.6.' in key:
                if 'weight' in key:
                    weight['module.fc3.weight'] = weight[key]
                    weight.pop(key)

                    weight['module.fc3_parts.0.weight'] = torch.zeros([125, 512]).type(torch.cuda.FloatTensor)
                    weight['module.fc3_parts.1.weight'] = torch.zeros([125, 512]).type(torch.cuda.FloatTensor)
                    weight['module.fc3_parts.2.weight'] = torch.zeros([125, 512]).type(torch.cuda.FloatTensor)
                    weight['module.fc3_parts.3.weight'] = torch.zeros([125, 512]).type(torch.cuda.FloatTensor)
                    weight['module.fc3_parts.4.weight'] = torch.zeros([125, 512]).type(torch.cuda.FloatTensor)
                    weight['module.fc3_parts.5.weight'] = torch.zeros([125, 512]).type(torch.cuda.FloatTensor)
                    weight['module.fc3_parts.6.weight'] = torch.zeros([125, 512]).type(torch.cuda.FloatTensor)
                    weight['module.fc3_parts.7.weight'] = torch.zeros([125, 512]).type(torch.cuda.FloatTensor)
                    
                    nn.init.xavier_uniform_(weight['module.fc3_parts.0.weight'])
                    nn.init.xavier_uniform_(weight['module.fc3_parts.1.weight'])
                    nn.init.xavier_uniform_(weight['module.fc3_parts.2.weight'])
                    nn.init.xavier_uniform_(weight['module.fc3_parts.3.weight'])
                    nn.init.xavier_uniform_(weight['module.fc3_parts.4.weight'])
                    nn.init.xavier_uniform_(weight['module.fc3_parts.5.weight'])
                    nn.init.xavier_uniform_(weight['module.fc3_parts.6.weight'])
                    nn.init.xavier_uniform_(weight['module.fc3_parts.7.weight'])

                else:
                    weight['module.fc3.bias'] = weight[key]
                    weight.pop(key)

        elif 'fc' in key:
            if 'fc2' in key:
                if 'weight' in key:
                    
                    weight['module.fc2_parts.0.weight'] = torch.zeros([512, 512]).type(torch.cuda.FloatTensor)
                    weight['module.fc2_parts.1.weight'] = torch.zeros([512, 512]).type(torch.cuda.FloatTensor)
                    weight['module.fc2_parts.2.weight'] = torch.zeros([512, 512]).type(torch.cuda.FloatTensor)
                    weight['module.fc2_parts.3.weight'] = torch.zeros([512, 512]).type(torch.cuda.FloatTensor)
                    weight['module.fc2_parts.4.weight'] = torch.zeros([512, 512]).type(torch.cuda.FloatTensor)
                    weight['module.fc2_parts.5.weight'] = torch.zeros([512, 512]).type(torch.cuda.FloatTensor)
                    weight['module.fc2_parts.6.weight'] = torch.zeros([512, 512]).type(torch.cuda.FloatTensor)
                    weight['module.fc2_parts.7.weight'] = torch.zeros([512, 512]).type(torch.cuda.FloatTensor)
                    
                    nn.init.xavier_uniform_(weight['module.fc2_parts.0.weight'])
                    nn.init.xavier_uniform_(weight['module.fc2_parts.1.weight'])
                    nn.init.xavier_uniform_(weight['module.fc2_parts.2.weight'])
                    nn.init.xavier_uniform_(weight['module.fc2_parts.3.weight'])
                    nn.init.xavier_uniform_(weight['module.fc2_parts.4.weight'])
                    nn.init.xavier_uniform_(weight['module.fc2_parts.5.weight'])
                    nn.init.xavier_uniform_(weight['module.fc2_parts.6.weight'])
                    nn.init.xavier_uniform_(weight['module.fc2_parts.7.weight'])
            elif 'fc3' in key:
                if 'weight' in key:
                    weight['module.fc3_parts.0.weight'] = torch.zeros([125, 512]).type(torch.cuda.FloatTensor)
                    weight['module.fc3_parts.1.weight'] = torch.zeros([125, 512]).type(torch.cuda.FloatTensor)
                    weight['module.fc3_parts.2.weight'] = torch.zeros([125, 512]).type(torch.cuda.FloatTensor)
                    weight['module.fc3_parts.3.weight'] = torch.zeros([125, 512]).type(torch.cuda.FloatTensor)
                    weight['module.fc3_parts.4.weight'] = torch.zeros([125, 512]).type(torch.cuda.FloatTensor)
                    weight['module.fc3_parts.5.weight'] = torch.zeros([125, 512]).type(torch.cuda.FloatTensor)
                    weight['module.fc3_parts.6.weight'] = torch.zeros([125, 512]).type(torch.cuda.FloatTensor)
                    weight['module.fc3_parts.7.weight'] = torch.zeros([125, 512]).type(torch.cuda.FloatTensor)
                    
                    nn.init.xavier_uniform_(weight['module.fc3_parts.0.weight'])
                    nn.init.xavier_uniform_(weight['module.fc3_parts.1.weight'])
                    nn.init.xavier_uniform_(weight['module.fc3_parts.2.weight'])
                    nn.init.xavier_uniform_(weight['module.fc3_parts.3.weight'])
                    nn.init.xavier_uniform_(weight['module.fc3_parts.4.weight'])
                    nn.init.xavier_uniform_(weight['module.fc3_parts.5.weight'])
                    nn.init.xavier_uniform_(weight['module.fc3_parts.6.weight'])
                    nn.init.xavier_uniform_(weight['module.fc3_parts.7.weight'])


    torch.save(weight, os.path.join(args.save, 'VGG16_4096_DS_WT.pth'))


elif args.mode == 2:
    for key in list(weight.keys()):
        if key.find('conv') > 0 and key.startswith('module.layer'):
            N, C, H, W = weight[key].shape[0], weight[key].shape[1], weight[key].shape[2], weight[key].shape[3] 
            cluster_num = N // cluster_size
            name = key[:-12] + 'fg_' + key[-12:]
            fg_a_conv_wt = torch.zeros(N, C // cluster_num, H, W).type(torch.cuda.FloatTensor)
            # if key.endswith('conv3.weight'):
            #     print(name, 'CN :', cluster_num, fg_a_conv_wt.shape)
            print(key, '\tmodule conv')
            print(name)
            weight[name] = nn.init.xavier_uniform_(fg_a_conv_wt)
            # weight[name] = fg_a_conv_wt.clone()
        
        elif key.endswith('downsample.0.weight'):
            N, C, H, W = weight[key].shape[0], weight[key].shape[1], weight[key].shape[2], weight[key].shape[3] 
            cluster_num = N // cluster_size
            name1 = key[:16] + 'dwconv.weight'
            name2 = key[:16] + 'dw_fg_conv.weight'
            wt = weight[key].clone()
            fg_b_conv_wt = torch.zeros(N, C // cluster_num, H, W).type(torch.cuda.FloatTensor)
            # if key.endswith('conv3.weight'):
            #     print(name, 'CN :', cluster_num, fg_a_conv_wt.shape)
            print(key, '\tdownsample.0.')
            print(name)
            weight.pop(key)
            weight[name1] = wt.clone()
            weight[name2] = nn.init.xavier_uniform_(fg_b_conv_wt)
            # weight[name2] = fg_b_conv_wt.clone()
        
        elif key.find('downsample.1.') > 0:
            N = weight[key].shape[0]
            name = key[:16] + 'dwbn' + key[28:]
            wt = weight[key].clone()
            # if key.endswith('conv3.weight'):
            #     print(name, 'CN :', cluster_num, fg_a_conv_wt.shape)
            print(key, '\tdownsample.1')
            print(name)
            weight.pop(key)
            weight[name] = wt

    torch.save(weight, os.path.join(args.save, 'ResNet50_xavier_stgtn_Gruop_WT.pth'))

#ResNet-18
elif args.mode == 3:
    for key in list(weight.keys()):
        if key.find('conv') > 0 and key.startswith('module.layer'):
            N, C, H, W = weight[key].shape[0], weight[key].shape[1], weight[key].shape[2], weight[key].shape[3] 
            cluster_num = N // cluster_size
            name = key[:-12] + 'po_' + key[-12:]
            po_a_conv_wt = torch.zeros(N, C // cluster_num, 1, 1).type(torch.cuda.FloatTensor)
            # if key.endswith('conv3.weight'):
            #     print(name, 'CN :', cluster_num, po_a_conv_wt.shape)
            print(key, '\tmodule conv')
            print(name)
            # weight[name] = nn.init.xavier_uniform_(po_a_conv_wt)
            weight[name] = po_a_conv_wt
        
        elif key.endswith('downsample.0.weight'):
            N, C, H, W = weight[key].shape[0], weight[key].shape[1], weight[key].shape[2], weight[key].shape[3] 
            cluster_num = N // cluster_size
            name1 = key[:16] + 'dwconv.weight'
            name2 = key[:16] + 'dw_po_conv.weight'
            po_b_conv_wt = torch.zeros(N, C // cluster_num, 1, 1).type(torch.cuda.FloatTensor)
            wt = weight[key].clone()
            # if key.endswith('conv3.weight'):
            #     print(name, 'CN :', cluster_num, po_a_conv_wt.shape)
            print(key, '\tdownsample.0.')
            print(name)
            weight.pop(key)
            weight[name1] = wt.clone()
            # weight[name2] = nn.init.xavier_uniform_(po_b_conv_wt)
            weight[name2] = po_b_conv_wt
        
        elif key.find('downsample.1.') > 0:
            N = weight[key].shape[0]
            name = key[:16] + 'dwbn' + key[28:]
            wt = weight[key].clone()
            # if key.endswith('conv3.weight'):
            #     print(name, 'CN :', cluster_num, po_a_conv_wt.shape)
            print(key, '\tdownsample.1')
            print(name)
            weight.pop(key)
            weight[name] = wt

    torch.save(weight, os.path.join(args.save, 'ResNet50_PONE_WT.pth'))


#####################################
####       Local Strengthend     ####
#####################################
elif args.mode == 4:
    for key in list(weight.keys()):
        if key.startswith('module.layer3') or key.startswith('module.layer4'):
            if key.find('conv') > 0 and key.startswith('module.layer'):
                N, C, H, W = weight[key].shape[0], weight[key].shape[1], weight[key].shape[2], weight[key].shape[3] 
                cluster_num = N // cluster_size
                name = key[:-12] + 'fg_' + key[-12:]
                fg_a_conv_wt = torch.zeros(N, C // cluster_num, H, W).type(torch.cuda.FloatTensor)
                fg_a_conv_wt = nn.init.xavier_uniform_(fg_a_conv_wt)
                # scale_factor = weight[key].abs().sum().mean() / fg_a_conv_wt.abs().sum().mean()
                # fg_a_conv_wt *= scale_factor
                # if key.endswith('conv3.weight'):
                #     print(name, 'CN :', cluster_num, fg_a_conv_wt.shape)
                print(key, '\tmodule conv')
                print(name)
                # weight[name] = nn.init.xavier_uniform_(fg_a_conv_wt)
                weight[name] = fg_a_conv_wt.clone()
            
            elif key.endswith('downsample.0.weight'):
                N, C, H, W = weight[key].shape[0], weight[key].shape[1], weight[key].shape[2], weight[key].shape[3] 
                cluster_num = N // cluster_size
                name1 = key[:16] + 'dwconv.weight'
                name2 = key[:16] + 'dw_fg_conv.weight'
                wt = weight[key].clone()
                fg_b_conv_wt = torch.zeros(N, C // cluster_num, H, W).type(torch.cuda.FloatTensor)
                fg_b_conv_wt = nn.init.xavier_uniform_(fg_b_conv_wt)
                # scale_factor = weight[key].abs().sum().mean() / fg_b_conv_wt.abs().sum().mean()
                # fg_b_conv_wt *= scale_factor
                # if key.endswith('conv3.weight'):
                #     print(name, 'CN :', cluster_num, fg_a_conv_wt.shape)
                print(key, '\tdownsample.0.')
                print(name)
                weight.pop(key)
                weight[name1] = wt.clone()
                # weight[name2] = nn.init.xavier_uniform_(fg_b_conv_wt)
                weight[name2] = fg_b_conv_wt.clone()
            
            elif key.find('downsample.1.') > 0 and not key.endswith('tracked'):
                N = weight[key].shape[0]
                name = key[:16] + 'dwbn' + key[28:]
                wt = weight[key].clone()
                # if key.endswith('conv3.weight'):
                #     print(name, 'CN :', cluster_num, fg_a_conv_wt.shape)
                print(key, '\tdownsample.1')
                print(name)
                weight.pop(key)
                weight[name] = wt
            
            elif key.endswith('tracked'):
                weight.pop(key)
        
        elif key.endswith('tracked'):
            weight.pop(key)

    torch.save(weight, os.path.join(args.save, 'ResNet18_Front_St_WT.pth'))

print()
print('Finished')
print()