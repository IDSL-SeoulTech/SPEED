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
import time

parser = argparse.ArgumentParser(description='Prune Yolact')

parser.add_argument('--path', default='weights/', 
        help='Directory for load weight.')
parser.add_argument('--ratio', default=0.35, type=float,
        help='Ratio for pruning weights.')
parser.add_argument('--save', default='pruned/', type=str, metavar='PATH', help='path to save pruned model (default : pruned_weights/')
parser.add_argument('--alpha', default=0.9, type=float, help='Ratio for pruning weights.')
parser.add_argument('--filter_group', default=32, type=int, help = '1 : mode 1by1 Conv and 3by3 \n0 : Prune all layers')
parser.add_argument('--prune_multiple', default=16, type=int, help = '1 : mode 1by1 Conv and 3by3 \n0 : Prune all layers')

args = parser.parse_args()

torch.cuda.current_device()

device = 'cuda' if torch.cuda.is_available() else 'cpu'

use_jit = torch.cuda.device_count() <= 1
if not use_jit:
    print('Multiple GPUs detected! Turning off JIT.')

ScriptModuleWrapper = torch.jit.ScriptModule if use_jit else nn.Module
script_method_wrapper = torch.jit.script_method if use_jit else lambda fn, _rcn=None: fn

path = args.path
print('path :', path)

print(torch.cuda.is_available())

class Prune(nn.Module):
    def __init__(self):
        print('Kernel Pruning Process Start!')
    def load_weights(self, path):
        '''Loads weights from a compressed save file.'''
        total_b1=0
        total_b3=0
        state_dict = torch.load(path)
        name = []
        for key in list(state_dict.keys()):
          if key.startswith('module.layer'):
            name.append(key)
            
        
        ### Decide to Sensitivity Factor r        
        #1by1 Convolution in Backbone
        cos = nn.CosineSimilarity(dim=1, eps=1e-6)
        
        for key in list(state_dict.keys()):
            if key.startswith('backbone.layers.') and key.endswith('downsample.0.weight'):
                total_b1 += state_dict[key].view(-1).shape[0]
        backbone_1by1 = torch.zeros(total_b1)
        index = 0
        for key in list(state_dict.keys()):
            if key.startswith('backbone.layers.') and key.endswith('downsample.0.weight'):
                tmp_score = state_dict[key].reshape(state_dict[key].shape[0], state_dict[key].shape[1]).abs()
                tmp_score = tmp_score.permute(1, 0)
                tmp_score = tmp_score.reshape(tmp_score.shape[0], -1, args.filter_group).sum(dim=2).unsqueeze(2)
                tmp_score = tmp_score.repeat(1, 1, args.filter_group)
                tmp_score = tmp_score.reshape(tmp_score.shape[0], -1)
                tmp_score = tmp_score.permute(1, 0)
                # for i in range(state_dict[key].shape[0]):
                #     if i // args.filter_group > 0 and i % args.filter_group == 0:
                #         tmp_score[i - args.filter_group : i] = tmp_score[i - args.filter_group : i].sum(dim = 0)
                size = state_dict[key].shape[1] * state_dict[key].shape[0]
                backbone_1by1[index : index + size] = tmp_score.reshape(-1)
                index += size
        y, _ = torch.sort(backbone_1by1)
        thre_index = int(total_b1 * args.ratio)
        thre_b1 = y[thre_index]
        print('\nthreshold of 1by1 backbone ', thre_b1)
        
        #3by3 Convolution in Backbone
        for key in list(state_dict.keys()):
            if key.startswith('backbone.layers.') and (key.endswith('conv1.weight') or key.endswith('conv2.weight')):
                total_b3 += state_dict[key].view(-1,9).shape[0]
        backbone_3by3 = torch.zeros(total_b3)
        index = 0
        for key in list(state_dict.keys()):
            if key.startswith('backbone.layers.') and (key.endswith('conv1.weight') or key.endswith('conv2.weight')):
                tmp_score = torch.zeros(state_dict[key].shape[0], state_dict[key].shape[1])
                for i in range(state_dict[key].shape[0]):
                    filter_vector = state_dict[key][i].reshape(state_dict[key].shape[1], -1).sum(dim=0)
                    stand_vector = torch.zeros(state_dict[key].shape[1], state_dict[key].shape[2] * state_dict[key].shape[3]).type(torch.cuda.FloatTensor)
                    stand_vector[:] = filter_vector
                    cos_val = cos(stand_vector, state_dict[key][i].reshape(state_dict[key].shape[1], -1))
                    l1_norm = state_dict[key][i].reshape(state_dict[key].shape[1], -1).abs().sum(dim=1)
                    alpha = args.alpha
                    imp_score = l1_norm * (alpha + cos_val.abs() * (1 - alpha))
                    tmp_score[i] = imp_score

                tmp_score = tmp_score.permute(1, 0)
                tmp_score = tmp_score.reshape(tmp_score.shape[0], -1, args.filter_group).sum(dim=2).unsqueeze(2)
                tmp_score = tmp_score.repeat(1, 1, args.filter_group)
                tmp_score = tmp_score.reshape(tmp_score.shape[0], -1)
                tmp_score = tmp_score.permute(1, 0)
                
                size = state_dict[key].shape[1] * state_dict[key].shape[0]
                backbone_3by3[index : index + size] = tmp_score.reshape(-1)
                index += size
        z, _ = torch.sort(backbone_3by3)
        thres_index = int(total_b3 * args.ratio)
        thre_b3 = z[thres_index]
        print('\nthreshold of 3by3 backbone :', thre_b3,'\n')

        ### Pruning Process
        for key in list(state_dict.keys()):
            if key.startswith('backbone.layers') and ((key.find('conv')>0) or key.endswith('downsample.0.weight')):
                #idx = name.index(key)
                
                if key.endswith('conv2.weight') or key.endswith('conv1.weight'):
                    zero_sum = 0
                    tmp_score = torch.zeros(state_dict[key].shape[0], state_dict[key].shape[1])
                    for i in range(state_dict[key].shape[0]):
                        filter_vector = state_dict[key][i].reshape(state_dict[key].shape[1], -1).sum(dim=0)
                        stand_vector = torch.zeros(state_dict[key].shape[1], state_dict[key].shape[2] * state_dict[key].shape[3]).type(torch.cuda.FloatTensor)
                        stand_vector[:] = filter_vector
                        cos_val = cos(stand_vector, state_dict[key][i].reshape(state_dict[key].shape[1], -1))
                        l1_norm = state_dict[key][i].reshape(state_dict[key].shape[1], -1).abs().sum(dim=1)
                        alpha = args.alpha
                        imp_score = l1_norm * (alpha + cos_val.abs() * (1 - alpha))
                        tmp_score[i] = imp_score
                        # if (i // args.filter_group > 0) and (i % args.filter_group == 0):
                        #     tmp_score[i - args.filter_group : i] = tmp_score[i - args.filter_group : i].sum(dim = 0)
                    
                    tmp_score = tmp_score.permute(1, 0)
                    tmp_score = tmp_score.reshape(tmp_score.shape[0], -1, args.filter_group).sum(dim=2).unsqueeze(2)
                    tmp_score = tmp_score.repeat(1, 1, args.filter_group)
                    tmp_score = tmp_score.reshape(tmp_score.shape[0], -1)
                    tmp_score = tmp_score.permute(1, 0)

                    mask = torch.tensor(tmp_score.reshape(-1).gt(thre_b3))
                    zero_sum += torch.sum(mask)
                    ratio = 1 - zero_sum/float(state_dict[key].shape[0] * state_dict[key].shape[1])      
                    rv_idx = int(state_dict[key].shape[1]*ratio)
                    if (rv_idx % args.prune_multiple) >= (args.prune_multiple / 2):
                        rv_idx = rv_idx + (args.prune_multiple - rv_idx % args.prune_multiple)
                    else:
                        rv_idx = rv_idx - rv_idx % args.prune_multiple
                    if rv_idx == state_dict[key].shape[1]:
                        rv_idx -= args.prune_multiple
                
                elif key.endswith('downsample.0.weight'):
                    tmp_score = state_dict[key].reshape(state_dict[key].shape[0], state_dict[key].shape[1]).abs()
                    # for i in range(state_dict[key].shape[0]):
                    #     if i // args.filter_group > 0 and i % args.filter_group == 0:
                    #         tmp_score[i - args.filter_group : i] = tmp_score[i - args.filter_group : i].sum(dim = 0)
                    
                    tmp_score = tmp_score.permute(1, 0)
                    tmp_score = tmp_score.reshape(tmp_score.shape[0], -1, args.filter_group).sum(dim=2).unsqueeze(2)
                    tmp_score = tmp_score.repeat(1, 1, args.filter_group)
                    tmp_score = tmp_score.reshape(tmp_score.shape[0], -1)
                    tmp_score = tmp_score.permute(1, 0)
                    
                    mask = torch.tensor(tmp_score.reshape(-1).gt(thre_b1))
                    ratio = 1 - torch.sum(mask)/float(state_dict[key].view(-1).shape[0])
                    
                    chan = state_dict[key].shape[0]
                    rv_idx = int(state_dict[key].shape[1]*ratio)
                    if (rv_idx % args.prune_multiple) >= (args.prune_multiple / 2):
                        rv_idx = rv_idx + (args.prune_multiple - rv_idx % args.prune_multiple)
                    else:
                        rv_idx = rv_idx - rv_idx % args.prune_multiple
                    if rv_idx == state_dict[key].shape[1]:
                        rv_idx -= args.prune_multiple
                if (ratio == 0):
                    pass
                else :
                    chan = state_dict[key].shape[0]
                    if key.endswith('conv2.weight') or key.endswith('conv1.weight'):
                        for i in range(state_dict[key].shape[0]):
                            # filter_vector = state_dict[key][i].reshape(state_dict[key].shape[1], -1).sum(dim=0)
                            # stand_vector = torch.zeros(state_dict[key].shape[1], state_dict[key].shape[2] * state_dict[key].shape[3]).type(torch.cuda.FloatTensor)
                            # stand_vector[:] = filter_vector
                            # cos_val = cos(stand_vector, state_dict[key][i].reshape(state_dict[key].shape[1], -1))
                            # l1_norm = state_dict[key][i].reshape(state_dict[key].shape[1], -1).abs().sum(dim=1)
                            # imp_score = l1_norm * (alpha + cos_val.abs() * (1 - alpha))
                            _, j = torch.sort(tmp_score[i])
                            val_mask = j[:rv_idx]
                            val_mask_idx, _ = torch.sort(val_mask)
                            state_dict[key][i,val_mask_idx,:,:] = torch.zeros(3,3).type(torch.cuda.FloatTensor)
                
                    elif key.endswith('downsample.0.weight'):
                        for i in range(chan):
                            val, j = torch.sort(tmp_score[i])
                            val_mask = j[:rv_idx]
                            val_mask_idx, _ = torch.sort(val_mask)
                            state_dict[key][i,val_mask_idx,:,:] = torch.zeros(1).type(torch.cuda.FloatTensor)

        
        ### Decide to Sensitivity Factor r
        #3by3 Convolution in Proto Net
        total_b3 = 0
        for key in list(state_dict.keys()):
            if key.startswith('proto_net.') and (key.endswith('.0.weight') or key.endswith('2.weight') or key.endswith('4.weight') or key.endswith('8.weight')):
                total_b3 += state_dict[key].view(-1,9).shape[0]
        proto_3by3 = torch.zeros(total_b3)
        index = 0
        for key in list(state_dict.keys()):
            if key.startswith('proto_net.') and (key.endswith('.0.weight') or key.endswith('2.weight') or key.endswith('4.weight') or key.endswith('8.weight')):
                tmp_score = torch.zeros(state_dict[key].shape[0], state_dict[key].shape[1])
                for i in range(state_dict[key].shape[0]):
                    filter_vector = state_dict[key][i].reshape(state_dict[key].shape[1], -1).sum(dim=0)
                    stand_vector = torch.zeros(state_dict[key].shape[1], state_dict[key].shape[2] * state_dict[key].shape[3]).type(torch.cuda.FloatTensor)
                    stand_vector[:] = filter_vector
                    cos_val = cos(stand_vector, state_dict[key][i].reshape(state_dict[key].shape[1], -1))
                    l1_norm = state_dict[key][i].reshape(state_dict[key].shape[1], -1).abs().sum(dim=1)
                    alpha = args.alpha
                    imp_score = l1_norm * (alpha + cos_val.abs() * (1 - alpha))
                    tmp_score[i] = imp_score
                    # if i // args.filter_group > 0 and i % args.filter_group == 0:
                    #     tmp_score[i - args.filter_group : i] = tmp_score[i - args.filter_group : i].sum(dim = 0)
                
                tmp_score = tmp_score.permute(1, 0)
                tmp_score = tmp_score.reshape(tmp_score.shape[0], -1, args.filter_group).sum(dim=2).unsqueeze(2)
                tmp_score = tmp_score.repeat(1, 1, args.filter_group)
                tmp_score = tmp_score.reshape(tmp_score.shape[0], -1)
                tmp_score = tmp_score.permute(1, 0)
                size = state_dict[key].shape[1] * state_dict[key].shape[0]
                proto_3by3[index : index + size] = tmp_score.reshape(-1)
                index += size
        z, _ = torch.sort(proto_3by3)
        thres_index = int(total_b3 * args.ratio)
        thre_proto_3by3 = z[thres_index]
        print('\nthreshold of 3by3 Proto Net :', thre_proto_3by3)
        
        total_b1 = 0
        #1by1 Convolution in Proto Net
        for key in list(state_dict.keys()):
            if key.startswith('proto_net.10.weight'):
                total_b1 += state_dict[key].view(-1).shape[0]
        proto_1by1 = torch.zeros(total_b1)
        index = 0
        for key in list(state_dict.keys()):
            if key.startswith('proto_net.10.weight'):
                tmp_score = state_dict[key].reshape(state_dict[key].shape[0], state_dict[key].shape[1]).abs()
                # for i in range(state_dict[key].shape[0]):
                #     if i // args.filter_group > 0 and i % args.filter_group == 0:
                #         tmp_score[i - args.filter_group : i] = tmp_score[i - args.filter_group : i].sum(dim = 0)
                tmp_score = tmp_score.permute(1, 0)
                tmp_score = tmp_score.reshape(tmp_score.shape[0], -1, args.filter_group).sum(dim=2).unsqueeze(2)
                tmp_score = tmp_score.repeat(1, 1, args.filter_group)
                tmp_score = tmp_score.reshape(tmp_score.shape[0], -1)
                tmp_score = tmp_score.permute(1, 0)

                size = state_dict[key].shape[1] * state_dict[key].shape[0]
                proto_1by1[index:(index+size)] = tmp_score.reshape(-1)
                index += size
        y, _ = torch.sort(proto_1by1)
        thre_index = int(total_b1 * args.ratio)
        thre_proto_1by1 = y[thre_index]
        print('\nthreshold of 1by1 Proto Net ', thre_proto_1by1)
        
        ### Pruning Process
        for key in list(state_dict.keys()):
            if key.startswith('proto_net.') and key.endswith('weight'):
                #idx = name.index(key)
                if key.endswith('.0.weight') or key.endswith('2.weight') or key.endswith('4.weight') or key.endswith('8.weight'):
                    tmp_score = torch.zeros(state_dict[key].shape[0], state_dict[key].shape[1])
                    for i in range(state_dict[key].shape[0]):
                        filter_vector = state_dict[key][i].reshape(state_dict[key].shape[1], -1).sum(dim=0)
                        stand_vector = torch.zeros(state_dict[key].shape[1], state_dict[key].shape[2] * state_dict[key].shape[3]).type(torch.cuda.FloatTensor)
                        stand_vector[:] = filter_vector
                        cos_val = cos(stand_vector, state_dict[key][i].reshape(state_dict[key].shape[1], -1))
                        l1_norm = state_dict[key][i].reshape(state_dict[key].shape[1], -1).abs().sum(dim=1)
                        alpha = args.alpha
                        imp_score = l1_norm * (alpha + cos_val.abs() * (1 - alpha))
                        tmp_score[i] = imp_score
                        # if i // args.filter_group > 0 and i % args.filter_group == 0:
                        #     tmp_score[i - args.filter_group : i] = tmp_score[i - args.filter_group : i].sum(dim = 0)
                    
                    tmp_score = tmp_score.permute(1, 0)
                    tmp_score = tmp_score.reshape(tmp_score.shape[0], -1, args.filter_group).sum(dim=2).unsqueeze(2)
                    tmp_score = tmp_score.repeat(1, 1, args.filter_group)
                    tmp_score = tmp_score.reshape(tmp_score.shape[0], -1)
                    tmp_score = tmp_score.permute(1, 0)

                    mask = torch.tensor(tmp_score.gt(thre_proto_3by3))
                    zero_sum = torch.sum(mask)
                    ratio = 1 - zero_sum/float(state_dict[key].shape[0] * state_dict[key].shape[1])            
                    rv_idx = int(state_dict[key].shape[1] * ratio)  
                    if (rv_idx % args.prune_multiple) >= (args.prune_multiple / 2):
                        rv_idx = rv_idx + (args.prune_multiple - rv_idx % args.prune_multiple)
                    else:
                        rv_idx = rv_idx - rv_idx % args.prune_multiple
                    if rv_idx == state_dict[key].shape[1]:
                        rv_idx -= args.prune_multiple

                elif key.endswith('10.weight'):
                    tmp_score = state_dict[key].reshape(state_dict[key].shape[0], state_dict[key].shape[1]).abs()
                    # for i in range(state_dict[key].shape[0]):
                    #     if i // args.filter_group > 0 and i % args.filter_group == 0:
                    #         tmp_score[i - args.filter_group : i] = tmp_score[i - args.filter_group : i].sum(dim = 0)
                    
                    tmp_score = tmp_score.permute(1, 0)
                    tmp_score = tmp_score.reshape(tmp_score.shape[0], -1, args.filter_group).sum(dim=2).unsqueeze(2)
                    tmp_score = tmp_score.repeat(1, 1, args.filter_group)
                    tmp_score = tmp_score.reshape(tmp_score.shape[0], -1)
                    tmp_score = tmp_score.permute(1, 0)
                    
                    mask = torch.tensor(tmp_score.gt(thre_proto_1by1))
                    ratio = 1 - torch.sum(mask)/float(state_dict[key].view(-1).shape[0])
                    rv_idx = int(state_dict[key].shape[1]*ratio)
                    if (rv_idx % args.prune_multiple) >= (args.prune_multiple / 2):
                        rv_idx = rv_idx + (args.prune_multiple - rv_idx % args.prune_multiple)
                    else:
                        rv_idx = rv_idx - rv_idx % args.prune_multiple
                    if rv_idx == state_dict[key].shape[1]:
                        rv_idx -= args.prune_multiple
            
                if (ratio == 0):
                    pass
                else :
                    #print(key)
                    #print('weight_mask :', weight_mask.shape)
                    chan = state_dict[key].shape[0]
                    if key.startswith('proto_net.') and (key.endswith('.0.weight') or key.endswith('2.weight') or key.endswith('4.weight') or key.endswith('8.weight')):
                        for i in range(chan):
                            # filter_vector = state_dict[key][i].reshape(state_dict[key].shape[1], -1).sum(dim=0)
                            # stand_vector = torch.zeros(state_dict[key].shape[1], state_dict[key].shape[2] * state_dict[key].shape[3]).type(torch.cuda.FloatTensor)
                            # stand_vector[:] = filter_vector
                            # cos_val = cos(stand_vector, state_dict[key][i].reshape(state_dict[key].shape[1], -1))
                            # l1_norm = state_dict[key][i].reshape(state_dict[key].shape[1], -1).abs().sum(dim=1)
                            # imp_score = l1_norm * (alpha + cos_val.abs() * (1 - alpha))
                            _, j = torch.sort(tmp_score[i])
                            val_mask = j[:rv_idx]
                            val_mask_idx, _ = torch.sort(val_mask)
                            state_dict[key][i,val_mask_idx,:,:] = torch.zeros(3,3).type(torch.cuda.FloatTensor)
                
                    elif key.startswith('proto_net.') and key.endswith('10.weight'):
                        for i in range(chan):
                            _, j = torch.sort(tmp_score[i])
                            val_mask = j[:rv_idx]
                            val_mask_idx, _ = torch.sort(val_mask)
                            state_dict[key][i,val_mask_idx,:,:] = torch.zeros(1).type(torch.cuda.FloatTensor)
        
              
        ###Decide to Sensitivity Factor r
        #1by1 Convolution in FPN lat_layers
        total_b1 = 0
        for key in list(state_dict.keys()):
            if key.startswith('fpn.lat_layers.') and key.endswith('weight'):
                total_b1 += state_dict[key].view(-1).shape[0]
        fpn_1by1 = torch.zeros(total_b1)
        index = 0
        for key in list(state_dict.keys()):
            if key.startswith('fpn.lat_layers.') and key.endswith('weight'):
                tmp_score = state_dict[key].reshape(state_dict[key].shape[0], state_dict[key].shape[1]).abs()
                # for i in range(state_dict[key].shape[0]):
                #     if i // args.filter_group > 0 and i % args.filter_group == 0:
                #         tmp_score[i - args.filter_group : i] = tmp_score[i - args.filter_group : i].sum(dim = 0)

                tmp_score = tmp_score.permute(1, 0)
                tmp_score = tmp_score.reshape(tmp_score.shape[0], -1, args.filter_group).sum(dim=2).unsqueeze(2)
                tmp_score = tmp_score.repeat(1, 1, args.filter_group)
                tmp_score = tmp_score.reshape(tmp_score.shape[0], -1)
                tmp_score = tmp_score.permute(1, 0)

                size = state_dict[key].shape[1] * state_dict[key].shape[0]
                fpn_1by1[index : index + size] = tmp_score.reshape(-1)
                index += size
        z, _ = torch.sort(fpn_1by1)
        thres_index = int(total_b1 * args.ratio)
        thre_fpn_lat = z[thres_index]
        print('\nthreshold of 1by1 FPN lat_layer :', thre_fpn_lat,'\n')
        
        total_b3 = 0
        ##3by3 Convolution in FPN pred_layer
        for key in list(state_dict.keys()):
            if key.startswith('fpn.pred_layers.') and key.endswith('weight'):
                total_b3 += state_dict[key].view(-1,9).shape[0]
        fpn_pred_3by3 = torch.zeros(total_b3)
        index = 0
        for key in list(state_dict.keys()):
            if key.startswith('fpn.pred_layers.') and key.endswith('weight'):
                tmp_score = torch.zeros(state_dict[key].shape[0], state_dict[key].shape[1])
                for i in range(state_dict[key].shape[0]):
                    filter_vector = state_dict[key][i].reshape(state_dict[key].shape[1], -1).sum(dim=0)
                    stand_vector = torch.zeros(state_dict[key].shape[1], state_dict[key].shape[2] * state_dict[key].shape[3]).type(torch.cuda.FloatTensor)
                    stand_vector[:] = filter_vector
                    cos_val = cos(stand_vector, state_dict[key][i].reshape(state_dict[key].shape[1], -1))
                    l1_norm = state_dict[key][i].reshape(state_dict[key].shape[1], -1).abs().sum(dim=1)
                    alpha = args.alpha
                    imp_score = l1_norm * (alpha + cos_val.abs() * (1 - alpha))
                    tmp_score[i] = imp_score
                    # if i // args.filter_group > 0 and i % args.filter_group == 0:
                    #     tmp_score[i - args.filter_group : i] = tmp_score[i - args.filter_group : i].sum(dim = 0)

                tmp_score = tmp_score.permute(1, 0)
                tmp_score = tmp_score.reshape(tmp_score.shape[0], -1, args.filter_group).sum(dim=2).unsqueeze(2)
                tmp_score = tmp_score.repeat(1, 1, args.filter_group)
                tmp_score = tmp_score.reshape(tmp_score.shape[0], -1)
                tmp_score = tmp_score.permute(1, 0)

                size = state_dict[key].shape[1] * state_dict[key].shape[0]
                fpn_pred_3by3[index : index + size] = tmp_score.reshape(-1)
                index += size
        z, _ = torch.sort(fpn_pred_3by3)
        thres_index = int(total_b3 * args.ratio)
        thre_fpn_pred = z[thres_index]
        print('\nthreshold of 3by3 FPN pred_layer :', thre_fpn_pred,'\n')
        
        total_b3 = 0
        #3by3 Convolution in FPN downsample layer
        for key in list(state_dict.keys()):
            if key.startswith('fpn.downsample_layers.') and key.endswith('weight'):
                total_b3 += state_dict[key].view(-1,9).shape[0]
        fpn_down_3by3 = torch.zeros(total_b3)
        index = 0
        for key in list(state_dict.keys()):
            if key.startswith('fpn.downsample_layers.') and key.endswith('weight'):
                tmp_score = torch.zeros(state_dict[key].shape[0], state_dict[key].shape[1])
                for i in range(state_dict[key].shape[0]):
                    filter_vector = state_dict[key][i].reshape(state_dict[key].shape[1], -1).sum(dim=0)
                    stand_vector = torch.zeros(state_dict[key].shape[1], state_dict[key].shape[2] * state_dict[key].shape[3]).type(torch.cuda.FloatTensor)
                    stand_vector[:] = filter_vector
                    cos_val = cos(stand_vector, state_dict[key][i].reshape(state_dict[key].shape[1], -1))
                    l1_norm = state_dict[key][i].reshape(state_dict[key].shape[1], -1).abs().sum(dim=1)
                    alpha = args.alpha
                    imp_score = l1_norm * (alpha + cos_val.abs() * (1 - alpha))
                    tmp_score[i] = imp_score
                    # if i // args.filter_group > 0 and i % args.filter_group == 0:
                    #     tmp_score[i - args.filter_group : i] = tmp_score[i - args.filter_group : i].sum(dim = 0)
                tmp_score = tmp_score.permute(1, 0)
                tmp_score = tmp_score.reshape(tmp_score.shape[0], -1, args.filter_group).sum(dim=2).unsqueeze(2)
                tmp_score = tmp_score.repeat(1, 1, args.filter_group)
                tmp_score = tmp_score.reshape(tmp_score.shape[0], -1)
                tmp_score = tmp_score.permute(1, 0)
                
                size = state_dict[key].shape[1] * state_dict[key].shape[0]
                fpn_down_3by3[index : index + size] = tmp_score.reshape(-1)
                index += size
        z, _ = torch.sort(fpn_down_3by3)
        thres_index = int(total_b3 * args.ratio)
        thre_fpn_down = z[thres_index]
        print('\nthreshold of 3by3 FPN downssample_layer :', thre_fpn_down,'\n')
        
        ###Pruning Process
        for key in list(state_dict.keys()):
            if (key.startswith('fpn.lat_layers.') and key.endswith('weight')) or (key.startswith('fpn.pred_layers.') and key.endswith('weight')) or (key.startswith('fpn.downsample_layers.') and key.endswith('weight')):
                #idx = name.index(key)
                if key.startswith('fpn.lat_layers.') and key.endswith('weight'):
                    tmp_score = state_dict[key].reshape(state_dict[key].shape[0], state_dict[key].shape[1]).abs()
                    # for i in range(state_dict[key].shape[0]):
                    #     if i // args.filter_group > 0 and i % args.filter_group == 0:
                    #         tmp_score[i - args.filter_group : i] = tmp_score[i - args.filter_group : i].sum(dim = 0)

                    tmp_score = tmp_score.permute(1, 0)
                    tmp_score = tmp_score.reshape(tmp_score.shape[0], -1, args.filter_group).sum(dim=2).unsqueeze(2)
                    tmp_score = tmp_score.repeat(1, 1, args.filter_group)
                    tmp_score = tmp_score.reshape(tmp_score.shape[0], -1)
                    tmp_score = tmp_score.permute(1, 0)

                    mask = torch.tensor(tmp_score.gt(thre_fpn_lat))
                    ratio = 1 - torch.sum(mask)/float(state_dict[key].view(-1).shape[0])
                    chan = state_dict[key].shape[0]
                    rv_idx = int(state_dict[key].shape[1]*ratio)
                    if (rv_idx % args.prune_multiple) >= (args.prune_multiple / 2):
                        rv_idx = rv_idx + (args.prune_multiple - rv_idx % args.prune_multiple)
                    else:
                        rv_idx = rv_idx - rv_idx % args.prune_multiple
                    if rv_idx == state_dict[key].shape[1]:
                        rv_idx -= args.prune_multiple
            
                elif key.startswith('fpn.pred_layers.') and key.endswith('weight'):
                    tmp_score = torch.zeros(state_dict[key].shape[0], state_dict[key].shape[1])
                    for i in range(state_dict[key].shape[0]):
                        filter_vector = state_dict[key][i].reshape(state_dict[key].shape[1], -1).sum(dim=0)
                        stand_vector = torch.zeros(state_dict[key].shape[1], state_dict[key].shape[2] * state_dict[key].shape[3]).type(torch.cuda.FloatTensor)
                        stand_vector[:] = filter_vector
                        cos_val = cos(stand_vector, state_dict[key][i].reshape(state_dict[key].shape[1], -1))
                        l1_norm = state_dict[key][i].reshape(state_dict[key].shape[1], -1).abs().sum(dim=1)
                        alpha = args.alpha
                        imp_score = l1_norm * (alpha + cos_val.abs() * (1 - alpha))
                        tmp_score[i] = imp_score
                        # if i // args.filter_group > 0 and i % args.filter_group == 0:
                        #     tmp_score[i - args.filter_group : i] = tmp_score[i - args.filter_group : i].sum(dim = 0)
                    
                    tmp_score = tmp_score.permute(1, 0)
                    tmp_score = tmp_score.reshape(tmp_score.shape[0], -1, args.filter_group).sum(dim=2).unsqueeze(2)
                    tmp_score = tmp_score.repeat(1, 1, args.filter_group)
                    tmp_score = tmp_score.reshape(tmp_score.shape[0], -1)
                    tmp_score = tmp_score.permute(1, 0)

                    mask = torch.tensor(tmp_score.gt(thre_fpn_pred))
                    zero_sum = torch.sum(mask)
                    ratio = 1 - zero_sum/float(state_dict[key].shape[0] * state_dict[key].shape[1])            
                    rv_idx = int(state_dict[key].shape[1]*ratio)
                    if (rv_idx % args.prune_multiple) >= (args.prune_multiple / 2):
                        rv_idx = rv_idx + (args.prune_multiple - rv_idx % args.prune_multiple)
                    else:
                        rv_idx = rv_idx - rv_idx % args.prune_multiple
                    
                    if rv_idx == state_dict[key].shape[1]:
                        rv_idx -= args.prune_multiple
            
                elif key.startswith('fpn.downsample_layers.') and key.endswith('weight'):
                    tmp_score = torch.zeros(state_dict[key].shape[0], state_dict[key].shape[1])
                    for i in range(state_dict[key].shape[0]):
                        filter_vector = state_dict[key][i].reshape(state_dict[key].shape[1], -1).sum(dim=0)
                        stand_vector = torch.zeros(state_dict[key].shape[1], state_dict[key].shape[2] * state_dict[key].shape[3]).type(torch.cuda.FloatTensor)
                        stand_vector[:] = filter_vector
                        cos_val = cos(stand_vector, state_dict[key][i].reshape(state_dict[key].shape[1], -1))
                        l1_norm = state_dict[key][i].reshape(state_dict[key].shape[1], -1).abs().sum(dim=1)
                        alpha = args.alpha
                        imp_score = l1_norm * (alpha + cos_val.abs() * (1 - alpha))
                        tmp_score[i] = imp_score
                        # if i // args.filter_group > 0 and i % args.filter_group == 0:
                        #     tmp_score[i - args.filter_group : i] = tmp_score[i - args.filter_group : i].sum(dim = 0)

                    tmp_score = tmp_score.permute(1, 0)
                    tmp_score = tmp_score.reshape(tmp_score.shape[0], -1, args.filter_group).sum(dim=2).unsqueeze(2)
                    tmp_score = tmp_score.repeat(1, 1, args.filter_group)
                    tmp_score = tmp_score.reshape(tmp_score.shape[0], -1)
                    tmp_score = tmp_score.permute(1, 0)
                    
                    mask = torch.tensor(tmp_score.gt(thre_fpn_down))
                    zero_sum = torch.sum(mask)
                    ratio = 1 - zero_sum/float(state_dict[key].shape[0] * state_dict[key].shape[1])            
                    rv_idx = int(state_dict[key].shape[1]*ratio) 
                    if (rv_idx % args.prune_multiple) >= (args.prune_multiple / 2):
                        rv_idx = rv_idx + (args.prune_multiple - rv_idx % args.prune_multiple)
                    else:
                        rv_idx = rv_idx - rv_idx % args.prune_multiple
                    if rv_idx == state_dict[key].shape[1]:
                        rv_idx -= args.prune_multiple
            
                if (ratio == 0):
                    pass
                else :
                    #print(key)
                    #print('weight_mask :', weight_mask.shape)
                    chan = state_dict[key].shape[0]
                    if key.startswith('fpn.lat_layers.') and key.endswith('weight'):
                        for i in range(chan):
                            var = tmp_score[i].reshape(-1)
                            _, j = torch.sort(var)
                            val_mask = j[:rv_idx]
                            val_mask_idx, _ = torch.sort(val_mask)
                            state_dict[key][i,val_mask_idx,:,:] = torch.zeros(1).type(torch.cuda.FloatTensor)
              
                    elif key.startswith('fpn.pred_layers.') and key.endswith('weight'):
                        for i in range(chan):
                            _, j = torch.sort(tmp_score[i])
                            val_mask = j[:rv_idx]
                            val_mask_idx, _ = torch.sort(val_mask)
                            state_dict[key][i,val_mask_idx,:,:] = torch.zeros(3,3).type(torch.cuda.FloatTensor)
              
                    elif key.startswith('fpn.downsample_layers.') and key.endswith('weight'):
                        for i in range(chan):
                            _, j = torch.sort(tmp_score[i])
                            val_mask = j[:rv_idx]
                            val_mask_idx, _ = torch.sort(val_mask)
                            state_dict[key][i,val_mask_idx,:,:] = torch.zeros(3,3).type(torch.cuda.FloatTensor)
        
        
        
        
        ###Decide to Sensitivity Factor r
        #3by3 Convolution in upfeature of prediction layer
        total_b3 = 0
        for key in list(state_dict.keys()):
            if key.startswith('prediction_layers.0.upfeature.0.weight'):
                total_b3 += state_dict[key].view(-1,9).shape[0]
        pred_upfeature_3by3 = torch.zeros(total_b3)
        index = 0
        for key in list(state_dict.keys()):
            if key.startswith('prediction_layers.0.upfeature.0.weight'):
                tmp_score = torch.zeros(state_dict[key].shape[0], state_dict[key].shape[1])
                for i in range(state_dict[key].shape[0]):
                    filter_vector = state_dict[key][i].reshape(state_dict[key].shape[1], -1).sum(dim=0)
                    stand_vector = torch.zeros(state_dict[key].shape[1], state_dict[key].shape[2] * state_dict[key].shape[3]).type(torch.cuda.FloatTensor)
                    stand_vector[:] = filter_vector
                    cos_val = cos(stand_vector, state_dict[key][i].reshape(state_dict[key].shape[1], -1))
                    l1_norm = state_dict[key][i].reshape(state_dict[key].shape[1], -1).abs().sum(dim=1)
                    alpha = args.alpha
                    imp_score = l1_norm * (alpha + cos_val.abs() * (1 - alpha))
                    tmp_score[i] = imp_score
                    # if i // args.filter_group > 0 and i % args.filter_group == 0:
                    #     tmp_score[i - args.filter_group : i] = tmp_score[i - args.filter_group : i].sum(dim = 0)
                tmp_score = tmp_score.permute(1, 0)
                tmp_score = tmp_score.reshape(tmp_score.shape[0], -1, args.filter_group).sum(dim=2).unsqueeze(2)
                tmp_score = tmp_score.repeat(1, 1, args.filter_group)
                tmp_score = tmp_score.reshape(tmp_score.shape[0], -1)
                tmp_score = tmp_score.permute(1, 0)
                    
                size = state_dict[key].shape[1] * state_dict[key].shape[0]
                pred_upfeature_3by3[index : index + size] = tmp_score.reshape(-1)
                index += size
        z, _ = torch.sort(pred_upfeature_3by3)
        thres_index = int(total_b3 * args.ratio)
        thre_pred_upfeature = z[thres_index]
        print('\nthreshold of 3by3 pred upfeature :', thre_pred_upfeature)
        
         
        #3by3 Convolution in bbox_layer of prediction layer
        total_b3 = 0
        for key in list(state_dict.keys()):
            if key.startswith('prediction_layers.0.bbox_layer.weight'):
                total_b3 += state_dict[key].view(-1,9).shape[0]
        pred_bbox_3by3 = torch.zeros(total_b3)
        index = 0
        for key in list(state_dict.keys()):
            if key.startswith('prediction_layers.0.bbox_layer.weight'):
                tmp_score = torch.zeros(state_dict[key].shape[0], state_dict[key].shape[1])
                for i in range(state_dict[key].shape[0]):
                    filter_vector = state_dict[key][i].reshape(state_dict[key].shape[1], -1).sum(dim=0)
                    stand_vector = torch.zeros(state_dict[key].shape[1], state_dict[key].shape[2] * state_dict[key].shape[3]).type(torch.cuda.FloatTensor)
                    stand_vector[:] = filter_vector
                    cos_val = cos(stand_vector, state_dict[key][i].reshape(state_dict[key].shape[1], -1))
                    l1_norm = state_dict[key][i].reshape(state_dict[key].shape[1], -1).abs().sum(dim=1)
                    alpha = args.alpha
                    imp_score = l1_norm * (alpha + cos_val.abs() * (1 - alpha))
                    tmp_score[i] = imp_score
                    # if i // args.filter_group > 0 and i % args.filter_group == 0:
                    #     tmp_score[i - args.filter_group : i] = tmp_score[i - args.filter_group : i].sum(dim = 0)
                
                f_num = tmp_score.shape[0]
                if (f_num // args.filter_group) == 0:
                    tmp_score = tmp_score.sum(dim=0).unsqueeze(0)
                    tmp_score = tmp_score.repeat(state_dict[key].shape[0], 1)
                
                else:
                    div = tmp_score.shape[0] % args.filter_group
                    dif = args.filter_group - div
                    portion = tmp_score.shape[0] // args.filter_group

                    scoring_array = torch.zeros(args.filter_group * (portion + 1), state_dict[key].shape[1])

                    conf_score = tmp_score[-args.filter_group:, :]
                    conf_score = conf_score.sum(dim=0).unsqueeze(0) * args.filter_group / div
                    conf_score = conf_score.repeat(args.filter_group, 1)
                    scoring_array[-args.filter_group :, :] = conf_score
                    
                    pattern_score = tmp_score[:-div , :]
                    pattern_score = pattern_score.permute(1, 0)
                    pattern_score = pattern_score.reshape(pattern_score.shape[0], -1, args.filter_group).sum(dim=2).unsqueeze(2)
                    pattern_score = pattern_score.repeat(1, 1, args.filter_group)
                    pattern_score = pattern_score.reshape(pattern_score.shape[0], -1)
                    pattern_score = pattern_score.permute(1, 0)
                    scoring_array[:-args.filter_group, :] = pattern_score

                    tmp_score[:, :] = scoring_array[:-dif,:]
                

                size = state_dict[key].shape[1] * state_dict[key].shape[0]
                pred_bbox_3by3[index : index + size] = tmp_score.reshape(-1)
                index += size
        z, _ = torch.sort(pred_bbox_3by3)
        thres_index = int(total_b3 * args.ratio)
        thre_pred_bbox = z[thres_index]
        print('\nthreshold of 3by3 pred_bbox :', thre_pred_bbox)
        
        
        #3by3 Convolution in conf_layer of prediction layer
        total_b3 = 0
        for key in list(state_dict.keys()):
            if key.startswith('prediction_layers.0.conf_layer.weight'):
                total_b3 += state_dict[key].view(-1,9).shape[0]
        pred_conf_3by3 = torch.zeros(total_b3)
        index = 0
        for key in list(state_dict.keys()):
            if key.startswith('prediction_layers.0.conf_layer.weight'):
                tmp_score = torch.zeros(state_dict[key].shape[0], state_dict[key].shape[1])
                for i in range(state_dict[key].shape[0]):
                    filter_vector = state_dict[key][i].reshape(state_dict[key].shape[1], -1).sum(dim=0)
                    stand_vector = torch.zeros(state_dict[key].shape[1], state_dict[key].shape[2] * state_dict[key].shape[3]).type(torch.cuda.FloatTensor)
                    stand_vector[:] = filter_vector
                    cos_val = cos(stand_vector, state_dict[key][i].reshape(state_dict[key].shape[1], -1))
                    l1_norm = state_dict[key][i].reshape(state_dict[key].shape[1], -1).abs().sum(dim=1)
                    alpha = args.alpha
                    imp_score = l1_norm * (alpha + cos_val.abs() * (1 - alpha))
                    tmp_score[i] = imp_score
                    # if i // args.filter_group > 0 and i % args.filter_group == 0:
                    #     tmp_score[i - args.filter_group : i] = tmp_score[i - args.filter_group : i].sum(dim = 0)
                f_num = tmp_score.shape[0]
                if (f_num // args.filter_group) == 0:
                    tmp_score = tmp_score.sum(dim=0).unsqueeze(0)
                    tmp_score = tmp_score.repeat(state_dict[key].shape[0], 1)
                
                else:
                    div = tmp_score.shape[0] % args.filter_group
                    dif = args.filter_group - div
                    portion = tmp_score.shape[0] // args.filter_group

                    scoring_array = torch.zeros(args.filter_group * (portion + 1), state_dict[key].shape[1])
                    print('\nscoring_array', scoring_array.shape)
                    print('scoring_array[:-args.filter_group, :]', scoring_array[:-args.filter_group, :].shape)

                    conf_score = tmp_score[-args.filter_group:, :]
                    conf_score = conf_score.sum(dim=0).unsqueeze(0) * args.filter_group / div
                    conf_score = conf_score.repeat(args.filter_group, 1)
                    scoring_array[-args.filter_group :, :] = conf_score
                    
                    pattern_score = tmp_score[:-div , :]
                    pattern_score = pattern_score.permute(1, 0)
                    pattern_score = pattern_score.reshape(pattern_score.shape[0], -1, args.filter_group).sum(dim=2).unsqueeze(2)
                    pattern_score = pattern_score.repeat(1, 1, args.filter_group)
                    pattern_score = pattern_score.reshape(pattern_score.shape[0], -1)
                    pattern_score = pattern_score.permute(1, 0)
                    scoring_array[:-args.filter_group, :] = pattern_score

                    tmp_score[:, :] = scoring_array[:-dif,:]

                size = state_dict[key].shape[1] * state_dict[key].shape[0]
                pred_conf_3by3[index : index + size] = tmp_score.reshape(-1)
                index += size
        z, _ = torch.sort(pred_conf_3by3)
        thres_index = int(total_b3 * args.ratio)
        thre_pred_conf = z[thres_index]
        print('\nthreshold of 3by3 pred_conf :', thre_pred_conf)
        
        
        #3by3 Convolution in mask_layer of prediction layer
        total_b3 = 0
        for key in list(state_dict.keys()):
            if key.startswith('prediction_layers.0.mask_layer.weight'):
                total_b3 += state_dict[key].view(-1,9).shape[0]
        pred_mask_3by3 = torch.zeros(total_b3)
        index = 0
        for key in list(state_dict.keys()):
            if key.startswith('prediction_layers.0.mask_layer.weight'):
                tmp_score = torch.zeros(state_dict[key].shape[0], state_dict[key].shape[1])
                for i in range(state_dict[key].shape[0]):
                    filter_vector = state_dict[key][i].reshape(state_dict[key].shape[1], -1).sum(dim=0)
                    stand_vector = torch.zeros(state_dict[key].shape[1], state_dict[key].shape[2] * state_dict[key].shape[3]).type(torch.cuda.FloatTensor)
                    stand_vector[:] = filter_vector
                    cos_val = cos(stand_vector, state_dict[key][i].reshape(state_dict[key].shape[1], -1))
                    l1_norm = state_dict[key][i].reshape(state_dict[key].shape[1], -1).abs().sum(dim=1)
                    alpha = args.alpha
                    imp_score = l1_norm * (alpha + cos_val.abs() * (1 - alpha))
                    tmp_score[i] = imp_score
                    # if i // args.filter_group > 0 and i % args.filter_group == 0:
                    #     tmp_score[i - args.filter_group : i] = tmp_score[i - args.filter_group : i].sum(dim = 0)
                tmp_score = tmp_score.permute(1, 0)
                tmp_score = tmp_score.reshape(tmp_score.shape[0], -1, args.filter_group).sum(dim=2).unsqueeze(2)
                tmp_score = tmp_score.repeat(1, 1, args.filter_group)
                tmp_score = tmp_score.reshape(tmp_score.shape[0], -1)
                tmp_score = tmp_score.permute(1, 0)
                
                size = state_dict[key].shape[1] * state_dict[key].shape[0]
                pred_mask_3by3[index : index + size] = tmp_score.reshape(-1)
                index += size
        z, _ = torch.sort(pred_mask_3by3)
        thres_index = int(total_b3 * args.ratio)
        thre_pred_mask = z[thres_index]
        print('\nthreshold of 3by3 pred_mask :', thre_pred_mask,'\n')
        
        
        ### Pruning Process
        for key in list(state_dict.keys()):
            if key.startswith('prediction_layers.0.') and key.endswith('weight'):
                if key.startswith('prediction_layers.0.upfeature.0.weight'):
                    tmp_score = torch.zeros(state_dict[key].shape[0], state_dict[key].shape[1])
                    for i in range(state_dict[key].shape[0]):
                        filter_vector = state_dict[key][i].reshape(state_dict[key].shape[1], -1).sum(dim=0)
                        stand_vector = torch.zeros(state_dict[key].shape[1], state_dict[key].shape[2] * state_dict[key].shape[3]).type(torch.cuda.FloatTensor)
                        stand_vector[:] = filter_vector
                        cos_val = cos(stand_vector, state_dict[key][i].reshape(state_dict[key].shape[1], -1))
                        l1_norm = state_dict[key][i].reshape(state_dict[key].shape[1], -1).abs().sum(dim=1)
                        alpha = args.alpha
                        imp_score = l1_norm * (alpha + cos_val.abs() * (1 - alpha))
                        tmp_score[i] = imp_score
                        # if i // args.filter_group > 0 and i % args.filter_group == 0:
                        #     tmp_score[i - args.filter_group : i] = tmp_score[i - args.filter_group : i].sum(dim = 0)
                    tmp_score = tmp_score.permute(1, 0)
                    tmp_score = tmp_score.reshape(tmp_score.shape[0], -1, args.filter_group).sum(dim=2).unsqueeze(2)
                    tmp_score = tmp_score.repeat(1, 1, args.filter_group)
                    tmp_score = tmp_score.reshape(tmp_score.shape[0], -1)
                    tmp_score = tmp_score.permute(1, 0)
                    
                    mask = torch.tensor(tmp_score.gt(thre_pred_upfeature))
                    zero_sum = torch.sum(mask)
                    ratio = 1 - zero_sum/float(state_dict[key].shape[0] * state_dict[key].shape[1])            
                    rv_idx = int(state_dict[key].shape[1]*ratio)  
                    if (rv_idx % args.prune_multiple) >= (args.prune_multiple / 2):
                        rv_idx = rv_idx + (args.prune_multiple - rv_idx % args.prune_multiple)
                    else:
                        rv_idx = rv_idx - rv_idx % args.prune_multiple
                    if rv_idx == state_dict[key].shape[1]:
                        rv_idx -= args.prune_multiple
            
                elif key.startswith('prediction_layers.0.bbox_layer.weight'):
                    tmp_score = torch.zeros(state_dict[key].shape[0], state_dict[key].shape[1])
                    for i in range(state_dict[key].shape[0]):
                        filter_vector = state_dict[key][i].reshape(state_dict[key].shape[1], -1).sum(dim=0)
                        stand_vector = torch.zeros(state_dict[key].shape[1], state_dict[key].shape[2] * state_dict[key].shape[3]).type(torch.cuda.FloatTensor)
                        stand_vector[:] = filter_vector
                        cos_val = cos(stand_vector, state_dict[key][i].reshape(state_dict[key].shape[1], -1))
                        l1_norm = state_dict[key][i].reshape(state_dict[key].shape[1], -1).abs().sum(dim=1)
                        alpha = args.alpha
                        imp_score = l1_norm * (alpha + cos_val.abs() * (1 - alpha))
                        tmp_score[i] = imp_score
                        # if i // args.filter_group > 0 and i % args.filter_group == 0:
                        #     tmp_score[i - args.filter_group : i] = tmp_score[i - args.filter_group : i].sum(dim = 0)

                    f_num = tmp_score.shape[0]
                    if (f_num // args.filter_group) == 0:
                        tmp_score = tmp_score.sum(dim=0).unsqueeze(0)
                        tmp_score = tmp_score.repeat(state_dict[key].shape[0], 1)
                    
                    else:
                        div = tmp_score.shape[0] % args.filter_group
                        dif = args.filter_group - div
                        portion = tmp_score.shape[0] // args.filter_group

                        scoring_array = torch.zeros(args.filter_group * (portion + 1), state_dict[key].shape[1])

                        conf_score = tmp_score[-args.filter_group:, :]
                        conf_score = conf_score.sum(dim=0).unsqueeze(0) * args.filter_group / div
                        conf_score = conf_score.repeat(args.filter_group, 1)
                        scoring_array[-args.filter_group :, :] = conf_score
                        
                        pattern_score = tmp_score[:-div , :]
                        pattern_score = pattern_score.permute(1, 0)
                        pattern_score = pattern_score.reshape(pattern_score.shape[0], -1, args.filter_group).sum(dim=2).unsqueeze(2)
                        pattern_score = pattern_score.repeat(1, 1, args.filter_group)
                        pattern_score = pattern_score.reshape(pattern_score.shape[0], -1)
                        pattern_score = pattern_score.permute(1, 0)
                        scoring_array[:-args.filter_group, :] = pattern_score

                        tmp_score[:, :] = scoring_array[:-dif,:]
                    

                    mask = torch.tensor(tmp_score.gt(thre_pred_bbox))
                    zero_sum = torch.sum(mask)
                    ratio = 1 - zero_sum/float(state_dict[key].shape[0] * state_dict[key].shape[1])            
                    rv_idx = int(state_dict[key].shape[1]*ratio)
                    if (rv_idx % args.prune_multiple) >= (args.prune_multiple / 2):
                        rv_idx = rv_idx + (args.prune_multiple - rv_idx % args.prune_multiple)
                    else:
                        rv_idx = rv_idx - rv_idx % args.prune_multiple
                    if rv_idx == state_dict[key].shape[1]:
                        rv_idx -= args.prune_multiple
            
                elif key.startswith('prediction_layers.0.conf_layer.weight'):
                    tmp_score = torch.zeros(state_dict[key].shape[0], state_dict[key].shape[1])
                    for i in range(state_dict[key].shape[0]):
                        filter_vector = state_dict[key][i].reshape(state_dict[key].shape[1], -1).sum(dim=0)
                        stand_vector = torch.zeros(state_dict[key].shape[1], state_dict[key].shape[2] * state_dict[key].shape[3]).type(torch.cuda.FloatTensor)
                        stand_vector[:] = filter_vector
                        cos_val = cos(stand_vector, state_dict[key][i].reshape(state_dict[key].shape[1], -1))
                        l1_norm = state_dict[key][i].reshape(state_dict[key].shape[1], -1).abs().sum(dim=1)
                        alpha = args.alpha
                        imp_score = l1_norm * (alpha + cos_val.abs() * (1 - alpha))
                        tmp_score[i] = imp_score
                        # if i // args.filter_group > 0 and i % args.filter_group == 0:
                            # tmp_score[i - args.filter_group : i] = tmp_score[i - args.filter_group : i].sum(dim = 0)
                    
                    f_num = tmp_score.shape[0]
                    if (f_num // args.filter_group) == 0:
                        tmp_score = tmp_score.sum(dim=0).unsqueeze(0)
                        tmp_score = tmp_score.repeat(state_dict[key].shape[0], 1)
                    
                    else:
                        div = tmp_score.shape[0] % args.filter_group
                        dif = args.filter_group - div
                        portion = tmp_score.shape[0] // args.filter_group

                        scoring_array = torch.zeros(args.filter_group * (portion + 1), state_dict[key].shape[1])

                        conf_score = tmp_score[-args.filter_group:, :]
                        conf_score = conf_score.sum(dim=0).unsqueeze(0) * args.filter_group / div
                        conf_score = conf_score.repeat(args.filter_group, 1)
                        scoring_array[-args.filter_group :, :] = conf_score
                        
                        pattern_score = tmp_score[:-div , :]
                        pattern_score = pattern_score.permute(1, 0)
                        pattern_score = pattern_score.reshape(pattern_score.shape[0], -1, args.filter_group).sum(dim=2).unsqueeze(2)
                        pattern_score = pattern_score.repeat(1, 1, args.filter_group)
                        pattern_score = pattern_score.reshape(pattern_score.shape[0], -1)
                        pattern_score = pattern_score.permute(1, 0)
                        scoring_array[:-args.filter_group, :] = pattern_score

                        tmp_score[:, :] = scoring_array[:-dif,:]
                    
                    
                    mask = torch.tensor(tmp_score.gt(thre_pred_conf))
                    zero_sum = torch.sum(mask)
                    ratio = 1 - zero_sum/float(state_dict[key].shape[0] * state_dict[key].shape[1])            
                    rv_idx = int(state_dict[key].shape[1]*ratio) 
                    if (rv_idx % args.prune_multiple) >= (args.prune_multiple / 2):
                        rv_idx = rv_idx + (args.prune_multiple - rv_idx % args.prune_multiple)
                    else:
                        rv_idx = rv_idx - rv_idx % args.prune_multiple
                    if rv_idx == state_dict[key].shape[1]:
                        rv_idx -= args.prune_multiple
              
                elif key.startswith('prediction_layers.0.mask_layer.weight'):
                    tmp_score = torch.zeros(state_dict[key].shape[0], state_dict[key].shape[1])
                    for i in range(state_dict[key].shape[0]):
                        filter_vector = state_dict[key][i].reshape(state_dict[key].shape[1], -1).sum(dim=0)
                        stand_vector = torch.zeros(state_dict[key].shape[1], state_dict[key].shape[2] * state_dict[key].shape[3]).type(torch.cuda.FloatTensor)
                        stand_vector[:] = filter_vector
                        cos_val = cos(stand_vector, state_dict[key][i].reshape(state_dict[key].shape[1], -1))
                        l1_norm = state_dict[key][i].reshape(state_dict[key].shape[1], -1).abs().sum(dim=1)
                        alpha = args.alpha
                        imp_score = l1_norm * (alpha + cos_val.abs() * (1 - alpha))
                        tmp_score[i] = imp_score
                        # if i // args.filter_group > 0 and i % args.filter_group == 0:
                        #     tmp_score[i - args.filter_group : i] = tmp_score[i - args.filter_group : i].sum(dim = 0)
                    tmp_score = tmp_score.permute(1, 0)
                    tmp_score = tmp_score.reshape(tmp_score.shape[0], -1, args.filter_group).sum(dim=2).unsqueeze(2)
                    tmp_score = tmp_score.repeat(1, 1, args.filter_group)
                    tmp_score = tmp_score.reshape(tmp_score.shape[0], -1)
                    tmp_score = tmp_score.permute(1, 0)
                    
                    mask = torch.tensor(tmp_score.gt(thre_pred_mask))
                    zero_sum = torch.sum(mask)
                    ratio = 1 - zero_sum/float(state_dict[key].shape[0] * state_dict[key].shape[1])            
                    rv_idx = int(state_dict[key].shape[1]*ratio)  
                    if (rv_idx % args.prune_multiple) >= (args.prune_multiple / 2):
                        rv_idx = rv_idx + (args.prune_multiple - rv_idx % args.prune_multiple)
                    else:
                        rv_idx = rv_idx - rv_idx % args.prune_multiple
                    if rv_idx == state_dict[key].shape[1]:
                        rv_idx -= args.prune_multiple

                if (ratio == 0):
                    pass
                else :
                    chan = state_dict[key].shape[0]
                    if key.startswith('prediction_layers.0.upfeature.0.weight'):
                        for i in range(state_dict[key].shape[0]):
                            # filter_vector = state_dict[key][i].reshape(state_dict[key].shape[1], -1).sum(dim=0)
                            # stand_vector = torch.zeros(state_dict[key].shape[1], state_dict[key].shape[2] * state_dict[key].shape[3]).type(torch.cuda.FloatTensor)
                            # stand_vector[:] = filter_vector
                            # cos_val = cos(stand_vector, state_dict[key][i].reshape(state_dict[key].shape[1], -1))
                            # l1_norm = state_dict[key][i].reshape(state_dict[key].shape[1], -1).abs().sum(dim=1)
                            # imp_score = l1_norm * (alpha + cos_val.abs() * (1 - alpha))
                            _, j = torch.sort(tmp_score[i])
                            val_mask = j[:rv_idx]
                            val_mask_idx, _ = torch.sort(val_mask)
                            state_dict[key][i,val_mask_idx,:,:] = torch.zeros(3,3).type(torch.cuda.FloatTensor)
              
                    elif key.startswith('prediction_layers.0.bbox_layer.weight'):
                        for i in range(state_dict[key].shape[0]):
                            # filter_vector = state_dict[key][i].reshape(state_dict[key].shape[1], -1).sum(dim=0)
                            # stand_vector = torch.zeros(state_dict[key].shape[1], state_dict[key].shape[2] * state_dict[key].shape[3]).type(torch.cuda.FloatTensor)
                            # stand_vector[:] = filter_vector
                            # cos_val = cos(stand_vector, state_dict[key][i].reshape(state_dict[key].shape[1], -1))
                            # l1_norm = state_dict[key][i].reshape(state_dict[key].shape[1], -1).abs().sum(dim=1)
                            # imp_score = l1_norm * (alpha + cos_val.abs() * (1 - alpha))
                            _, j = torch.sort(tmp_score[i])
                            val_mask = j[:rv_idx]
                            val_mask_idx, _ = torch.sort(val_mask)
                            state_dict[key][i,val_mask_idx,:,:] = torch.zeros(3,3).type(torch.cuda.FloatTensor)
                
                    elif key.startswith('prediction_layers.0.conf_layer.weight'):
                        for i in range(state_dict[key].shape[0]):
                            # filter_vector = state_dict[key][i].reshape(state_dict[key].shape[1], -1).sum(dim=0)
                            # stand_vector = torch.zeros(state_dict[key].shape[1], state_dict[key].shape[2] * state_dict[key].shape[3]).type(torch.cuda.FloatTensor)
                            # stand_vector[:] = filter_vector
                            # cos_val = cos(stand_vector, state_dict[key][i].reshape(state_dict[key].shape[1], -1))
                            # l1_norm = state_dict[key][i].reshape(state_dict[key].shape[1], -1).abs().sum(dim=1)
                            # imp_score = l1_norm * (alpha + cos_val.abs() * (1 - alpha))
                            _, j = torch.sort(tmp_score[i])
                            val_mask = j[:rv_idx]
                            val_mask_idx, _ = torch.sort(val_mask)
                            state_dict[key][i,val_mask_idx,:,:] = torch.zeros(3,3).type(torch.cuda.FloatTensor)
                    
                    elif key.startswith('prediction_layers.0.mask_layer.weight'):
                        for i in range(state_dict[key].shape[0]):
                            # filter_vector = state_dict[key][i].reshape(state_dict[key].shape[1], -1).sum(dim=0)
                            # stand_vector = torch.zeros(state_dict[key].shape[1], state_dict[key].shape[2] * state_dict[key].shape[3]).type(torch.cuda.FloatTensor)
                            # stand_vector[:] = filter_vector
                            # cos_val = cos(stand_vector, state_dict[key][i].reshape(state_dict[key].shape[1], -1))
                            # l1_norm = state_dict[key][i].reshape(state_dict[key].shape[1], -1).abs().sum(dim=1)
                            # imp_score = l1_norm * (alpha + cos_val.abs() * (1 - alpha))
                            _, j = torch.sort(tmp_score[i])
                            val_mask = j[:rv_idx]
                            val_mask_idx, _ = torch.sort(val_mask)
                            state_dict[key][i,val_mask_idx,:,:] = torch.zeros(3,3).type(torch.cuda.FloatTensor)
        
        
        ###Decide to Sensitivity Factor r
        ##1by1 Convolution in semantic_seg_conv
        total_b1 = 0
        for key in list(state_dict.keys()):
            if key.startswith('semantic_seg_conv.weight'):
                total_b1 += state_dict[key].view(-1).shape[0]
        semantic_1by1 = torch.zeros(total_b1)
        index = 0
        for key in list(state_dict.keys()):
            if key.startswith('semantic_seg_conv.weight'):
                tmp_score = state_dict[key].reshape(state_dict[key].shape[0], state_dict[key].shape[1]).abs()
                # for i in range(state_dict[key].shape[0]):
                #     if i // args.filter_group > 0 and i % args.filter_group == 0:
                #         tmp_score[i - args.filter_group : i] = tmp_score[i - args.filter_group : i].sum(dim = 0)

                f_num = tmp_score.shape[0]
                if (f_num // args.filter_group) == 0:
                    tmp_score = tmp_score.sum(dim=0).unsqueeze(0)
                    tmp_score = tmp_score.repeat(state_dict[key].shape[0], 1)
                
                else:
                    div = tmp_score.shape[0] % args.filter_group
                    dif = args.filter_group - div
                    portion = tmp_score.shape[0] // args.filter_group

                    scoring_array = torch.zeros(args.filter_group * (portion + 1), state_dict[key].shape[1])

                    conf_score = tmp_score[-args.filter_group:, :]
                    conf_score = conf_score.sum(dim=0).unsqueeze(0) * args.filter_group / div
                    conf_score = conf_score.repeat(args.filter_group, 1)
                    scoring_array[-args.filter_group :, :] = conf_score
                    
                    pattern_score = tmp_score[:-div , :]
                    pattern_score = pattern_score.permute(1, 0)
                    pattern_score = pattern_score.reshape(pattern_score.shape[0], -1, args.filter_group).sum(dim=2).unsqueeze(2)
                    pattern_score = pattern_score.repeat(1, 1, args.filter_group)
                    pattern_score = pattern_score.reshape(pattern_score.shape[0], -1)
                    pattern_score = pattern_score.permute(1, 0)
                    scoring_array[:-args.filter_group, :] = pattern_score

                    tmp_score[:, :] = scoring_array[:-dif,:]

                size = state_dict[key].shape[1] * state_dict[key].shape[0]
                semantic_1by1[index:(index+size)] = tmp_score.reshape(-1)
                index += size
        y, _ = torch.sort(semantic_1by1)
        thre_index = int(total_b1 * args.ratio)
        thre_semantic = y[thre_index]
        print('\nthreshold of 1by1 semantic segmentation ', thre_semantic)
        
        ###Pruning Process
        for key in list(state_dict.keys()):
            if key.startswith('semantic_seg_conv.weight'):
                tmp_score = state_dict[key].reshape(state_dict[key].shape[0], state_dict[key].shape[1]).abs()
                # for i in range(state_dict[key].shape[0]):
                #     if i // args.filter_group > 0 and i % args.filter_group == 0:
                #         tmp_score[i - args.filter_group : i] = tmp_score[i - args.filter_group : i].sum(dim = 0)
                f_num = tmp_score.shape[0]
                if (f_num // args.filter_group) == 0:
                    tmp_score = tmp_score.sum(dim=0).unsqueeze(0)
                    tmp_score = tmp_score.repeat(state_dict[key].shape[0], 1)
                
                else:
                    div = tmp_score.shape[0] % args.filter_group
                    dif = args.filter_group - div
                    portion = tmp_score.shape[0] // args.filter_group

                    scoring_array = torch.zeros(args.filter_group * (portion + 1), state_dict[key].shape[1])

                    conf_score = tmp_score[-args.filter_group:, :]
                    conf_score = conf_score.sum(dim=0).unsqueeze(0) * args.filter_group / div
                    conf_score = conf_score.repeat(args.filter_group, 1)
                    scoring_array[-args.filter_group :, :] = conf_score
                    
                    pattern_score = tmp_score[:-div , :]
                    pattern_score = pattern_score.permute(1, 0)
                    pattern_score = pattern_score.reshape(pattern_score.shape[0], -1, args.filter_group).sum(dim=2).unsqueeze(2)
                    pattern_score = pattern_score.repeat(1, 1, args.filter_group)
                    pattern_score = pattern_score.reshape(pattern_score.shape[0], -1)
                    pattern_score = pattern_score.permute(1, 0)
                    scoring_array[:-args.filter_group, :] = pattern_score

                    tmp_score[:, :] = scoring_array[:-dif,:]

                mask = torch.tensor(tmp_score.gt(thre_semantic))
                ratio = 1 - torch.sum(mask)/float(state_dict[key].view(-1).shape[0])
                chan = state_dict[key].shape[0]
                rv_idx = int(state_dict[key].shape[1]*ratio)
                if (rv_idx % args.prune_multiple) >= (args.prune_multiple / 2):
                        rv_idx = rv_idx + (args.prune_multiple - rv_idx % args.prune_multiple)
                else:
                    rv_idx = rv_idx - rv_idx % args.prune_multiple     
                if rv_idx == state_dict[key].shape[1]:
                    rv_idx -= args.prune_multiple
            if (ratio == 0):
                pass
            else :
                if key.startswith('semantic_seg_conv.weight'):
                    for i in range(chan):
                        _, j = torch.sort(tmp_score[i])
                        val_mask = j[:rv_idx]
                        val_mask_idx, _ = torch.sort(val_mask)
                        state_dict[key][i,val_mask_idx,:,:] = torch.zeros(1).type(torch.cuda.FloatTensor)


        torch.save(state_dict, os.path.join(args.save, 'yolact_base_0_10.pth'), _use_new_zipfile_serialization=False) 

pruning = Prune()
pruning.load_weights(path)
print('Pruning Proccess finished')
