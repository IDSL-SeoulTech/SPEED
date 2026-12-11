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
from sklearn.cluster import KMeans
import time

parser = argparse.ArgumentParser(description='Prune Yolact')

parser.add_argument('--path', default='weights/', help='Directory for load weight.')
parser.add_argument('--oc_unroll', default=16, type=int, help = '1 : mode 1by1 Conv and 3by3 \n0 : Prune all layers')
parser.add_argument('--ic_unroll', default=16, type=int, help = '1 : mode 1by1 Conv and 3by3 \n0 : Prune all layers')
parser.add_argument('--ratio', default=0.7, type=float, help='Ratio for pruning weights.')
parser.add_argument('--save', default='pruned/', type=str, metavar='PATH', help='path to save pruned model (default : pruned_weights/')
parser.add_argument('--mode', default=1, type=int, help = '1 : mode 1by1 Conv and 3by3 \n0 : Prune all layers')
parser.add_argument('--name', default='50',type=str)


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
        self.clust_var = {}
    def load_weights(self, path):
        '''Loads weights from a compressed save file.'''
        total_3x3=0
        total_1x1=0
        state_dict = torch.load(path)

        #Filter Mixing KMeans Clustering Grouped Kernel Pruning

        if args.mode == 1:
            name = []
            cluster_size = args.oc_unroll
            sensitivity = 1.5
            cos_sim = nn.CosineSimilarity(dim=0, eps=1e-6)
            # for key in list(state_dict.keys()):
            #     if key.find('downsample') < 0:
            #         name.append(key)
                # print(key)
            total_3x3 = 0
            for key in list(state_dict.keys()):
                if key.startswith('module.layer') and (key.find('conv2')>0 or key.find('conv1') > 0) and (key.find('weight')>0):
                    N, C = state_dict[key].shape[0], state_dict[key].shape[1]
                    # clust_num = N // cluster_size
                    total_3x3 += C * N
            global_array_3x3 = torch.zeros(total_3x3)
            glb_idx_3x3 = 0


            print('\nEstimate Global Threshold\n')
            for key in list(state_dict.keys()):
                if key.startswith('module.layer') and (key.find('conv2') > 0 or key.find('conv1') > 0) and (key.find('weight')>0):
                    # print(key)
                    N, C = state_dict[key].shape[0], state_dict[key].shape[1]
                    #Calculate Kernel Norms in each Filter
                    glb_size = C * N

                    tmp_weight = state_dict[key].reshape(N, C, -1)
                    tmp_norm = torch.norm(tmp_weight, dim=2).reshape(N, C)
                    global_array_3x3[glb_idx_3x3 : glb_idx_3x3 + glb_size] = tmp_norm.reshape(-1)
                    glb_idx_3x3 += glb_size                        

            global_array_3x3, _ = global_array_3x3.sort()
            
            # Determine Global Threshold
            glb_thres_3x3 = global_array_3x3[int(total_3x3 * args.ratio)]
            print('\nGlobal Threshold 3x3 ',glb_thres_3x3)
            print()
            
            print('Pruning Process Start!\n')

            for key in list(state_dict.keys()):
                if key.startswith('module.layer1.0.conv1.weight'):
                    pass

                else:
                    if key.startswith('module.layer') and key.find('conv') > 0  and key.endswith('weight'):
                        N, C = state_dict[key].shape[0], state_dict[key].shape[1]
                        num_clust = N // cluster_size
                        tmp_weight = state_dict[key].reshape(N, C, -1)
                        tmp_norm = torch.norm(tmp_weight, dim=2).reshape(-1)
                        mask = torch.tensor(tmp_norm.gt(glb_thres_3x3))
                        # print('mask :', mask)
                        local_rate = 1 - mask.sum() / float(N * C)
                        print(key)
                        # print('tmp_norm :', tmp_norm.shape)
                        print('local pruning rate :', local_rate)

                        if local_rate != 0:            
                            ## Pruning Process
                            PI = int(C * local_rate)
                            if (PI % args.ic_unroll) >= (args.ic_unroll / 2):
                                PI = PI + (args.ic_unroll - PI % args.ic_unroll)
                            else:
                                PI = PI - PI % args.ic_unroll

                            if PI == C:
                                PI -= args.ic_unroll
                            elif PI == 0:
                                PI = args.ic_unroll
                            print('Pruning Index :', PI)
                            tmp_norm = tmp_norm.reshape(num_clust, cluster_size, C).sum(dim=1)
                            for i in range(num_clust):
                                _, sorted_idx = tmp_norm[i].sort()
                                prune_idx = sorted_idx[:PI]
                                # retain_idx = sorted_idx[PI:]
                                state_dict[key][i * cluster_size : (i + 1) * cluster_size, prune_idx] = 0

                        print()
                    
            torch.save(state_dict, os.path.join(args.save, 'L1S_VGG16_'+str(args.ratio)+'.pth'))


        elif args.mode == 2:
            cluster_size = args.oc_unroll
            fc_cluster = 8
            # for key in list(state_dict.keys()):
            #     if key.find('downsample') < 0:
            #         name.append(key)
                # print(key)
            total_3x3 = 0
            for key in list(state_dict.keys()):
                if key.startswith('module.layer') and (key.find('conv2')>0 or key.find('conv1') > 0) and (key.find('weight')>0):
                    N, C = state_dict[key].shape[0], state_dict[key].shape[1]
                    # clust_num = N // cluster_size
                    total_3x3 += C * N
            global_array_3x3 = torch.zeros(total_3x3)
            glb_idx_3x3 = 0
            glb_fc = torch.zeros(4096*5096).type(torch.cuda.FloatTensor)

            print('\nEstimate Global Threshold\n')
            for key in list(state_dict.keys()):
                if key.startswith('module.layer') and (key.find('conv2') > 0 or key.find('conv1') > 0) and (key.find('weight')>0):
                    # print(key)
                    N, C = state_dict[key].shape[0], state_dict[key].shape[1]
                    #Calculate Kernel Norms in each Filter
                    glb_size = C * N

                    tmp_weight = state_dict[key].reshape(N, C, -1)
                    tmp_norm = torch.norm(tmp_weight, dim=2).reshape(N, C)
                    global_array_3x3[glb_idx_3x3 : glb_idx_3x3 + glb_size] = tmp_norm.reshape(-1)
                    glb_idx_3x3 += glb_size

            glb_fc[:4096 * 4096] = state_dict['module.fc2.weight'].reshape(-1).abs()
            glb_fc[-4096000:] = state_dict['module.fc3.weight'].reshape(-1).abs()

            glb_fc, _ = glb_fc.sort()
            glb_thres_fc = glb_fc[-5128304]

            global_array_3x3, _ = global_array_3x3.sort()
            
            # Determine Global Threshold
            glb_thres_3x3 = global_array_3x3[int(total_3x3 * args.ratio)]
            print('\nGlobal Threshold 3x3 ',glb_thres_3x3)
            print()
            
            print('Pruning Process Start!\n')

            for key in list(state_dict.keys()):
                if key.startswith('module.layer1.0.conv1.weight'):
                    pass

                elif 'fc2.weight' in key:
                    o_n, i_n = state_dict[key].shape[0], state_dict[key].shape[1]
                    num_clust = o_n // fc_cluster
                    tmp_weight = state_dict[key].reshape(-1).abs()
                    mask = torch.tensor(tmp_weight.gt(glb_thres_fc))
                    local_rate = 1 - mask.sum() / (4096 * 4096)
                    print('fc2 PR :', local_rate)
                    PI = int(4096 * local_rate)
                    if (PI % args.ic_unroll) >= (args.ic_unroll / 2):
                        PI += (args.ic_unroll - PI % args.ic_unroll)
                    else:
                        PI = PI - PI % args.ic_unroll
                    print('fc2 PI :', PI)
                    tmp_weight = tmp_weight.reshape(num_clust, fc_cluster, -1).sum(dim=1)
                    for i in range(num_clust):
                        _, sorted_idx = tmp_weight[i].sort()
                        prune_idx = sorted_idx[:PI]
                        state_dict[key][i * fc_cluster : (i + 1) * fc_cluster, prune_idx] = 0

                elif 'fc3.weight' in key:
                    o_n, i_n = state_dict[key].shape[0], state_dict[key].shape[1]
                    num_clust = o_n // fc_cluster
                    tmp_weight = state_dict[key].reshape(-1).abs()
                    mask = torch.tensor(tmp_weight.gt(glb_thres_fc))
                    local_rate = 1 - mask.sum() / 4096000
                    print('fc3 PR :', local_rate)
                    PI = int(4096 * local_rate)
                    if (PI % args.ic_unroll) >= (args.ic_unroll / 2):
                        PI += (args.ic_unroll - PI % args.ic_unroll)
                    else:
                        PI = PI - PI % args.ic_unroll
                    print('fc3 PI :', PI)
                    tmp_weight = tmp_weight.reshape(num_clust, fc_cluster, -1).sum(dim=1)
                    for i in range(num_clust):
                        _, sorted_idx = tmp_weight[i].sort()
                        prune_idx = sorted_idx[:PI]
                        state_dict[key][i * fc_cluster : (i + 1) * fc_cluster, prune_idx] = 0

                else:
                    if key.startswith('module.layer') and key.find('conv') > 0  and key.endswith('weight'):
                        N, C = state_dict[key].shape[0], state_dict[key].shape[1]
                        num_clust = N // cluster_size
                        tmp_weight = state_dict[key].reshape(N, C, -1)
                        tmp_norm = torch.norm(tmp_weight, dim=2).reshape(-1)
                        mask = torch.tensor(tmp_norm.gt(glb_thres_3x3))
                        # print('mask :', mask)
                        local_rate = 1 - mask.sum() / float(N * C)
                        print(key)
                        # print('tmp_norm :', tmp_norm.shape)
                        print('local pruning rate :', local_rate)

                        if local_rate != 0:            
                            ## Pruning Process
                            PI = int(C * local_rate)
                            if (PI % args.ic_unroll) >= (args.ic_unroll / 2):
                                PI = PI + (args.ic_unroll - PI % args.ic_unroll)
                            else:
                                PI = PI - PI % args.ic_unroll

                            if PI == C:
                                PI -= args.ic_unroll
                            elif PI == 0:
                                PI = args.ic_unroll
                            print('Pruning Index :', PI,'\tRemaind Index :', int(C-PI))
                            tmp_norm = tmp_norm.reshape(num_clust, cluster_size, C).sum(dim=1)
                            for i in range(num_clust):
                                _, sorted_idx = tmp_norm[i].sort()
                                prune_idx = sorted_idx[:PI]
                                # retain_idx = sorted_idx[PI:]
                                state_dict[key][i * cluster_size : (i + 1) * cluster_size, prune_idx] = 0

                        print()
                
                    
            torch.save(state_dict, os.path.join(args.save, 'VGG16_4096_'+str(args.ratio)+'FC_1024'+'.pth'))
              

pruning = Prune()
pruning.load_weights(path)
print('Pruning Proccess finished')
