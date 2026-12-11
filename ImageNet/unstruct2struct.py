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
parser.add_argument('--save', default='structured/', type=str, metavar='PATH', help='path to save pruned model (default : pruned_weights/')
parser.add_argument('--mode', default=0, type=int, help = '1 : mode 1by1 Conv and 3by3 \n0 : Prune all layers')
parser.add_argument('--ratio', default=0.6, type=float, help='Ratio for pruning weights.')
parser.add_argument('--ic_unroll', default=16, type=int, help = '1 : mode 1by1 Conv and 3by3 \n0 : Prune all layers')
parser.add_argument('--oc_unroll', default=16, type=int, help = '1 : mode 1by1 Conv and 3by3 \n0 : Prune all layers')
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

class Prune(nn.Module):
    def __init__(self):
        print('Kernel Pruning Process Start!')
    def load_weights(self, path):
        '''Loads weights from a compressed save file.'''
        state_dict = torch.load(path)
         
        #ResNet 50 Unstructured Pruning to Structured Pruning 
        if args.mode == 1:
            name = []
            cluster_size = 8
            sensitivity = 1.5
            cos_sim = nn.CosineSimilarity(dim=0, eps=1e-6)
            for key in list(state_dict.keys()):
                if key.find('tracked') < 0:
                    name.append(key)
                # print(key)

            total = 0
            for key in list(state_dict.keys()):
                if key.startswith('module.layer') and key.endswith('conv1.weight'):
                    N, C = state_dict[key].shape[0], state_dict[key].shape[1]
                    clust_num = N // cluster_size
                    total += C * clust_num
            global_array = torch.zeros(total)
            glb_idx = 0

            total_conv2 = 0
            for key in list(state_dict.keys()):
                if key.startswith('module.layer') and key.endswith('conv2.weight'):
                    N, C = state_dict[key].shape[0], state_dict[key].shape[1]
                    clust_num = N // cluster_size
                    total_conv2 += C * clust_num
            global_conv2_array = torch.zeros(total_conv2)
            glb_conv2_idx = 0

            for key in list(state_dict.keys()):
                if key.startswith('module.layer') and (key.find('conv')>0) and (key.find('weight')>0):
                    if key.endswith('conv1.weight'):
                        # print(key)
                        cur_idx = name.index(key)
                        N, C, H, W = state_dict[key].shape[0], state_dict[key].shape[1], state_dict[key].shape[2], state_dict[key].shape[3]
                        num_clust = N // cluster_size
                        filter_group = []

                        #Calculate Kernel Norms in each Filter
                        weight = state_dict[key].reshape(N, C, -1)
                        filter_norm = torch.norm(weight, dim=2)

                        #Normalize kernel norms in each Filter to compare filter's eigen vector
                        filter_norm = F.normalize(filter_norm, p=2, dim=1).cpu()
                        filter_norm = filter_norm.numpy()

                        #KMeans clustering
                        filter_kmeans = KMeans(n_clusters=num_clust, random_state=0).fit(filter_norm)
                        cluster_label = torch.tensor(filter_kmeans.labels_).type(torch.cuda.LongTensor)
                        centroids = torch.tensor(filter_kmeans.cluster_centers_).type(torch.cuda.FloatTensor)
                        filter_norm = torch.tensor(filter_norm).type(torch.cuda.FloatTensor)

                        over_cluster = []
                        under_cluster = []
                        for i in range(num_clust):
                            tmp_label = (cluster_label == i).nonzero().reshape(-1)
                            filter_group.append(tmp_label)
                            if tmp_label.shape[0] > cluster_size:
                                over_cluster.append([i, tmp_label.shape[0]])
                            elif tmp_label.shape[0] < cluster_size:
                                under_cluster.append([i, tmp_label.shape[0]])
                        
                        # print('over cluster num :', len(over_cluster), over_cluster)
                        # print('under cluster num :', len(under_cluster), under_cluster)


                        # print('\nBefore Distribution')
                        # for i in range(len(filter_group)):
                        #     print('cluster size', i, filter_group[i])
                        
                        num = 0
                        if len(under_cluster) > 0:
                            for i in range(len(over_cluster)):
                                num += over_cluster[i][1] - cluster_size
                            released_clust = torch.zeros(num).type(torch.cuda.LongTensor)

                        if len(under_cluster) > 0:
                            lower_idx = 0
                            upper_idx = 0
                            for i in range(len(over_cluster)):
                                over_centroid = centroids[over_cluster[i][0]]
                                filter_norm_idx = filter_group[over_cluster[i][0]]
                                cos_dist = torch.zeros(over_cluster[i][1]).type(torch.cuda.FloatTensor)
                                for k in range(over_cluster[i][1]):
                                    cos_dist[k] = cos_sim(over_centroid, filter_norm[filter_norm_idx[k]]).abs()
                                _, released_idx = cos_dist.sort()
                                filter_norm_idx = filter_norm_idx[released_idx]

                                upper_idx += over_cluster[i][1] - cluster_size
                                released_clust[lower_idx:upper_idx] = filter_norm_idx[:-cluster_size]
                                filter_norm_idx, _ = filter_norm_idx[-cluster_size:].sort()

                                lower_idx += over_cluster[i][1] - cluster_size
                                filter_group[over_cluster[i][0]] = filter_norm_idx
                                # print('after filter_group', filter_group[over_cluster[i][0]])
                                over_cluster[i][1] = cluster_size

                        
                        if len(under_cluster) > 0:
                            for i in range(len(under_cluster)):
                                under_centroid = centroids[under_cluster[i][0]]
                                cos_dist = torch.zeros(released_clust.shape[0]).type(torch.cuda.FloatTensor)
                                for k in range(released_clust.shape[0]):
                                    cos_dist[k] = cos_sim(under_centroid, filter_norm[released_clust[k]]).abs()
                                _, cos_idx = cos_dist.sort()
                                released_clust = released_clust[cos_idx]
                                RFN_num = cluster_size - under_cluster[i][1]

                                RFN_idx = released_clust[-RFN_num:]
                                released_clust = released_clust[:-RFN_num]
                                new_fn_idx = torch.zeros(cluster_size).type(torch.cuda.LongTensor)
                                
                                new_fn_idx[:under_cluster[i][1]] = filter_group[under_cluster[i][0]]
                                new_fn_idx[under_cluster[i][1]:] = RFN_idx
                                filter_group[under_cluster[i][0]], _ = new_fn_idx.sort()
                        
                        # print('\nAfter Distribution')
                        # for i in range(len(filter_group)):
                        #     print('cluster index', i, filter_group[i])
                            
                        
                        # Filter Mixing Stage
                        mixed_index = torch.zeros(cluster_size * len(filter_group)).type(torch.cuda.LongTensor)
                        # print('mixed_index shape :', mixed_index.shape)
                        for i in range(len(filter_group)):
                            mixed_index[i * cluster_size: (i + 1) * cluster_size] = filter_group[i]
                        print(key)
                        val_idx = torch.arange(N).sum()
                        print('mixed_index :', mixed_index.shape, int(mixed_index.sum()), '\tf_num :', N, val_idx)
                        # print('mixed_index :', mixed_index)
                        
                        # print(name[cur_idx+5])
                        print()
                        state_dict[name[cur_idx]] = state_dict[name[cur_idx]][mixed_index]
                        filter_norm = filter_norm[mixed_index]
                        
                        # BN Mixing Stage
                        # print(name[cur_idx + 1])                        
                        # print(name[cur_idx + 2])
                        # print(name[cur_idx + 3])
                        # print(name[cur_idx + 4])
                        state_dict[name[cur_idx + 1]] = state_dict[name[cur_idx + 1]][mixed_index]
                        state_dict[name[cur_idx + 2]] = state_dict[name[cur_idx + 2]][mixed_index]
                        state_dict[name[cur_idx + 3]] = state_dict[name[cur_idx + 3]][mixed_index]
                        state_dict[name[cur_idx + 4]] = state_dict[name[cur_idx + 4]][mixed_index]
                        
                        # Kernel Mixing Stage
                        # print(name[cur_idx + 5])
                        state_dict[name[cur_idx + 5]] = state_dict[name[cur_idx + 5]][:, mixed_index]

                        glb_size = C * num_clust

                        ## Calculate Cluster Variance
                        variance = torch.zeros(num_clust).type(torch.cuda.FloatTensor)
                        for i in range(num_clust):
                            dist = filter_norm[i * 8 : (i + 1) * 8] - centroids[i]
                            variance[i] = torch.mean(torch.linalg.norm(dist, axis=1))
                        variance = variance.unsqueeze(1)
                        self.clust_var[name[cur_idx]] = variance.clone()

                        # print('variance', variance)
                        # layer_clust_var = variance.mean()
                        # print('layer_clust_var', layer_clust_var)
                        tmp_weight = state_dict[name[cur_idx]].reshape(N, C, -1)
                        tmp_norm = torch.norm(tmp_weight, dim=2).reshape(num_clust, cluster_size, C)
                        tmp_norm = tmp_norm.sum(dim=1) * (sensitivity + variance)
                        
                        global_array[glb_idx : glb_idx + glb_size] = tmp_norm.reshape(-1)
                        glb_idx += glb_size
                    
                    elif key.endswith('conv2.weight'): # or key.endswith('conv2.weight'):
                        # print(key)
                        cur_idx = name.index(key)
                        N, C, H, W = state_dict[key].shape[0], state_dict[key].shape[1], state_dict[key].shape[2], state_dict[key].shape[3]
                        num_clust = N // cluster_size

                        #Calculate Kernel Norms in each Filter
                        weight = state_dict[key].reshape(N, C, -1)
                        filter_norm = torch.norm(weight, dim=2)

                        glb_size = C * num_clust

                        # print('variance', variance)
                        # layer_clust_var = variance.mean()
                        # print('layer_clust_var', layer_clust_var)
                        tmp_weight = state_dict[name[cur_idx]].reshape(N, C, -1)
                        tmp_norm = torch.norm(tmp_weight, dim=2).reshape(num_clust, cluster_size, C)
                        tmp_norm = tmp_norm.sum(dim=1)
                        
                        global_conv2_array[glb_conv2_idx : glb_conv2_idx + glb_size] = tmp_norm.reshape(-1)
                        glb_conv2_idx += glb_size
                        
            global_array, _ = global_array.sort()
            global_conv2_array, _ = global_conv2_array.sort()
            
            # Determine Global Threshold
            glb_thres = global_array[int(total * args.ratio)]
            glb_conv2_thres = global_conv2_array[int(total_conv2 * args.ratio)]
            print('\nGlobal Threshold ',glb_thres)
            print('Global CONV2 Threshold ',glb_conv2_thres)
            print()
                        
            for key in list(state_dict.keys()):
                if key.startswith('module.layer') and (key.find('conv')>0) and (key.find('weight')>0):
                    if key.endswith('conv1.weight'):
                        N, C = state_dict[key].shape[0], state_dict[key].shape[1]
                        num_clust = N // cluster_size
                        tmp_weight = state_dict[key].reshape(N, C, -1)
                        tmp_norm = torch.norm(tmp_weight, dim=2).reshape(num_clust, cluster_size, C)
                        tmp_norm = tmp_norm.sum(dim=1) * (sensitivity + self.clust_var[key])
                        mask = torch.tensor(tmp_norm.gt(glb_thres))
                        # print('mask :', mask)
                        local_rate = 1 - mask.sum() / float(tmp_norm.shape[1] * tmp_norm.shape[0])
                        print(key)
                        print('tmp_norm :', tmp_norm.shape)
                        print('local pruning rate :', local_rate)
                        

                    #Decide Differenct Threshold
                    elif key.endswith('conv2.weight'):
                        N, C = state_dict[key].shape[0], state_dict[key].shape[1]
                        num_clust = N // cluster_size
                        tmp_weight = state_dict[key].reshape(N, C, -1)
                        tmp_norm = torch.norm(tmp_weight, dim=2).reshape(num_clust, cluster_size, C)
                        tmp_norm = tmp_norm.sum(dim=1)
                        mask = torch.tensor(tmp_norm.gt(glb_conv2_thres))
                        # print('mask :', mask)
                        local_rate = 1 - mask.sum() / float(tmp_norm.shape[1] * tmp_norm.shape[0])
                        print(key)
                        print('tmp_norm :', tmp_norm.shape)
                        print('local pruning rate :', local_rate)

                    ## Pruning Process
                    PI = int(C * local_rate)
                    if PI == C:
                        PI -= 1
                    print('Pruning Index :', PI)
                    for i in range(num_clust):
                        _, sorted_idx = tmp_norm[i].sort()
                        prune_idx = sorted_idx[:PI]
                        # retain_idx = sorted_idx[PI:]
                        state_dict[key][i * cluster_size : (i + 1) * cluster_size, prune_idx] = 0
                        # prune_mask[key][i * cluster_size : (i + 1) * cluster_size] = prune_idx
                    print()
                                        
            torch.save(state_dict, os.path.join(args.save, 'FMGKP_ResNet50_sens_'+str(sensitivity)+'_'+str(args.ratio)+'.pth'))


        elif args.mode==2:
            for key in list(state_dict.keys()):
                if ('module.layer1.0.' in key or 'module.layer2.0.' in key) and 'weight' in key:
                    quant_w, scale = quant(state_dict[key], 8)
                    state_dict[key] = quant_w
                    scale_name = key[:-6]+'scale'
                    state_dict[scale_name] = scale

                elif 'conv' in key and key.endswith('weight'):
                    ## Pruning Process ##
                    N, C, H, W = state_dict[key].shape
                    mask = state_dict[key] != 0
                    retain = mask.sum()
                    retain_C = int(retain / (N * H * W))
                    print(key, '\tretain_C :', retain_C)
                    state_dict[key] = state_dict[key][:, :retain_C, :, :]

                    ## Quantization Process ##                
                    quant_w, scale = quant(state_dict[key], 8)
                    state_dict[key] = quant_w
                    scale_name = key[:-6]+'scale'
                    state_dict[scale_name] = scale

                elif 'fc1.weight' in key:
                    quant_w, scale = quant(state_dict[key], 8)
                    state_dict[key] = quant_w
                    scale_name = key[:-6]+'scale'
                    state_dict[scale_name] = scale
                
                elif 'fc2.weight' in key or 'fc3.weight' in key:
                    N, C = state_dict[key].shape
                    mask = state_dict[key] != 0
                    retain = mask.sum()
                    retain_C = int(retain / N)
                    print(key, '\tretain_C :', retain_C)
                    state_dict[key] = state_dict[key][:,:retain_C]

                    ## Quantization Process ##                
                    quant_w, scale = quant(state_dict[key], 8)
                    state_dict[key] = quant_w
                    scale_name = key[:-6]+'scale'
                    state_dict[scale_name] = scale

            torch.save(state_dict, os.path.join(args.save, 'QP_VGG16_structured.pth'))

          
        else:
            name = []
            cluster_size = args.oc_unroll
            sensitivity = 1.5
            cos_sim = nn.CosineSimilarity(dim=0, eps=1e-6)
            for key in list(state_dict.keys()):
                name.append(key)
                # print(key)

            total_1by1 = 0
            total_3by3 = 0
            #1by1 threshold
            for key in list(state_dict.keys()):
                if key.startswith('module.layer') and (key.endswith('conv1.weight') or key.endswith('conv3.weight') or key.endswith('downsample.0.weight')):
                    N, C = state_dict[key].shape[0], state_dict[key].shape[1]
                    total_1by1 += C * N
            glb_1by1_array = torch.zeros(total_1by1)
            glb_1by1_idx = 0

            for key in list(state_dict.keys()):
                if key.startswith('module.layer') and (key.endswith('conv1.weight') or key.endswith('conv3.weight') or key.endswith('downsample.0.weight')):
                    # print(key)
                    cur_idx = name.index(key)
                    N, C, H, W = state_dict[key].shape[0], state_dict[key].shape[1], state_dict[key].shape[2], state_dict[key].shape[3]
                    glb_size = C * N
                    glb_1by1_array[glb_1by1_idx : glb_1by1_idx + glb_size] = state_dict[key].reshape(-1).abs()
                    glb_1by1_idx += glb_size
                        
            glb_1by1_array, _ = glb_1by1_array.sort()

            #3by3 threshold
            for key in list(state_dict.keys()):
                if key.startswith('module.layer') and key.endswith('conv2.weight'):
                    N, C = state_dict[key].shape[0], state_dict[key].shape[1]
                    total_3by3 += C * N
            glb_3by3_array = torch.zeros(total_3by3)
            glb_3by3_idx = 0

            for key in list(state_dict.keys()):
                if key.startswith('module.layer') and key.endswith('conv2.weight'):
                    cur_idx = name.index(key)
                    N, C, H, W = state_dict[key].shape[0], state_dict[key].shape[1], state_dict[key].shape[2], state_dict[key].shape[3]
                    glb_size = C * N
                    weight = state_dict[key].reshape(N, C, -1)
                    glb_3by3_array[glb_3by3_idx : glb_3by3_idx + glb_size] = torch.norm(weight, dim=2).reshape(-1)
                    glb_3by3_idx += glb_size
                        
            glb_3by3_array, _ = glb_3by3_array.sort()
            
            # Determine Global Threshold
            glb_thres_3by3 = glb_3by3_array[int(total_3by3 * args.ratio)]
            glb_thres_1by1 = glb_1by1_array[int(total_1by1 * args.ratio)]
            print('\nGlobal 3by3 Threshold ', glb_thres_3by3)
            print('Global 1by1 Threshold ', glb_thres_1by1)
            print()
                        
            for key in list(state_dict.keys()):
                if key.startswith('module.layer') and (key.endswith('conv1.weight') or key.endswith('conv3.weight') or key.endswith('downsample.0.weight')):
                    N, C = state_dict[key].shape[0], state_dict[key].shape[1]
                    c_num = N // cluster_size
                    tmp_weight = state_dict[key].reshape(N, C, -1)
                    tmp_norm = state_dict[key].reshape(N, C).abs()
                    mask = torch.tensor(tmp_norm.gt(glb_thres_1by1))
                    local_rate = (1 - mask.sum() / float(tmp_norm.shape[1] * tmp_norm.shape[0]))
                    print(key)
                    print('tmp_norm :', tmp_norm.shape)
                    print('local pruning rate :', local_rate)
                    
                    clust_norm = tmp_norm.reshape(c_num, cluster_size, C).sum(dim=1)
                        
                    ## Pruning Process
                    PI = int(C * local_rate)
                    if PI == C:
                        PI -= 1
                    print('Pruning Index :', PI)
                    for i in range(c_num):
                        _, sorted_idx = clust_norm[i].sort()
                        prune_idx = sorted_idx[:PI]
                        # retain_idx = sorted_idx[PI:]
                        state_dict[key][i * cluster_size : (i + 1) * cluster_size, prune_idx] = 0
                    print()
                
                elif key.startswith('module.layer') and key.endswith('conv2.weight'):
                    N, C = state_dict[key].shape[0], state_dict[key].shape[1]
                    c_num = N // cluster_size
                    tmp_weight = state_dict[key].reshape(N, C, -1)
                    tmp_norm = torch.norm(tmp_weight, dim=2)
                    mask = torch.tensor(tmp_norm.gt(glb_thres_3by3))
                    local_rate = (1 - mask.sum() / float(tmp_norm.shape[1] * tmp_norm.shape[0]))
                    print(key)
                    print('tmp_norm :', tmp_norm.shape)
                    print('local pruning rate :', local_rate)
                    
                    clust_norm = tmp_norm.reshape(c_num, cluster_size, C).sum(dim=1)
                        
                    ## Pruning Process
                    PI = int(C * local_rate)
                    if PI == C:
                        PI -= 1
                    print('Pruning Index :', PI)
                    for i in range(c_num):
                        _, sorted_idx = clust_norm[i].sort()
                        prune_idx = sorted_idx[:PI]
                        # retain_idx = sorted_idx[PI:]
                        state_dict[key][i * cluster_size : (i + 1) * cluster_size, prune_idx] = 0
                    print()

            torch.save(state_dict, os.path.join(args.save, 'Simple_L1norm_ResNet50_'+str(args.ratio)+'.pth'))


def quant(x, bit):
    max_val = x.max()
    min_val = x.min()
    bits = 2.0 ** bit - 1
    scale = (max_val - min_val) / bits

    q = torch.round(x / scale).type(torch.int8)
    return q, scale


pruning = Prune()
pruning.load_weights(path)
print('Pruning Proccess finished')
