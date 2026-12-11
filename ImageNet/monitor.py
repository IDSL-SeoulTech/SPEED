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
parser.add_argument('--cluster_size', default=16, type=int, help = '1 : mode 1by1 Conv and 3by3 \n0 : Prune all layers')
parser.add_argument('--mode', default=1, type=int, help = '1 : mode 1by1 Conv and 3by3 \n0 : Prune all layers')
args = parser.parse_args()

o_path = args.path
# g_path = args.path2
# print('path :', path)
weight = torch.load(o_path)
# g_weight = torch.load(g_path)

c_size = args.cluster_size  #cluster size

if args.mode == 1:
    for key in list(weight.keys()):
        if key.find('fg_conv') > 0 and key.startswith('module.layer'):
            N, C = weight[key].shape[0], weight[key].shape[1]
            cluster_num = N // c_size
            if key.find('dw') > 0:
                name = key[:-15] + key[-11:]
            else:
                name = key[:-15] + key[-12:]
            wt = weight[name].clone()
            enh_wt = weight[key].clone()
            # print(key)
            print(name)
            
            for i in range(cluster_num):
                rest_idx = torch.arange(weight[name].shape[1]).type(torch.LongTensor) + 1
                rest_idx[i * C : (i + 1) * C] = 0
                rest_idx = rest_idx.nonzero().reshape(-1)
                wt[i * c_size : (i + 1) * c_size, i * C : (i + 1) * C] += enh_wt[i * c_size : (i + 1) * c_size]
                print('G',i, ' Origin wt : ', "{:.4f}".format(float(weight[name][i * c_size : (i + 1) * c_size, i * C : (i + 1) * C].abs().sum() / weight[name][i * c_size : (i + 1) * c_size, i * C : (i + 1) * C].reshape(-1).shape[0])), 
                      '\tMerged wt :', "{:.4f}".format(float(wt[i * c_size : (i + 1) * c_size, i * C : (i + 1) * C].abs().sum() / wt[i * c_size : (i + 1) * c_size, i * C : (i + 1) * C].reshape(-1).shape[0])),
                      '\tRest wt :', "{:.4f}".format(float(weight[name][i * c_size : (i + 1) * c_size, rest_idx].abs().sum() / weight[name][i * c_size : (i + 1) * c_size, rest_idx].reshape(-1).shape[0])))

            print()

elif args.mode == 2:
    for key in list(weight.keys()):
        if key.find('fg_a') > 0 and key.startswith('module.layer'):
            N, C = weight[key].shape[0], weight[key].shape[1]
            cluster_num = N // c_size
            name = key[:-17] + key[-12:]
            name_b = key[:-17] + 'fg_b' + key[-13:]
            # print(key)
            print(name)
            # print(name_b)
            # exit()

            wt = weight[name].clone()
            ds_a_wt = weight[key].clone()
            ds_b_wt = weight[name_b].clone()
            
            for i in range(cluster_num):
                rest_idx = torch.arange(weight[name].shape[1]).type(torch.LongTensor) + 1
                rest_idx[i * C : (i + 1) * C] = 0
                rest_idx = rest_idx.nonzero().reshape(-1)
                wt[i * c_size : (i + 1) * c_size, i * C : (i + 1) * C] += ds_a_wt[i * c_size : (i + 1) * c_size] + ds_b_wt[i * c_size : (i + 1) * c_size]
                print('G',i, ' Origin wt : ', "{:.4f}".format(float(weight[name][i * c_size : (i + 1) * c_size, i * C : (i + 1) * C].abs().sum() / weight[name][i * c_size : (i + 1) * c_size, i * C : (i + 1) * C].reshape(-1).shape[0])), 
                      '\tMerged wt :', "{:.4f}".format(float(wt[i * c_size : (i + 1) * c_size, i * C : (i + 1) * C].abs().sum() / wt[i * c_size : (i + 1) * c_size, i * C : (i + 1) * C].reshape(-1).shape[0])),
                      '\tRest wt :', "{:.4f}".format(float(weight[name][i * c_size : (i + 1) * c_size, rest_idx].abs().sum() / weight[name][i * c_size : (i + 1) * c_size, rest_idx].reshape(-1).shape[0])))

            print()

elif args.mode == 3:
    for key in list(weight.keys()):
        if key.find('conv') > 0 and key.endswith('weight'):
            N, C = weight[key].shape[0], weight[key].shape[1]
            cluster_num = N // c_size
            enh_C = C // cluster_num
            print(key)
            wt = weight[key].clone()
            
            for i in range(cluster_num):
                rest_idx = torch.arange(wt.shape[1]).type(torch.LongTensor) + 1
                rest_idx[i * enh_C : (i + 1) * enh_C] = 0
                rest_idx = rest_idx.nonzero().reshape(-1)
                enh_wt_num = wt[i * c_size : (i + 1) * c_size, i * enh_C : (i + 1) * enh_C].reshape(-1).shape[0]
                rest_wt_num = wt[i * c_size : (i + 1) * c_size, rest_idx].reshape(-1).shape[0]
                print('G',i, ' Enhanced wt : ', "{:.4f}".format(float(wt[i * c_size : (i + 1) * c_size, i * enh_C : (i + 1) * enh_C].abs().sum() / enh_wt_num)), 
                      '\tRest wt :', "{:.4f}".format(float(wt[i * c_size : (i + 1) * c_size, rest_idx].abs().sum() / rest_wt_num)))
                    #   ,'\tEnhanced wt num :', enh_wt_num, '\tRest wt num :', rest_wt_num)

            print()

elif args.mode == 4:
    for key in list(weight.keys()):
        if key.find('fg_conv') > 0 and key.startswith('module.layer'):
            N, C = weight[key].shape[0], weight[key].shape[1]
            cluster_num = N // c_size
            if key.find('dw') > 0:
                name = key[:-15] + key[-11:]
            else:
                name = key[:-15] + key[-12:]
            wt = weight[name].clone()
            enh_wt = weight[key].clone()
            # print(key)
            print(name)
            
            for i in range(cluster_num):
                rest_idx = torch.arange(weight[name].shape[1]).type(torch.LongTensor) + 1
                rest_idx[i * C : (i + 1) * C] = 0
                rest_idx = rest_idx.nonzero().reshape(-1)
                wt[i * c_size : (i + 1) * c_size, i * C : (i + 1) * C] += enh_wt[i * c_size : (i + 1) * c_size]
                print('G',i, ' Origin wt : ', "{:.4f}".format(float(weight[name][i * c_size : (i + 1) * c_size, i * C : (i + 1) * C].abs().sum() / weight[name][i * c_size : (i + 1) * c_size, i * C : (i + 1) * C].reshape(-1).shape[0])), 
                      '\tParallel wt :', "{:.4f}".format(float(enh_wt[i * c_size : (i + 1) * c_size].abs().sum() / enh_wt[i * c_size : (i + 1) * c_size].reshape(-1).shape[0])))

            print()

####Half & Half####
#####   BS    #####
elif args.mode == 5:
    for key in list(weight.keys()):
        if key.find('fg_conv') > 0 and key.startswith('module.layer'):
            N, C = weight[key].shape[0], weight[key].shape[1]
            cluster_num = N // c_size
            if key.find('dw') > 0:
                name = key[:-15] + key[-11:]
            else:
                name = key[:-15] + key[-12:]
            wt = weight[name].clone()
            enh_wt = weight[key].clone()
            # print(key)
            print(name)
            
            for i in range(cluster_num):
                rest_idx = torch.arange(weight[name].shape[1]).type(torch.LongTensor) + 1
                rest_idx[i * C : (i + 1) * C] = 0
                rest_idx = rest_idx.nonzero().reshape(-1)
                wt[i * c_size : (i + 1) * c_size, i * C : (i + 1) * C] += enh_wt[i * c_size : (i + 1) * c_size]
                print('G',i, ' Origin wt : ', "{:.4f}".format(float(weight[name][i * c_size : (i + 1) * c_size, i * C : (i + 1) * C].abs().sum() / weight[name][i * c_size : (i + 1) * c_size, i * C : (i + 1) * C].reshape(-1).shape[0])), 
                      '\tParallel wt :', "{:.4f}".format(float(enh_wt[i * c_size : (i + 1) * c_size].abs().sum() / enh_wt[i * c_size : (i + 1) * c_size].reshape(-1).shape[0])),
                      '\tMerged wt :', "{:.4f}".format(float(wt[i * c_size : (i + 1) * c_size, i * C : (i + 1) * C].abs().sum() / wt[i * c_size : (i + 1) * c_size, i * C : (i + 1) * C].reshape(-1).shape[0])),
                      '\tRest wt :', "{:.4f}".format(float(weight[name][i * c_size : (i + 1) * c_size, rest_idx].abs().sum() / weight[name][i * c_size : (i + 1) * c_size, rest_idx].reshape(-1).shape[0])))

            print()
        
        elif key.find('conv') > 0 and (key.startswith('module.layer1') or key.startswith('module.layer2')):
            N, C = weight[key].shape[0], weight[key].shape[1]
            cluster_num = N // c_size
            enh_C = C // cluster_num
            print(key)
            wt = weight[key].clone()
            
            for i in range(cluster_num):
                rest_idx = torch.arange(wt.shape[1]).type(torch.LongTensor) + 1
                rest_idx[i * enh_C : (i + 1) * enh_C] = 0
                rest_idx = rest_idx.nonzero().reshape(-1)
                enh_wt_num = wt[i * c_size : (i + 1) * c_size, i * enh_C : (i + 1) * enh_C].reshape(-1).shape[0]
                rest_wt_num = wt[i * c_size : (i + 1) * c_size, rest_idx].reshape(-1).shape[0]
                print('G',i, ' Enhanced wt : ', "{:.4f}".format(float(wt[i * c_size : (i + 1) * c_size, i * enh_C : (i + 1) * enh_C].abs().sum() / enh_wt_num)), 
                      '\tRest wt :', "{:.4f}".format(float(wt[i * c_size : (i + 1) * c_size, rest_idx].abs().sum() / rest_wt_num)))
                    #   ,'\tEnhanced wt num :', enh_wt_num, '\tRest wt num :', rest_wt_num)

            print()


###  Double Magnitude Strengthen  ###
elif args.mode == 6:
    for key in list(weight.keys()):
        if key.find('fg_conv') > 0 and key.endswith('weight'):
            N, C = weight[key].shape[0], weight[key].shape[1]
            cluster_num = N // c_size
            loc_fg = key.find('fg_')
            origin_name = key[:loc_fg] + key[loc_fg + 3:]
            name_fg2 = key[:loc_fg + 2] + '2_' + key[loc_fg + 3:]
            origin_wt = weight[origin_name].clone()
            fg_wt = weight[key]
            fg2_wt = weight[name_fg2]
            enh_C = fg_wt.shape[1]
            
            for i in range(cluster_num):
                rest_idx = torch.arange(origin_wt.shape[1]).type(torch.LongTensor) + 1
                rest_idx[i * C : (i + 1) * C] = 0
                rest_idx = rest_idx.nonzero().reshape(-1)
                merged_wt = origin_wt[i * c_size : (i + 1) * c_size, i * C : (i + 1) * C] + fg_wt[i * c_size : (i + 1) * c_size] + fg2_wt[i * c_size : (i + 1) * c_size]

                print('G',i, ' Origin wt : ', "{:.4f}".format(float(origin_wt[i * c_size : (i + 1) * c_size, i * C : (i + 1) * C].abs().sum() / origin_wt[i * c_size : (i + 1) * c_size, i * C : (i + 1) * C].reshape(-1).shape[0])), 
                      '\tParallel1 wt :', "{:.4f}".format(float(fg_wt[i * c_size : (i + 1) * c_size].abs().sum() / fg_wt[i * c_size : (i + 1) * c_size].reshape(-1).shape[0])),
                      '\tParallel2 wt :', "{:.4f}".format(float(fg2_wt[i * c_size : (i + 1) * c_size].abs().sum() / fg2_wt[i * c_size : (i + 1) * c_size].reshape(-1).shape[0])),
                      '\tMerge wt :', "{:.4f}".format(float(merged_wt.abs().sum() / merged_wt.reshape(-1).shape[0])))

            print()

print()
print('Finished')
print()