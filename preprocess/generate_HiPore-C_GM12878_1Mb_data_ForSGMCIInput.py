import numpy as np
import pandas as pd
import cooler
# import strawC
from scipy.io import mmread
from scipy import sparse as sps

import math
import random
import torch
import os

from pybloom_live import BloomFilter

from itertools import combinations, product
from tqdm import tqdm, trange
from collections import OrderedDict

import networkx as nx
from torch.nn.utils.rnn import pad_sequence

from collections import Counter

import sys
sys.path.append("..") 
from utils import utils

### 负样本生成: random / strict
def neighbor_check(temp, data_dict):
    return tuple(temp) in data_dict

def generate_RNS_negative(x, weight, dict1, neg_num=3, min_dis=2):
    ## random select negative samples.
    print('RNS sampling ...')
    if len(weight) == 0:
        weight = torch.ones(len(x), dtype=torch.float)

    min_size, max_size = min([len(j) for j in x]), max([len(j) for j in x])

    nodes = np.arange(node_num)

    neg_list = []
    neg_weight = []

    for j, sample in tqdm(enumerate(x)):
        for i in range(int(math.ceil(neg_num))):

            decompose_sample = np.copy(sample)

            temp = np.copy(decompose_sample)
            trial = 0

            while neighbor_check(temp, dict1[len(temp)]):
                trial += 1
                if trial >= 10000:
                    temp = ""
                    break
                
                temp = sorted(np.random.choice(nodes, decompose_sample.shape[-1]))

                dis_list = []
                for k in range(len(temp) - 1):
                    dis_list.append(temp[k+1] - temp[k])
                if np.min(dis_list) < min_dis:
                    temp = np.copy(decompose_sample)

            if len(temp) > 0:
                neg_list.append(temp)
                neg_weight.append(weight[j])

    neg_list = np.array(neg_list, dtype='object')
    neg_weight = np.array(neg_weight)

    return neg_list, neg_weight


def generate_BNS_negative(x, weight, dict1, neg_num=3, min_dis=2):
    ## select negative samples: change nodes from pos samples, The changed node numbers follow a binomial distribution.
    print('BNS sampling ...')

    min_size, max_size = min([len(j) for j in x]), max([len(j) for j in x])
    if len(weight) == 0:
        weight = torch.ones(len(x), dtype=torch.float)

    change_num_list = [[] for i in range(max_size + 1)]
    for s in range(min_size, max_size + 1):
        change_num = np.random.binomial(
                            s, 0.5, int(len(x) * (math.ceil(neg_num) * 2)))
        change_num = change_num[change_num != 0]

        change_num_list[s] = list(change_num)

    neg_list = []
    neg_weight = []

    for j, sample in tqdm(enumerate(x)):
        for i in range(int(math.ceil(neg_num))):

            decompose_sample = np.copy(sample)
            list1 = change_num_list[decompose_sample.shape[-1]]
            change_num = list1.pop()  ### 得到需要替换的节点数
            changes = np.random.choice(
                np.arange(decompose_sample.shape[-1]), change_num, replace=False)  ### 确定正样本中的哪几个节点需要替换
            temp = np.copy(decompose_sample)
            trial = 0

            while neighbor_check(temp, dict1[(len(temp))]):
                temp = np.copy(decompose_sample)
                trial += 1
                if trial >= 10000:
                    temp = ""
                    break

                for change in changes:
                    if temp[change] not in node2chrom:
                        print(temp, decompose_sample)
                    chrom = node2chrom[temp[change]]
                    start, end = chrom_range[chrom]

                    temp[change] = int(
                        math.floor(
                            (end - start) * random.random())) + start  ### 对节点进行替换

                temp = list(set(temp))

                if len(temp) < len(decompose_sample):
                    ### 若得到的负样本temp的节点数和正样本decompose_sample不一样，continue循环
                    temp = np.copy(decompose_sample)
                    continue

                temp.sort()
                dis_list = []
                for k in range(len(temp) - 1):
                    dis_list.append(temp[k + 1] - temp[k])
                if np.min(dis_list) < min_dis:
                    temp = np.copy(decompose_sample)

            if i == 0:
                size_list.append(len(decompose_sample))
            if len(temp) > 0:
                neg_list.append(temp)
                neg_weight.append(weight[j])

    neg_list = np.array(neg_list, dtype='object')
    neg_weight = np.array(neg_weight)

    return neg_list, neg_weight


def generate_SNS_negative(x, weight, dict1, neg_num=3, min_dis=2):
    ## strict negative samples: change only one node from pos samples (Inspired by Wu Yunyi).
    print('SNS sampling ...')

    min_size, max_size = min([len(j) for j in x]), max([len(j) for j in x])
    if len(weight) == 0:
        weight = torch.ones(len(x), dtype=torch.float)

    neg_list = []
    neg_weight = []

    for j, sample in tqdm(enumerate(x)):
        for i in range(int(math.ceil(neg_num))):

            decompose_sample = np.copy(sample)
            change_num = 1  ### 这种负样本挑选方式每次只替换正样本中的一个节点
            changes = np.random.choice(
                np.arange(decompose_sample.shape[-1]), change_num, replace=False)
            temp = np.copy(decompose_sample)
            trial = 0

            while neighbor_check(temp, dict1[(len(temp))]):
                temp = np.copy(decompose_sample)
                trial += 1
                if trial >= 10000:
                    temp = ""
                    break

                for change in changes:
                    if temp[change] not in node2chrom:
                        print(temp, decompose_sample)
                    chrom = node2chrom[temp[change]]
                    start, end = chrom_range[chrom]

                    temp[change] = int(
                        math.floor(
                            (end - start) * random.random())) + start

                temp = list(set(temp))

                if len(temp) < len(decompose_sample):
                    temp = np.copy(decompose_sample)
                    continue

                temp.sort()
                dis_list = []
                for k in range(len(temp) - 1):
                    dis_list.append(temp[k + 1] - temp[k])
                if np.min(dis_list) < min_dis:
                    temp = np.copy(decompose_sample)

            if i == 0:
                size_list.append(len(decompose_sample))
            if len(temp) > 0:
                neg_list.append(temp)
                neg_weight.append(weight[j])

    neg_list = np.array(neg_list, dtype='object')
    neg_weight = np.array(neg_weight)

    return neg_list, neg_weight

def get_df_data(data: list, weight: list, class_type: int, data_type: str):
    data_is = []
    weight_is = []
    class_types = []
    data_types = []

    for i, data_i in enumerate(data):
        # print(data_i)
        data_i = '-'.join([str(x) for x in data_i])
        data_is.append(data_i)
        weight_is.append(weight[i])
        class_types.append(class_type)
        data_types.append(data_type)

    df_data_pos_train = pd.DataFrame({
            'Subgraph': data_is,
            'Class_type': class_types,
            'Data_type': data_types,
            'Weight': weight_is
        })
    
    return df_data_pos_train

def get_final_data(data_pos, data_pos_weight, data_neg, data_neg_weight):
    ##### split data of each chromosome into train/validation/test data.
    pos_index = np.arange(len(data_pos))
    neg_index = np.arange(len(data_neg))

    ############ pos split
    np.random.shuffle(pos_index)

    train_split = int(0.8 * len(pos_index))
    val_split = int(0.1 * len(pos_index))

    train_data_pos = data_pos[pos_index[:train_split]]
    val_data_pos = data_pos[pos_index[train_split:(train_split+val_split)]]
    test_data_pos = data_pos[pos_index[(train_split+val_split): ]]

    train_data_pos_weight = data_pos_weight[pos_index[:train_split]]
    val_data_pos_weight = data_pos_weight[pos_index[train_split:(train_split+val_split)]]
    test_data_pos_weight = data_pos_weight[pos_index[(train_split+val_split): ]]

    ########### neg split
    np.random.shuffle(neg_index)
    train_split = int(0.8 * len(neg_index))
    val_split = int(0.1 * len(neg_index))

    train_data_neg = data_neg[neg_index[:train_split]]
    val_data_neg = data_neg[neg_index[train_split:(train_split+val_split)]]
    test_data_neg = data_neg[neg_index[(train_split+val_split): ]]

    train_data_neg_weight = data_neg_weight[neg_index[:train_split]]
    val_data_neg_weight = data_neg_weight[neg_index[train_split:(train_split+val_split)]]
    test_data_neg_weight = data_neg_weight[neg_index[(train_split+val_split): ]]

    ##### 5. output pos/neg subgraph samples.
    # Weight = observed MCI frequency; Methods require counts > 1 (Weight > 1).
    # Prefer preprocess.negative_sampling.get_final_data which enforces this.

    def _keep_weight_gt_one(data, weight):
        data = np.asarray(data, dtype=object)
        weight = np.asarray(weight, dtype=np.float64).reshape(-1)
        mask = weight > 1
        return data[mask], weight[mask]

    train_data_pos, train_data_pos_weight = _keep_weight_gt_one(train_data_pos, train_data_pos_weight)
    val_data_pos, val_data_pos_weight = _keep_weight_gt_one(val_data_pos, val_data_pos_weight)
    test_data_pos, test_data_pos_weight = _keep_weight_gt_one(test_data_pos, test_data_pos_weight)
    train_data_neg, train_data_neg_weight = _keep_weight_gt_one(train_data_neg, train_data_neg_weight)
    val_data_neg, val_data_neg_weight = _keep_weight_gt_one(val_data_neg, val_data_neg_weight)
    test_data_neg, test_data_neg_weight = _keep_weight_gt_one(test_data_neg, test_data_neg_weight)

    df_data_pos_train = get_df_data(train_data_pos, train_data_pos_weight, class_type=1, data_type='train')
    df_data_neg_train = get_df_data(train_data_neg, train_data_neg_weight, class_type=0, data_type='train')

    df_data_pos_val = get_df_data(val_data_pos, val_data_pos_weight, class_type=1, data_type='val')
    df_data_neg_val = get_df_data(val_data_neg, val_data_neg_weight, class_type=0, data_type='val')

    df_data_pos_test = get_df_data(test_data_pos, test_data_pos_weight, class_type=1, data_type='test')
    df_data_neg_test = get_df_data(test_data_neg, test_data_neg_weight, class_type=0, data_type='test')

    df_data = pd.concat([
        df_data_pos_train, df_data_neg_train,
        df_data_pos_val, df_data_neg_val,
        df_data_pos_test, df_data_neg_test
    ])
    if (pd.to_numeric(df_data['Weight'], errors='coerce') <= 1).any():
        raise ValueError('Exported Weight column must be entirely > 1')

    return df_data

### Input data preparation.
data_dir = '/data/xujs/Project/DeepLearning/MCIP/Results'
chrom_range_ = np.load(f"{data_dir}/preprocess_results/hg38.1000kb.chrom_range.npy")
node2chrom = np.load(f'{data_dir}/preprocess_results/hg38.1000kb.node2chrom.npy', allow_pickle=True).item()
node2chrom = {k-1:v for k,v in node2chrom.items()}

chrom_range = {}
for x in chrom_range_:
    chrom_range[x[0]] = np.array([int(x[1])-1, int(x[2])-1])

node_num = len(node2chrom)

num = []
for chrom, v in chrom_range.items():
    num.append(v[1] - v[0])

num_list = np.cumsum(num)
zero_num_list = np.array([0] + list(num_list))
print("Node type num", num)
