import sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import pandas as pd
from torch.nn.utils.rnn import pad_sequence
from torch.nn.functional import one_hot
import torch
from torch_geometric.utils import is_undirected, to_undirected, negative_sampling, to_networkx
from torch_geometric.data import Data
import networkx as nx
import os
from utils.utils import build_hash

class BaseGraph(Data):
    def __init__(self, x, edge_index, edge_weight, subG_node, subG_label, subG_weight, mask):
        '''
        A general format for datasets.
        Args:
            x: node feature. For our used datasets, x is empty vector.
            subG_node: a matrix like [[0,2,3],[1,4,5],[6,7,-1]], whose i-th row contains the nodes in the i-th subgraph. -1 is for padding.
            subG_label: the target of subgraphs.
            mask: of shape (number of subgraphs), type torch.long. mask[i]=0,1,2 if i-th subgraph is in the training set, validation set and test set respectively. 
        '''
        super(BaseGraph, self).__init__(x=x,
                                        edge_index=edge_index,
                                        edge_attr=edge_weight,
                                        pos=subG_node,
                                        y=subG_label)
        self.subG_weight = subG_weight
        self.mask = mask
        self.to_undirected()

    def setDegreeFeature(self, mod=1):
        # use node degree as node features.
        adj = torch.sparse_coo_tensor(self.edge_index, self.edge_attr,
                                        (self.x.shape[0], self.x.shape[0]))
        degree = torch.sparse.sum(adj, dim=1).to_dense().to(torch.int64)
        degree = torch.div(degree, mod, rounding_mode='floor')
        degree = torch.unique(degree, return_inverse=True)[1]
        self.x = degree.reshape(self.x.shape[0], 1, -1)

    def setOneFeature(self):
        # use homogeneous node features.
        self.x = torch.ones((self.x.shape[0], 1, 1), dtype=torch.int64)

    def setNodeIdFeature(self):
        # use nodeid as node features.
        self.x = torch.arange(self.x.shape[0], dtype=torch.int64).reshape(
            self.x.shape[0], 1, -1)

    def get_split(self, split: str):
        tar_mask = {"train": 0, "valid": 1, "test": 2}[split]
        return self.x, self.edge_index, self.edge_attr, self.pos[
            self.mask == tar_mask], self.y[self.mask == tar_mask], self.subG_weight[self.mask == tar_mask]

    def to_undirected(self):
        if not is_undirected(self.edge_index):
            self.edge_index, self.edge_attr = to_undirected(
                self.edge_index, self.edge_attr)

    def get_LPdataset(self, use_loop=False):
        # generate link prediction dataset for pretraining GNNs
        neg_edge = negative_sampling(self.edge_index)
        x = self.x
        ei = self.edge_index
        ea = self.edge_attr
        pos = torch.cat((self.edge_index, neg_edge), dim=1).t()
        y = torch.cat((torch.ones(ei.shape[1]),
                        torch.zeros(neg_edge.shape[1]))).to(ei.device)

        return x, ei, ea, pos, y

    def to(self, device):
        self.x = self.x.to(device)
        self.edge_index = self.edge_index.to(device)
        self.edge_attr = self.edge_attr.to(device)
        self.pos = self.pos.to(device)
        self.y = self.y.to(device)
        self.mask = self.mask.to(device)
        self.subG_weight = self.subG_weight.to(device)
        return self


### load dataset from precossed subgraph data.
## original data loading style.
def load_dataset(name: str, ns_mode: str, test_chr: str, decompose: str, genome: str, binsize: str):

    # copied from https://github.com/mims-harvard/SubGNN/blob/main/SubGNN/subgraph_utils.py
    def read_subgraphs(sub_f, split=True):
        # Keep binary labels as 0/1 (do not remap by first-seen order).
        train_sub_G, val_sub_G, test_sub_G = [], [], []
        train_sub_G_label, val_sub_G_label, test_sub_G_label = [], [], []
        train_sub_G_weight, val_sub_G_weight, test_sub_G_weight = [], [], []
        train_mask, val_mask, test_mask = [], [], []

        # Parse data
        with open(sub_f) as fin:
            subgraph_idx = 0
            for line in fin:
                nodes = [
                    int(n) for n in line.split("\t")[0].split("-")
                    if n != ""
                ]
                if len(nodes) != 0:
                    if len(nodes) == 1:
                        print(nodes)
                    l = line.split("\t")[1].split("-")
                    if len(l) > 1:
                        multilabel = True
                    labs = [int(float(lab)) for lab in l]

                    # Methods: keep only MCI observation counts > 1 (Weight > 1).
                    w_val = int(float(line.split("\t")[-1].strip()))
                    if w_val <= 1:
                        continue
                    w = [w_val]

                    if line.split("\t")[2].strip() == "train":
                        train_sub_G.append(nodes)
                        train_sub_G_label.append(labs)
                        train_sub_G_weight.append(w)
                        train_mask.append(subgraph_idx)
                    elif line.split("\t")[2].strip() == "val":
                        val_sub_G.append(nodes)
                        val_sub_G_label.append(labs)
                        val_sub_G_weight.append(w)
                        val_mask.append(subgraph_idx)
                    elif line.split("\t")[2].strip() == "test":
                        test_sub_G.append(nodes)
                        test_sub_G_label.append(labs)
                        test_sub_G_weight.append(w)
                        test_mask.append(subgraph_idx)

                    subgraph_idx += 1

        if not (train_sub_G or val_sub_G or test_sub_G):
            raise ValueError(
                f"No subgraphs with Weight > 1 in {sub_f}. "
                "Regenerate tables with preprocess filters or fix Weight column."
            )

        train_sub_G_label = torch.tensor(train_sub_G_label).squeeze()
        val_sub_G_label = torch.tensor(val_sub_G_label).squeeze()
        test_sub_G_label = torch.tensor(test_sub_G_label).squeeze()

        train_sub_G_weight = torch.tensor(train_sub_G_weight).squeeze()
        val_sub_G_weight = torch.tensor(val_sub_G_weight).squeeze()
        test_sub_G_weight = torch.tensor(test_sub_G_weight).squeeze()

        return train_sub_G, train_sub_G_label, train_sub_G_weight, val_sub_G, val_sub_G_label, val_sub_G_weight, test_sub_G, test_sub_G_label, test_sub_G_weight


    train_sub_G, train_sub_G_label, train_sub_G_weight, val_sub_G, val_sub_G_label, val_sub_G_weight, test_sub_G, test_sub_G_label, test_sub_G_weight = read_subgraphs(
            f"./dataset/{name}/test_{test_chr}_subgraphs/{decompose}_{ns_mode}_subgraphs.pth")

    mask = torch.cat(
        (torch.zeros(len(train_sub_G_label), dtype=torch.int64),
        torch.ones(len(val_sub_G_label), dtype=torch.int64),
            2 * torch.ones(len(test_sub_G_label))),
        dim=0)

    label = torch.cat((train_sub_G_label, val_sub_G_label, test_sub_G_label))

    sub_G_weight = torch.cat((train_sub_G_weight, val_sub_G_weight, test_sub_G_weight))

    pos = pad_sequence(
        [torch.tensor(i) for i in train_sub_G + val_sub_G + test_sub_G],
        batch_first=True,
        padding_value=-1)

    rawedge = nx.read_edgelist(f"./dataset/{name}/edge_list.txt", nodetype=int, data=(('weight',float),)).edges(data=True)
    edge_index = torch.tensor([[int(i[0]), int(i[1])]
                                for i in rawedge]).t()
    edge_weight = torch.tensor([i[2]['weight'] 
                                for i in rawedge])

    ## 需要指定节点数量
    df_node_num = pd.read_table(f'./dataset/{genome}.{binsize}.node_num.txt')
    node_num_dict = dict(zip(df_node_num['chrom'], df_node_num['chrom_node_num']))
    chrom_symbol = name.split('_')[-2]
    chrom_node_num = node_num_dict[chrom_symbol] if chrom_symbol in node_num_dict else sum(list(node_num_dict.values())) ##低分辨率下不分染色体，而是全基因组

    num_node = max([torch.max(pos), torch.max(edge_index)]) + 1
    num_node = max([num_node, chrom_node_num])
    x = torch.empty((num_node, 1, 0))

    return BaseGraph(x, edge_index, edge_weight, pos, label.to(torch.float), sub_G_weight, mask)
