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

    def get_data(self):
        return self.x, self.edge_index, self.edge_attr, self.pos, self.y, self.subG_weight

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


def load_dataset(name: str, ns_mode: str, chrom_region: str, decompose: str, genome: str, binsize: str):
    def read_subgraphs(sub_f):
        sub_G, sub_G_label, sub_G_weight, mask = [], [], [], []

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
                    labs = [int(float(lab)) for lab in l]

                    # Methods: keep only MCI observation counts > 1 (Weight > 1).
                    w_val = int(float(line.split("\t")[-1].strip()))
                    if w_val <= 1:
                        continue
                    w = [w_val]

                    sub_G.append(nodes)
                    sub_G_label.append(labs)
                    sub_G_weight.append(w)
                    mask.append(subgraph_idx)

                    subgraph_idx += 1

        if not sub_G:
            raise ValueError(
                f"No subgraphs with Weight > 1 in {sub_f}. "
                "Regenerate tables with preprocess filters or fix Weight column."
            )

        sub_G_label = torch.tensor(sub_G_label).squeeze()
        sub_G_weight = torch.tensor(sub_G_weight).squeeze()

        return sub_G, sub_G_label, sub_G_weight

    chrom = chrom_region.split('_')[0]
    sub_G, sub_G_label, sub_G_weight = read_subgraphs(
        f"./dataset/{name}/{chrom}/{chrom_region}/{decompose}_{ns_mode}_subgraphs.pth")

    mask =  torch.zeros(len(sub_G_label), dtype=torch.int64)

    pos = pad_sequence(
        [torch.tensor(i) for i in sub_G],
        batch_first=True,
        padding_value=-1)

    rawedge = nx.read_edgelist(
        f"./dataset/{name}/{chrom}/{chrom_region}/edge_list.txt",
        nodetype=int, data=(('weight', float),)).edges(data=True)
    edge_index = torch.tensor([[int(i[0]), int(i[1])]
                                for i in rawedge]).t()
    edge_weight = torch.tensor([i[2]['weight']
                                for i in rawedge])

    ## Node counts per chromosome region
    df_node_num = pd.read_table(f'./dataset/{genome}.{binsize}.chrom_region.node_num.txt')
    node_num_dict = dict(zip(df_node_num['chrom_region'], df_node_num['chrom_region_node_num']))

    chrom_region_node_num = node_num_dict[chrom_region]

    num_node = max([torch.max(pos), torch.max(edge_index)]) + 1
    num_node = max([num_node, chrom_region_node_num])
    x = torch.empty((num_node, 1, 0))

    return BaseGraph(x, edge_index, edge_weight, pos, sub_G_label.to(torch.float), sub_G_weight, mask)