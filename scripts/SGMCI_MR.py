import sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from utils import models, SubGDataset, train, metrics, utils, config, models_MR
import datasets_MR
import torch
from torch.optim import Adam, lr_scheduler
from torch.nn import CrossEntropyLoss, BCEWithLogitsLoss
from torch.nn.utils.rnn import pad_sequence
import torch.nn.functional as F
import argparse
import torch.nn as nn
import functools
import numpy as np
import pandas as pd
import time
import random
import yaml
import copy

from sklearn.decomposition import PCA

import networkx as nx
import os

import warnings
warnings.filterwarnings("error")

from tqdm import tqdm, trange
import math

parser = argparse.ArgumentParser(description='')
# Dataset settings
parser.add_argument('--dataset', type=str, default='HiPore-C_K562')
# Node feature settings.
# deg means use node degree. one means use homogeneous embeddings.
# nodeid means use pretrained node embeddings in ./Emb
# seq means use precomputed kmer features in ./Emb
# epi means use precomputed epi features in ./Emb
parser.add_argument('--use_deg', action='store_true')
parser.add_argument('--use_one', action='store_true')

parser.add_argument('--use_nodeid', action='store_true')
parser.add_argument('--use_seq', action='store_true')
parser.add_argument('--use_epi', action='store_true')

parser.add_argument('--ns_mode', type=str, default='SNS')  ## --negative_sampling mode: RNS random negative sampling; BNS binomial negative sampling; SNS strict negative sampling.
parser.add_argument('--decompose', type=str, default='D')  ## --decompose data: D decompose; ND not decompose.

parser.add_argument('--genome', type=str, default='hg38')  ## --genome: hg38 mm10
parser.add_argument('--binsize', type=str, default='1Mb')  ## --binsize: 1Mb 500kb 100kb

parser.add_argument('--test_chr', type=str, default='chr1')  ## --test_chr: chr1
# parser.add_argument('--mergePool', type=str, action='store_true') ## --mergePool: pooling node embedings into subgraph embeddings using Mean, Max, Size and node distance (or node number).

parser.add_argument('--epochs', type=int, default=20, help='training epoch numbers. Default: 10')

# node label settings
parser.add_argument('--use_maxzeroone', action='store_true')

parser.add_argument('--repeat', type=int, default=1)
parser.add_argument('--device', type=int, default=0)
parser.add_argument('--use_seed', action='store_true')

# args = parser.parse_args(['--use_seed', '--use_nodeid', '--use_maxzeroone', '--repeat', '1', '--device', '1', '--dataset', 'HiPore-C_GM12878_1Mb_O5'])
# args = parser.parse_args(['--use_seed', '--use_nodeid', '--use_maxzeroone', '--repeat', '1', '--device', '0', '--dataset', 'test_hic'])
# args = parser.parse_args(['--use_seed', '--use_nodeid', '--use_maxzeroone', '--repeat', '1', '--device', '1', '--dataset', 'test_GM12878_1Mb', '--ns_mode', 'BNS', '--decompose', 'ND', '--genome', 'hg38', '--binsize', '1Mb'])
# args = parser.parse_args(['--use_seed', '--use_nodeid', '--use_maxzeroone', '--repeat', '1', '--device', '1', '--dataset', 'HiPore-C_GM12878_100kb', '--ns_mode', 'BNS', '--decompose', 'ND', '--test_chr', 'chr20', '--genome', 'hg38', '--binsize', '100kb'])
args = parser.parse_args()
config.set_device(args.device)

def set_seed(seed: int):
    print("seed ", seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # multi gpu

if args.use_seed:
    set_seed(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.enabled = False

baseG = datasets_MR.load_dataset(args.dataset, args.ns_mode, args.test_chr, args.decompose, args.genome, args.binsize)

trn_dataset, val_dataset, tst_dataset = None, None, None
max_deg, output_channels = 0, 1
score_fn = metrics.auroc

# binary classification task
def loss_fn(x, y, weight=None):
    return F.binary_cross_entropy_with_logits(x.flatten(), y.flatten(), weight=weight)

baseG.y = baseG.y.to(torch.float)
if baseG.y.ndim > 1:
    output_channels = baseG.y.shape[1]
else:
    output_channels = 1

score_fn = metrics.auroc


loader_fn = SubGDataset.GDataloader
tloader_fn = SubGDataset.GDataloader


df_node_num = pd.read_table(f'./dataset/{args.genome}.{args.binsize}.node_num.txt')
# df_node_num = pd.read_table(f'./dataset/test.100kb.node_num.txt')
node_num_dict = dict(zip(df_node_num['chrom'], df_node_num['chrom_node_num']))
chroms = list(node_num_dict.keys())

def split_chrom(test_chr, chroms):
    ## 根据染色体划分train/val/test
    ### train: remaining chrs  val: chr_i+1  test: chr_i 
    total_chroms = chroms.copy()
    test_chr_index = total_chroms.index(test_chr)

    if test_chr_index == len(total_chroms)-1:  ## 若test_chr为chrX,则valid_chr为chr1
        valid_chr_index = 0
        valid_chr = total_chroms[valid_chr_index]

        total_chroms.pop(test_chr_index)
        total_chroms.pop(valid_chr_index)
        train_chr = total_chroms.copy()

    else:
        valid_chr_index = test_chr_index + 1
        valid_chr = total_chroms[valid_chr_index]
        total_chroms.pop(test_chr_index)
        total_chroms.pop(test_chr_index)
        train_chr = total_chroms.copy()
    
    return train_chr, [valid_chr], [test_chr]

train_chroms, val_chroms, tst_chroms = split_chrom(test_chr=args.test_chr, chroms=chroms)
val_chrom = val_chroms[0]
tst_chrom = tst_chroms[0]

baseG_trn_dict, baseG_val_dict, baseG_tst_dict = {}, {}, {}
for chrom in chroms:
    baseG = datasets_MR.load_dataset(args.dataset, args.ns_mode, chrom, args.decompose, args.genome, args.binsize)
    baseG.setNodeIdFeature()
    baseG.y = baseG.y.to(torch.float)
    baseG.to(config.device)
    baseG_trn_dict[chrom] = baseG

baseG_val_dict[val_chrom] = baseG_trn_dict[val_chrom]
baseG_trn_dict.pop(val_chrom)
baseG_tst_dict[tst_chrom] = baseG_trn_dict[tst_chrom]
baseG_trn_dict.pop(tst_chrom)


def load():
    '''
    load dataset.
    '''
    # initialize and split dataset
    global baseG_trn_dict, baseG_val, baseG_test
    global max_deg, output_channels, loader_fn, tloader_fn

    # choice of dataloader
    if args.use_maxzeroone:
        ## i.e., means GLASS with labeling trick
        def tfunc(ds, bs, shuffle=True, drop_last=True):
            return SubGDataset.ZGDataloader(ds,
                                            bs,
                                            z_fn=utils.MaxZOZ,
                                            shuffle=shuffle,
                                            drop_last=drop_last)

        def loader_fn(ds, bs):
            return tfunc(ds, bs)

        def tloader_fn(ds, bs):
            return tfunc(ds, bs, True, False)
    else:
        ## i.e., GNN-plain: means GLASS without labeling trick
        def loader_fn(ds, bs):
            return SubGDataset.GDataloader(ds, bs)

        def tloader_fn(ds, bs):
            return SubGDataset.GDataloader(ds, bs, shuffle=True)


def load_init_emb(chrom, hidden_dim):
    # use pretrained node embeddings.   
    # if args.use_nodeid:
    print("load ", f"./Emb/{args.dataset}/{args.dataset}_{chrom}_{hidden_dim}.pt")
    emb = torch.load(f"./Emb/{args.dataset}/{args.dataset}_{chrom}_{hidden_dim}.pt", map_location=torch.device('cpu')).detach()

    if args.use_epi:
        name = "_".join(args.dataset.split('_')[:-2])
        chr_name = "_".join(args.dataset.split('_')[:-1])
        print("load ", f"./Emb/{name}_feature/{chr_name}_epi8.pt")

        emb_epi = torch.load(f"./Emb/{name}_feature/{chr_name}_epi8.pt", map_location=torch.device('cpu')).detach()
        emb = torch.cat([emb, emb_epi], dim=1).to(torch.float32)
    
    if args.use_seq:
        name = "_".join(args.dataset.split('_')[:-2])
        chr_name = "_".join(args.dataset.split('_')[:-1])
        print("load ", f"./Emb/{name}_feature/{chr_name}_seq1344.pt")

        emb_seq = torch.load(f"./Emb/{name}_feature/{chr_name}_seq1344.pt", map_location=torch.device('cpu')).detach()
        emb = torch.cat([emb, emb_seq], dim=1).to(torch.float32)
    
    return emb


def buildModel(fea_dim, hidden_dim, conv_layer, dropout, jk, pool, z_ratio, aggr, chroms):
    '''
    Build the SGMCI classifier (MR): GLASSConv backbone + multi-pool readout + MLP.
    Loads GAE-pretrained per-chromosome embeddings.
    '''

    conv = models_MR.EmbZGConv(fea_dim,
                            hidden_dim,
                            conv_layer,
                            activation=nn.ELU(inplace=True),
                            jk=jk,
                            dropout=dropout,
                            conv=functools.partial(models_MR.GLASSConv,
                                                    aggr=aggr,
                                                    z_ratio=z_ratio,
                                                    dropout=dropout),
                            gn=True,
                            chroms=chroms)  ##

    for chrom in chroms:
        emb = load_init_emb(chrom, hidden_dim=64)
        conv.chroms_input_emb[chrom] = nn.Embedding.from_pretrained(emb, freeze=False).to(config.device)


    mlp1 = nn.Linear(hidden_dim * (conv_layer) * 3  if jk else hidden_dim * 3 , hidden_dim * (conv_layer) if jk else hidden_dim)
    mlp2 = nn.Linear(hidden_dim * (conv_layer) if jk else hidden_dim, output_channels)

    pool_fn_fn = {
        "mean": models_MR.MeanPool,
        "max": models_MR.MaxPool,
        "sum": models_MR.AddPool,
        "size": models_MR.SizePool
    }
    if pool in pool_fn_fn:
        pool_fn1 = pool_fn_fn[pool]()
    else:
        raise NotImplementedError

    gnn = models_MR.GLASS(conv, 
                    torch.nn.ModuleList([mlp1, mlp2]),
                    torch.nn.ModuleList([pool_fn1])
                    ).to(config.device)

    return gnn


def train_(optimizer, model, baseG_trn_dict, loss_fn, metrics, batch_size):
    '''
    Train models in an epoch.
    '''
    model.train()
    lenth = len(baseG_trn_dict)
    total_loss = 0
    ys, preds = torch.tensor([]).to(config.device), torch.tensor([]).to(config.device)
    size_list = []
    '''
    batch[0]: x
    batch[1]: edge_index
    batch[2]: edge_attr / edge_weight
    batch[3]: pos
    batch[4]: z / node label (labeling trick) ***
    batch[5]: y (label)
    batch[6]: subgraph weight
    '''
    node_embs = {}
    for chrom, baseG_trn in baseG_trn_dict.items():
        total_loss_one = []
        trn_dataset = SubGDataset.GDataset(*baseG_trn.get_data())
        trn_loader = loader_fn(trn_dataset, batch_size)

        for batch in trn_loader:
            optimizer.zero_grad()
            sub_G_weight = batch[-1]
            logits, node_emb = model(*batch[:-2], id=0, chrom=chrom)
            pred = torch.sigmoid(logits)
            batch_s = [x[x>-1].shape[0] for x in batch[3]]
            y = batch[-2]

            size_list.append(batch_s)
            loss = loss_fn(logits, batch[-2])
            loss.backward()
            total_loss_one.append(loss.detach().item())
            optimizer.step()

            ys = torch.cat([ys, y])
            preds = torch.cat([preds, pred])
        
        node_embs[chrom] = node_emb.detach().cpu().numpy()
        total_loss += (sum(total_loss_one) / len(total_loss_one))
    
    y, pred = ys.squeeze(), preds.squeeze()
    size_list = np.concatenate(size_list)

    return metrics(pred.cpu().detach().numpy(), y.cpu().detach().numpy(), size_list), total_loss / lenth, node_embs


@torch.no_grad()
def test_(model, baseG_dict, loss_fn, metrics, batch_size):
    model.eval()

    lenth = len(baseG_dict)
    total_loss = 0
    preds = []
    ys = []
    sub_G_weights = []
    size_list = []

    node_embs = {}
    for chrom, baseG in baseG_dict.items():
        total_loss_one = []
        baseG_dataset = SubGDataset.GDataset(*baseG.get_data())
        baseG_loader = tloader_fn(baseG_dataset, batch_size)

        for batch in baseG_loader:
            sub_G_weight = batch[-1]
            logits, node_emb = model(*batch[:-2], chrom=chrom)
            pred = torch.sigmoid(logits)
            preds.append(pred)
            ys.append(batch[-2])
            sub_G_weights.append(batch[-1])
            batch_s = [x[x>-1].shape[0] for x in batch[3]]
            size_list.append(batch_s)

            loss = loss_fn(logits, batch[-2])
            total_loss_one.append(loss.detach().item())

        y = torch.cat(ys, dim=0)
        pred = torch.cat(preds, dim=0)
        sub_G_weight = torch.cat(sub_G_weights, dim=0)

        node_embs[chrom] = node_emb.detach().cpu().numpy()
        total_loss += (sum(total_loss_one) / len(total_loss_one))

    y, pred = y.squeeze(), pred.squeeze()
    size_list = np.concatenate(size_list)

    return metrics(pred.cpu().numpy(), y.cpu().numpy(), size_list), total_loss / lenth, y.cpu().numpy(), pred.cpu().numpy(), size_list, sub_G_weight.squeeze().cpu().numpy(), node_embs


#####################################################################
def main(pool="size",
        aggr="mean",
        hidden_dim=64,
        conv_layer=8,
        dropout=0.3,
        jk=1,
        lr=1e-3,
        z_ratio=0.8,
        batch_size=None,
        resi=0.7,
        size_list=None):

    outs = []
    t1 = time.time()

    for repeat in range(args.repeat):
        set_seed((1 << repeat) - 1)
        print(f'repeat {repeat}')
        print(f'########### test_chr: {args.test_chr} #########')
        emb = load_init_emb(args.test_chr, hidden_dim)
        print('###########################################')
        model = buildModel(emb.shape[1], hidden_dim, conv_layer, dropout, jk, pool, z_ratio, aggr, chroms)  ### build model

        optimizer = Adam(model.parameters(), lr=lr)
        scd = lr_scheduler.ReduceLROnPlateau(optimizer, factor=resi, min_lr=5e-5)

        val_score = 0
        tst_score = 0
        early_stop = 0
        trn_time = []

        epoch_trn_loss = []
        epoch_tst_loss = []

        for i in range(args.epochs):
            t1 = time.time()
            (trn_score_str, trn_score), trn_loss, trn_emb = train_(optimizer, model, baseG_trn_dict, loss_fn, metrics=score_fn, batch_size=batch_size)  ### Train
            trn_time.append(time.time() - t1)
            scd.step(trn_loss)

            # if i >= 100 / num_div:
            (score_str, score), val_loss, val_y_label, val_y_pred, size_list, weight_list, val_emb = test_(model, baseG_val_dict, loss_fn, score_fn, batch_size)

            if score > val_score:
                early_stop = 0
                val_score = score
                val_score_str = score_str
                val_size_list = size_list
                val_weight_list = weight_list

                (score_str, score), tst_loss, tst_y_label, tst_y_pred, size_list, weight_list, tst_emb = test_(model, baseG_tst_dict, loss_fn, score_fn, batch_size)
                tst_score = score
                tst_score_str = score_str
                tst_size_list = size_list
                tst_weight_list = weight_list

                print(f"iter {i} trn_loss {trn_loss:.4f} tst_loss {tst_loss:.4f} trn {trn_score:.4f} val {val_score:.4f} tst {tst_score:.4f} trn_size_score {trn_score_str} val_size_score {val_score_str} tst_size_score {tst_score_str}", flush=True)

            else:
                early_stop += 1
                # Avoid evaluating the held-out test chromosome every epoch.
                print(f"===> iter {i} trn_loss {trn_loss:.4f} val {score}", flush=True)

            if val_score >= 1 - 1e-5:
                early_stop += 1
            # if early_stop > 100 / num_div:
            if early_stop > 5:
                break

            epoch_trn_loss.append(trn_loss)
            epoch_tst_loss.append(tst_loss)

        print(
            f"end: epoch {i+1}, train time {sum(trn_time):.2f} s, val {val_score}, tst {tst_score}", flush=True)
        ## save results.
        checkpoint = copy.deepcopy(model)
        # torch.save(checkpoint, f'./results/{args.dataset}/{args.dataset}_r{repeat}.pt')

        if args.use_epi & args.use_seq:
            pd.DataFrame({'Size': tst_size_list, 'Weight': tst_weight_list, 'Pred': tst_y_pred, 'Label': tst_y_label}).to_csv(f'{out_dir}/{prefix}_StrucEpiSeq_r{repeat}.tsv', sep='\t', header=True, index=False)
            pd.DataFrame({'trn_loss': epoch_trn_loss, 'tst_loss': epoch_tst_loss}).to_csv( f'{out_dir}/{prefix}_StrucEpiSeq_r{repeat}.epoch_loss.tsv', sep='\t', index=False, header=False)
            np.save(f'{out_dir}/{prefix}_StrucEpiSeq_r{repeat}.trn_embeddings.npy', trn_emb)
            np.save(f'{out_dir}/{prefix}_StrucEpiSeq_r{repeat}.val_embeddings.npy', val_emb)
            np.save(f'{out_dir}/{prefix}_StrucEpiSeq_r{repeat}.tst_embeddings.npy', tst_emb)
            torch.save(checkpoint, f'{out_dir}/{prefix}_StrucEpiSeq_r{repeat}.pt')
        elif args.use_epi:
            pd.DataFrame({'Size': tst_size_list, 'Weight': tst_weight_list, 'Pred': tst_y_pred, 'Label': tst_y_label}).to_csv(f'{out_dir}/{prefix}_StrucEpi_r{repeat}.tsv', sep='\t', header=True, index=False)
            pd.DataFrame({'trn_loss': epoch_trn_loss, 'tst_loss': epoch_tst_loss}).to_csv( f'{out_dir}/{prefix}_StrucEpi_r{repeat}.epoch_loss.tsv', sep='\t', index=False, header=False)
            np.save(f'{out_dir}/{prefix}_StrucEpi_r{repeat}.trn_embeddings.npy', trn_emb)
            np.save(f'{out_dir}/{prefix}_StrucEpi_r{repeat}.val_embeddings.npy', val_emb)
            np.save(f'{out_dir}/{prefix}_StrucEpi_r{repeat}.tst_embeddings.npy', tst_emb)
            torch.save(checkpoint, f'{out_dir}/{prefix}_StrucEpi_r{repeat}.pt')
        elif args.use_seq:
            pd.DataFrame({'Size': tst_size_list, 'Weight': tst_weight_list, 'Pred': tst_y_pred, 'Label': tst_y_label}).to_csv(f'{out_dir}/{prefix}_StrucSeq_r{repeat}.tsv', sep='\t', header=True, index=False)
            pd.DataFrame({'trn_loss': epoch_trn_loss, 'tst_loss': epoch_tst_loss}).to_csv( f'{out_dir}/{prefix}_StrucSeq_r{repeat}.epoch_loss.tsv', sep='\t', index=False, header=False)
            np.save(f'{out_dir}/{prefix}_StrucSeq_r{repeat}.trn_embeddings.npy', trn_emb)
            np.save(f'{out_dir}/{prefix}_StrucSeq_r{repeat}.val_embeddings.npy', val_emb)
            np.save(f'{out_dir}/{prefix}_StrucSeq_r{repeat}.tst_embeddings.npy', tst_emb)
            torch.save(checkpoint, f'{out_dir}/{prefix}_StrucSeq_r{repeat}.pt')
        else:
            pd.DataFrame({'Size': tst_size_list, 'Weight': tst_weight_list, 'Pred': tst_y_pred, 'Label': tst_y_label}).to_csv(f'{out_dir}/{prefix}_Struc_r{repeat}.tsv', sep='\t', header=True, index=False)
            pd.DataFrame({'trn_loss': epoch_trn_loss, 'tst_loss': epoch_tst_loss}).to_csv( f'{out_dir}/{prefix}_Struc_r{repeat}.epoch_loss.tsv', sep='\t', index=False, header=True)
            np.save(f'{out_dir}/{prefix}_Struc_r{repeat}.trn_embeddings.npy', trn_emb)
            np.save(f'{out_dir}/{prefix}_Struc_r{repeat}.val_embeddings.npy', val_emb)
            np.save(f'{out_dir}/{prefix}_Struc_r{repeat}.tst_embeddings.npy', tst_emb)
            torch.save(checkpoint, f'{out_dir}/{prefix}_Struc_r{repeat}.pt')
        outs.append(tst_score)

    print(
        f"average {np.average(outs):.4f} error {np.std(outs) / np.sqrt(len(outs)):.4f}"
    )

print(args)
###################  read configuration  #################
with open(f"config/{args.dataset}.yml") as f:
    params = yaml.safe_load(f)

print("params", params, flush=True)
load()

out_dir = f'./results/{args.dataset}/{args.dataset}_test_{args.test_chr}'
prefix = f'{args.dataset}_test_{args.test_chr}_{args.decompose}_{args.ns_mode}'
if not os.path.exists(out_dir):
    os.makedirs(out_dir)

main(**(params))