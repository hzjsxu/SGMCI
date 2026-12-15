import sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

"""
GAE pretraining of structural node embeddings (high resolution).
"""
from utils import models, SubGDataset, train, metrics, config
import datasets_HR
import torch
from torch.optim import Adam, lr_scheduler
import optuna
from torch.nn import BCEWithLogitsLoss
import argparse
import torch.nn as nn
import functools
import numpy as np
import os

import warnings
warnings.filterwarnings("default")

parser = argparse.ArgumentParser(description='Pretrain GAE node embeddings (HR)')
# Dataset settings
parser.add_argument('--dataset', type=str, default='HiPore-C_GM12878_5kb')
# parser.add_argument('--chrom', type=str, default="chr21")
# Node feature settings. 
# deg means use node degree. one means use homogeneous embeddings.
# nodeid means use pretrained node embeddings in ./Emb
parser.add_argument('--use_deg', action='store_true')
parser.add_argument('--use_one', action='store_true')
parser.add_argument('--use_nodeid', action='store_true')

parser.add_argument('--ns_mode', type=str, default='SNS')  ## --negative_sampling mode: RNS random negative sampling; BNS binomial negative sampling; SNS strict negative sampling.
parser.add_argument('--decompose', type=str, default='D')  ## --decompose data: D decompose; ND not decompose.
parser.add_argument('--genome', type=str, default='hg38')  ## --genome: hg38 mm10
parser.add_argument('--binsize', type=str, default='1Mb')  ## --binsize: 1Mb 500kb 100kb
# parser.add_argument('--test_chr', type=str, default='chr1')  ## --test_chr: chr1
parser.add_argument('--chrom_region', type=str, default='chr1:0-20000000')  ## --chrom_region: chr1:0-20000000

# Train settings
parser.add_argument('--repeat', type=int, default=1)
# Optuna Settings
parser.add_argument('--test', action='store_true')
parser.add_argument('--abl', action='store_true')

parser.add_argument('--optruns', type=int, default=1)
parser.add_argument('--path', type=str, default="Emb")
parser.add_argument('--name', type=str, default="opt")
parser.add_argument('--device', type=int, default=0)
parser.add_argument('--use_seed', action='store_true')
parser.add_argument('--seed', type=int, default=0)

args = parser.parse_args()
config.set_device(args.device)

baseG = datasets_HR.load_dataset(args.dataset, args.ns_mode, args.chrom_region, args.decompose, args.genome, args.binsize)
max_deg, max_z, output_channels = 0, 1, 1

chrom = args.chrom_region.split(':')[0]
if not os.path.exists(f'{args.path}/{chrom}'):
    os.makedirs(f'{args.path}/{chrom}')

def split():
    '''
    load and split dataset.
    '''
    global trn_dataset, val_dataset
    global max_deg, max_z, output_channels, loader_fn, tloader_fn
    if args.use_deg:
        baseG.setDegreeFeature()
    elif args.use_one:
        baseG.setOneFeature()
    elif args.use_nodeid:
        baseG.setNodeIdFeature()
    else:
        raise NotImplementedError
    max_deg = torch.max(baseG.x)
    baseG.to(config.device)
    x, ei, ea, pos, y = baseG.get_LPdataset()
    idx = torch.randperm(pos.shape[0], device=pos.device)
    trn_len = int(0.95 * idx.shape[0])
    trn_idx = idx[:trn_len]
    val_idx = idx[trn_len:]
    trn_dataset = SubGDataset.GDataset(x, ei, ea, pos[trn_idx], y[trn_idx])
    val_dataset = SubGDataset.GDataset(x, ei, ea, pos[val_idx], y[val_idx])

    def loader_fn(ds, bs):
        return SubGDataset.GDataloader(ds, bs)

    def tloader_fn(ds, bs):
        return SubGDataset.GDataloader(ds, bs, shuffle=False)


split()


def buildModel(hidden_dim, conv_layer, dropout, jk):
    '''
    Build a GAE for Hi-C adjacency reconstruction (high resolution).
    '''
    conv = models.EmbGConv(hidden_dim,
                           hidden_dim,
                           hidden_dim,
                           conv_layer,
                           max_deg=max_deg,
                           activation=nn.ReLU(inplace=True),
                           jk=jk,
                           dropout=dropout,
                           conv=functools.partial(models.MyGCNConv,
                                                  aggr=args.aggr),
                           gn=True)

    gae = models.GAE(conv).to(config.device)
    return gae


def work(hidden_dim, conv_layer, dropout, jk, lr, batch_size):
    '''
    Train GAE and return validation score plus node embeddings.
    '''
    trn_loader = loader_fn(trn_dataset, batch_size)
    val_loader = tloader_fn(val_dataset, val_dataset.y.shape[0])
    outs = []
    loss_fn = lambda x, y: BCEWithLogitsLoss()(x.flatten(), y.flatten())
    for _ in range(args.repeat):
        gae = buildModel(hidden_dim, conv_layer, dropout, jk)
        with torch.no_grad():
            emb = gae.NodeEmb(trn_dataset.x, trn_dataset.edge_index,
                              trn_dataset.edge_attr).detach().cpu()
        optimizer = Adam(gae.parameters(), lr=lr)
        scd = lr_scheduler.ReduceLROnPlateau(optimizer,
                                             factor=0.7,
                                             min_lr=5e-5,
                                             patience=50)
        best_score = 0.0
        early_stop = 0
        for i in range(50):  # 400
            gae.train()
            losss = []
            for ib, batch in enumerate(trn_loader):
                optimizer.zero_grad()
                emb = gae.NodeEmb(trn_dataset.x, trn_dataset.edge_index, trn_dataset.edge_attr)
                edge_pred = gae.decode(emb, batch[-2])
                loss = loss_fn(edge_pred, batch[-1])
                loss.backward()
                scd.step(loss)
                losss.append(loss.item())
                optimizer.step()
            if i % 5 == 0:
                score, _ = train.test_emb(gae, val_loader, metrics.binaryf1, loss_fn)
                print(f"iter {i} loss {np.average(losss)} score {score}", flush=True)
                early_stop += 1
                if score > best_score:
                    with torch.no_grad():
                        emb = gae.NodeEmb(
                            trn_dataset.x, trn_dataset.edge_index,
                            trn_dataset.edge_attr).detach().cpu()
                    best_score = score
                    early_stop = 0
                if early_stop >= 3:
                    break
            else:
                print(f"iter {i} loss {np.average(losss)}", flush=True)

        outs.append(best_score)

    return np.average(outs) - np.std(outs), emb


best_score = 0

def obj(trial):
    '''
    a trial of hyperparameter optimization.
    '''
    global trn_dataset, val_dataset, tst_dataset, args
    global input_channels, output_channels, loader_fn, tloader_fn
    global loss_fn, best_score
    hidden_dim = 64
    conv_layer = trial.suggest_int('conv_layer', 2, 5, step=1)
    dropout = trial.suggest_float('dropout', 0.1, 0.5, step=0.2)
    args.aggr = trial.suggest_categorical("aggr", ["sum", "mean", "gcn"])
    jk = 0
    lr = 1e-4
    batch_size = 131072
    jk = (jk == 1)
    score, emb = work(hidden_dim, conv_layer, dropout, jk, lr, batch_size)
    # save best embeddings
    if score > best_score:
        torch.save(emb, f"{args.path}/{chrom}/{args.chrom_region}_{hidden_dim}.pt")
        best_score = score
    return score


print(args)
os.makedirs(f"{args.path}/{chrom}", exist_ok=True)

# Hyperparameter search for GAE pretraining (HR)
study = optuna.create_study(direction="maximize",
                            storage=f"sqlite:///{args.path}/{chrom}/{args.chrom_region}.db",
                            study_name=args.chrom_region,
                            load_if_exists=True)
study.optimize(obj, n_trials=args.optruns)
print("best params ", study.best_params)
print("best valf1 ", study.best_value)
