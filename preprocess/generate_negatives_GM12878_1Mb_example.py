#!/usr/bin/env python
"""
Example: generate RNS / BNS / SNS / MIX negatives for HiPore-C GM12878 at 1 Mb.

Required inputs (prepare beforehand):
  - positive MCI list as a Python list/array of node-id arrays (0-based)
  - chrom_range.npy / node2chrom.npy (or equivalent tables)
  - utils.build_hash for positive lookup

Outputs:
  dataset/HiPore-C_GM12878_1Mb/ND_{RNS,BNS,SNS,MIX}_subgraphs.pth
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from preprocess.negative_sampling import (
    generate_BNS_negative,
    generate_RNS_negative,
    generate_SNS_negative,
    get_final_data,
    make_mix_dataframe,
)
from utils.utils import build_hash


def load_chrom_maps(chrom_range_path: str, node2chrom_path: str):
    chrom_range_ = np.load(chrom_range_path, allow_pickle=True)
    node2chrom = np.load(node2chrom_path, allow_pickle=True).item()
    # Convert 1-based keys to 0-based if needed
    if min(node2chrom.keys()) >= 1:
        node2chrom = {k - 1: v for k, v in node2chrom.items()}
    chrom_range = {}
    for x in chrom_range_:
        chrom_range[x[0]] = np.array([int(x[1]) - 1, int(x[2]) - 1])
    node_num = len(node2chrom)
    return chrom_range, node2chrom, node_num


def main():
    parser = argparse.ArgumentParser(description="Generate SGMCI negatives (GM12878 1Mb example)")
    parser.add_argument("--pos_npy", type=str, required=True, help="Positive MCI array (.npy, object)")
    parser.add_argument("--pos_weight_npy", type=str, required=True, help="Positive weights (.npy)")
    parser.add_argument("--chrom_range", type=str, required=True, help="chrom_range.npy")
    parser.add_argument("--node2chrom", type=str, required=True, help="node2chrom.npy")
    parser.add_argument("--out_dir", type=str, default="./dataset/HiPore-C_GM12878_1Mb")
    parser.add_argument("--min_dis", type=int, default=5)
    parser.add_argument("--neg_num", type=float, default=1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    np.random.seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    data_pos = np.load(args.pos_npy, allow_pickle=True)
    data_pos_weight = np.load(args.pos_weight_npy, allow_pickle=True)
    chrom_range, node2chrom, node_num = load_chrom_maps(args.chrom_range, args.node2chrom)

    sizes = [len(x) for x in data_pos]
    pos_dict = build_hash(data_pos, min_size=min(sizes), max_size=max(sizes))

    rns, rns_w = generate_RNS_negative(
        data_pos, data_pos_weight, pos_dict, node_num=node_num, neg_num=args.neg_num, min_dis=args.min_dis
    )
    bns, bns_w = generate_BNS_negative(
        data_pos,
        data_pos_weight,
        pos_dict,
        node2chrom=node2chrom,
        chrom_range=chrom_range,
        neg_num=args.neg_num,
        min_dis=args.min_dis,
    )
    sns, sns_w = generate_SNS_negative(
        data_pos,
        data_pos_weight,
        pos_dict,
        node2chrom=node2chrom,
        chrom_range=chrom_range,
        neg_num=args.neg_num,
        min_dis=args.min_dis,
    )

    df_rns = get_final_data(data_pos, data_pos_weight, rns, rns_w, seed=args.seed)
    df_bns = get_final_data(data_pos, data_pos_weight, bns, bns_w, seed=args.seed + 1)
    df_sns = get_final_data(data_pos, data_pos_weight, sns, sns_w, seed=args.seed + 2)
    df_mix = make_mix_dataframe(df_rns, df_bns, df_sns, seed=args.seed)

    for name, df in [("RNS", df_rns), ("BNS", df_bns), ("SNS", df_sns), ("MIX", df_mix)]:
        out = os.path.join(args.out_dir, f"ND_{name}_subgraphs.pth")
        df.to_csv(out, header=False, index=False, sep="\t")
        print(f"Wrote {out}  (n={len(df)})")


if __name__ == "__main__":
    main()
