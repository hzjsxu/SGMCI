"""
Negative sampling for SGMCI (RNS / BNS / SNS / MIX).

Node IDs are assumed to be 0-based and contiguous within each chromosome
(see chrom_range / node2chrom).
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm


ArrayLike = Union[np.ndarray, list]


def neighbor_check(temp: Sequence[int], data_dict) -> bool:
    """Return True if the candidate already exists in the positive hash set."""
    return tuple(temp) in data_dict


def generate_RNS_negative(
    x: ArrayLike,
    weight: ArrayLike,
    pos_dict: Dict[int, set],
    node_num: int,
    neg_num: float = 1,
    min_dis: int = 2,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Random Negative Sampling (RNS).

    Sample a completely new k-node combination from all genomic bins.
    Reject candidates that (i) already appear as positives or (ii) violate
    the minimum adjacent-bin gap ``min_dis``.
    """
    print("RNS sampling ...")
    if len(weight) == 0:
        weight = torch.ones(len(x), dtype=torch.float)

    nodes = np.arange(node_num)
    neg_list, neg_weight = [], []

    for j, sample in tqdm(enumerate(x), total=len(x)):
        for _ in range(int(math.ceil(neg_num))):
            decompose_sample = np.copy(sample)
            temp = np.copy(decompose_sample)
            trial = 0
            while neighbor_check(temp, pos_dict[len(temp)]):
                trial += 1
                if trial >= 10000:
                    temp = ""
                    break
                temp = sorted(np.random.choice(nodes, decompose_sample.shape[-1]))
                dis_list = [temp[k + 1] - temp[k] for k in range(len(temp) - 1)]
                if np.min(dis_list) < min_dis:
                    temp = np.copy(decompose_sample)
            if len(temp) > 0:
                neg_list.append(temp)
                neg_weight.append(weight[j])

    return np.array(neg_list, dtype=object), np.array(neg_weight)


def generate_BNS_negative(
    x: ArrayLike,
    weight: ArrayLike,
    pos_dict: Dict[int, set],
    node2chrom: Dict[int, str],
    chrom_range: Dict[str, np.ndarray],
    neg_num: float = 1,
    min_dis: int = 2,
    p_replace: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Binomial Negative Sampling (BNS).

    Starting from a positive MCI of order k, replace Binomial(k, p_replace)
    nodes. Each replaced node is re-sampled uniformly within the same
    chromosome (partial genomic-neighborhood control).
    """
    print("BNS sampling ...")
    min_size = min(len(j) for j in x)
    max_size = max(len(j) for j in x)
    if len(weight) == 0:
        weight = torch.ones(len(x), dtype=torch.float)

    change_num_list: List[List[int]] = [[] for _ in range(max_size + 1)]
    for s in range(min_size, max_size + 1):
        change_num = np.random.binomial(s, p_replace, int(len(x) * (math.ceil(neg_num) * 2)))
        change_num = change_num[change_num != 0]
        change_num_list[s] = list(change_num)

    neg_list, neg_weight = [], []
    for j, sample in tqdm(enumerate(x), total=len(x)):
        for _ in range(int(math.ceil(neg_num))):
            decompose_sample = np.copy(sample)
            list1 = change_num_list[decompose_sample.shape[-1]]
            if len(list1) == 0:
                change_num = max(1, int(np.random.binomial(len(decompose_sample), p_replace)))
            else:
                change_num = list1.pop()
            changes = np.random.choice(
                np.arange(decompose_sample.shape[-1]), change_num, replace=False
            )
            temp = np.copy(decompose_sample)
            trial = 0
            while neighbor_check(temp, pos_dict[len(temp)]):
                temp = np.copy(decompose_sample)
                trial += 1
                if trial >= 10000:
                    temp = ""
                    break
                for change in changes:
                    chrom = node2chrom[int(temp[change])]
                    start, end = chrom_range[chrom]
                    temp[change] = int(math.floor((end - start) * random.random())) + int(start)
                temp = list(set(temp))
                if len(temp) < len(decompose_sample):
                    temp = np.copy(decompose_sample)
                    continue
                temp.sort()
                dis_list = [temp[k + 1] - temp[k] for k in range(len(temp) - 1)]
                if np.min(dis_list) < min_dis:
                    temp = np.copy(decompose_sample)
            if len(temp) > 0:
                neg_list.append(temp)
                neg_weight.append(weight[j])

    return np.array(neg_list, dtype=object), np.array(neg_weight)


def generate_SNS_negative(
    x: ArrayLike,
    weight: ArrayLike,
    pos_dict: Dict[int, set],
    node2chrom: Dict[int, str],
    chrom_range: Dict[str, np.ndarray],
    neg_num: float = 1,
    min_dis: int = 2,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Strict Negative Sampling (SNS).

    Replace exactly one node of a positive MCI with another bin on the same
    chromosome. This yields the hardest negatives (highest compositional
    similarity to positives).
    """
    print("SNS sampling ...")
    if len(weight) == 0:
        weight = torch.ones(len(x), dtype=torch.float)

    neg_list, neg_weight = [], []
    for j, sample in tqdm(enumerate(x), total=len(x)):
        for _ in range(int(math.ceil(neg_num))):
            decompose_sample = np.copy(sample)
            changes = np.random.choice(np.arange(decompose_sample.shape[-1]), 1, replace=False)
            temp = np.copy(decompose_sample)
            trial = 0
            while neighbor_check(temp, pos_dict[len(temp)]):
                temp = np.copy(decompose_sample)
                trial += 1
                if trial >= 10000:
                    temp = ""
                    break
                for change in changes:
                    chrom = node2chrom[int(temp[change])]
                    start, end = chrom_range[chrom]
                    temp[change] = int(math.floor((end - start) * random.random())) + int(start)
                temp = list(set(temp))
                if len(temp) < len(decompose_sample):
                    temp = np.copy(decompose_sample)
                    continue
                temp.sort()
                dis_list = [temp[k + 1] - temp[k] for k in range(len(temp) - 1)]
                if np.min(dis_list) < min_dis:
                    temp = np.copy(decompose_sample)
            if len(temp) > 0:
                neg_list.append(temp)
                neg_weight.append(weight[j])

    return np.array(neg_list, dtype=object), np.array(neg_weight)


def filter_positive_by_weight(
    data_pos: ArrayLike, data_pos_weight: ArrayLike, min_weight: float = 2
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Keep positives with observed MCI count/frequency strictly greater than 1
    (default ``min_weight=2``), matching Methods (“counts greater than 1”).
    """
    data_pos = np.asarray(data_pos, dtype=object)
    data_pos_weight = np.asarray(data_pos_weight, dtype=np.float64).reshape(-1)
    if data_pos.shape[0] != data_pos_weight.shape[0]:
        raise ValueError("data_pos and data_pos_weight length mismatch")
    mask = data_pos_weight > 1
    if not np.any(mask):
        raise ValueError("No positive samples with Weight > 1 after filtering")
    return data_pos[mask], data_pos_weight[mask]


def assert_weight_column_gt_one(df: pd.DataFrame, col: str = "Weight") -> None:
    """Require every exported Weight value to be > 1."""
    w = pd.to_numeric(df[col], errors="coerce")
    if w.isna().any() or (w <= 1).any():
        bad = int((w.isna() | (w <= 1)).sum())
        raise ValueError(f"Expected all {col} > 1; found {bad} invalid row(s)")


def get_df_data(data: list, weight: list, class_type: int, data_type: str) -> pd.DataFrame:
    rows = []
    for i, data_i in enumerate(data):
        w = float(weight[i])
        if not (w > 1):
            raise ValueError(
                f"Weight must be > 1 for exported subgraphs; got {w} "
                f"(class={class_type}, split={data_type})"
            )
        rows.append(
            {
                "Subgraph": "-".join(str(x) for x in data_i),
                "Class_type": class_type,
                "Data_type": data_type,
                "Weight": w,
            }
        )
    return pd.DataFrame(rows)


def get_final_data(
    data_pos,
    data_pos_weight,
    data_neg,
    data_neg_weight,
    seed: Optional[int] = None,
    enforce_weight_gt_one: bool = True,
) -> pd.DataFrame:
    """
    Split positives/negatives into train/val/test (8:1:1) and concatenate.

    When ``enforce_weight_gt_one`` is True (default), positives with Weight≤1
    are removed first. Negatives inherit paired positive frequencies in the
    samplers, so the exported Weight column is entirely > 1.
    """
    if seed is not None:
        np.random.seed(seed)

    if enforce_weight_gt_one:
        data_pos, data_pos_weight = filter_positive_by_weight(data_pos, data_pos_weight)
        # Drop negatives whose inherited weight is ≤1 (should be rare after filter).
        data_neg = np.asarray(data_neg, dtype=object)
        data_neg_weight = np.asarray(data_neg_weight, dtype=np.float64).reshape(-1)
        neg_mask = data_neg_weight > 1
        data_neg, data_neg_weight = data_neg[neg_mask], data_neg_weight[neg_mask]

    pos_index = np.arange(len(data_pos))
    neg_index = np.arange(len(data_neg))
    np.random.shuffle(pos_index)
    np.random.shuffle(neg_index)

    def _split(arr, w, index):
        n = len(index)
        tr, va = int(0.8 * n), int(0.1 * n)
        return (
            arr[index[:tr]],
            w[index[:tr]],
            arr[index[tr : tr + va]],
            w[index[tr : tr + va]],
            arr[index[tr + va :]],
            w[index[tr + va :]],
        )

    tr_p, tr_pw, va_p, va_pw, te_p, te_pw = _split(data_pos, data_pos_weight, pos_index)
    tr_n, tr_nw, va_n, va_nw, te_n, te_nw = _split(data_neg, data_neg_weight, neg_index)

    df = pd.concat(
        [
            get_df_data(tr_p, tr_pw, 1, "train"),
            get_df_data(tr_n, tr_nw, 0, "train"),
            get_df_data(va_p, va_pw, 1, "val"),
            get_df_data(va_n, va_nw, 0, "val"),
            get_df_data(te_p, te_pw, 1, "test"),
            get_df_data(te_n, te_nw, 0, "test"),
        ],
        ignore_index=True,
    )
    assert_weight_column_gt_one(df)
    return df


def make_mix_dataframe(
    df_rns: pd.DataFrame, df_bns: pd.DataFrame, df_sns: pd.DataFrame, seed: int = 0
) -> pd.DataFrame:
    """
    MIX strategy: keep all positives from one table and combine 1/3 of each
    negative set (RNS/BNS/SNS), matching the manuscript MIX scheme.
    """
    rng = random.Random(seed)
    pos = df_rns.loc[df_rns.Class_type == 1].copy()

    def _sample_neg(df):
        neg = df.loc[df.Class_type == 0].reset_index(drop=True)
        n = max(1, int(neg.shape[0] / 3))
        idx = rng.sample(neg.index.tolist(), n)
        return neg.loc[idx]

    neg = pd.concat([_sample_neg(df_rns), _sample_neg(df_bns), _sample_neg(df_sns)], ignore_index=True)
    out = pd.concat([pos, neg], ignore_index=True)
    assert_weight_column_gt_one(out)
    return out
