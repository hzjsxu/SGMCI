# SGMCI

**SGMCI** predicts multi-way chromatin interactions (MCIs) from pairwise Hi-C contact maps by casting MCI inference as subgraph classification on the Hi-C graph.

<img width="2384" height="2588" alt="image" src="https://github.com/user-attachments/assets/3550bb3c-b9cf-4633-abe8-5e58ed1d741e" />

Multi-way chromatin interactions (MCIs) orchestrate higher-order genome organization, yet their genome-wide inference from Hi-C remains challenging. We present SGMCI, a subgraph representation learning framework that casts MCI prediction as subgraph classification on Hi-C graphs. SGMCI integrates graph autoencoder-derived node embeddings, graph convolutional message passing, concatenated readout, and MLP decoding. Performance is assessed by chromosome-level leave-one-out cross-validation. Across four human and mouse cell lines and three resolutions, SGMCI achieves satisfactory performance. Predictions are validated by DNA seqFISH+. Additionally, cell-type-specific MCIs identified by SGMCI are enriched for cell-identity genes. SGMCI offers a scalable route to decode 3D genome architecture from Hi-C data.

## Overview

1. **Feature extraction (GAE)**: a graph autoencoder learns topology-aware node embeddings by reconstructing Hi-C adjacency (encoder: GCN; decoder: inner-product Â = σ(ZZ^T)). See `scripts/GNNEmb.py` / `GNNEmb_MR.py` / `GNNEmb_HR.py` and `utils/models*.py` (`GAE`).
2. **Negative sampling**: RNS / BNS / SNS (and MIX) construct negatives at increasing difficulty (`preprocess/negative_sampling.py`).
3. **Subgraph classifier**: GLASS-style message passing + concatenated mean / max / size pooling + MLP scoring.

Three resolution entry points (Python entrypoints live under `scripts/`):

| Resolution           | Runner                 | Main script             | Model file             | GAE pretrain             |
| -------------------- | ---------------------- | ----------------------- | ---------------------- | ------------------------ |
| Low (e.g. 1 Mb)      | `01_run_SGMCI_LR.sh` | `scripts/SGMCI.py`    | `utils/models.py`    | `scripts/GNNEmb.py`    |
| Medium (e.g. 100 kb) | `02_run_SGMCI_MR.sh` | `scripts/SGMCI_MR.py` | `utils/models_MR.py` | `scripts/GNNEmb_MR.py` |
| High (e.g. 5 kb)     | `03_run_SGMCI_HR.sh` | `scripts/SGMCI_HR.py` | `utils/models_HR.py` | `scripts/GNNEmb_HR.py` |

## Evaluation protocols (resolution-dependent)

| Resolution       | Graph scope                | What is held out                                                          | Split rule                                                                                 |
| ---------------- | -------------------------- | ------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------ |
| **1 Mb**   | One genome-wide Hi-C graph | MCI **labels** on val/test chromosomes (nodes/edges remain visible) | Candidate `Data_type` in `test_{chr}_subgraphs/*.pth`; intended val = next chromosome  |
| **100 kb** | Per-chromosome graphs      | Test/val **nodes, edges, and labels**                               | `split_chrom`: test = held-out chr; val = next chr (wrap last→first); train = remainder |
| **5 kb**   | Per-region (~20 Mb) graphs | All regions on val/test chromosomes                                       | Same chromosome LOOCV; region graphs on train chromosomes only                             |

Authoritative fold tables and graph masks (GM12878 MIX examples):

| File                                                                                  | Content                                          |
| ------------------------------------------------------------------------------------- | ------------------------------------------------ |
| [`docs/splits/LOOCV_split_table_1Mb.tsv`](docs/splits/LOOCV_split_table_1Mb.tsv)     | 23 folds; candidate counts by train/val/test     |
| [`docs/splits/graph_masks_1Mb.tsv`](docs/splits/graph_masks_1Mb.tsv)                 | Genome-wide visibility + label-holdout policy    |
| [`docs/splits/LOOCV_split_table_100kb.tsv`](docs/splits/LOOCV_split_table_100kb.tsv) | 23 folds; per-chrom candidate/edge counts        |
| [`docs/splits/graph_masks_100kb.tsv`](docs/splits/graph_masks_100kb.tsv)             | Which chromosome graphs enter training           |
| [`docs/splits/LOOCV_split_table_5kb.tsv`](docs/splits/LOOCV_split_table_5kb.tsv)     | 23 folds; per-chrom region candidate/edge counts |
| [`docs/splits/graph_masks_5kb.tsv`](docs/splits/graph_masks_5kb.tsv)                 | Which region graphs enter training               |

## Environment

```bash
pip install -r requirements.txt
# Install a CUDA-matched PyTorch Geometric stack consistent with torch==1.9.0
```

```markdown
## Requirements:
You'll need to install the following packages in order to run the codes.
- python 3.9.6
- pytorch 1.9.0
- torch-geometric 1.7.2
- scikit-learn 1.3.2
- networkx 3.2.1
- numpy 1.22.3
- pandas 1.3.5
- umap-learn 0.5.6

We recommend using conda (the project root provides environment.yml):
conda env create -f environment.yml
conda activate SGMCI
```

## Data layout (expected)

Place processed tables under `./dataset/` (or symlink the project-level `dataset/` folder here):

```
SGMCI/
├── dataset/
│   ├── hg38.1Mb.node_num.txt
│   ├── hg38.100kb.node_num.txt
│   ├── hg38.5kb.chrom_region.node_num.txt
│   ├── HiPore-C_GM12878_1Mb/
│   │   ├── edge_list.txt
│   │   └── test_chr1_subgraphs/ND_MIX_subgraphs.pth
│   ├── HiPore-C_GM12878_100kb/chr1/{edge_list.txt,ND_MIX_subgraphs.pth}
│   └── HiPore-C_GM12878_5kb/chr2/chr2_0-20000000/{edge_list.txt,ND_MIX_subgraphs.pth}
├── Emb/          # GAE embeddings, e.g. HiPore-C_GM12878_1Mb_64.pt
├── scripts/      # SGMCI*.py, datasets*.py, GNNEmb*.py
├── preprocess/   # RNS/BNS/SNS/MIX negative sampling
├── config/
├── docs/splits/  # LOOCV tables
└── results/      # prediction results
```

A lightweight runnable subset lives under `demo/` (see `demo/README.md`).

## Quick start (GM12878 examples)

```bash
# 1) Pretrain GAE node embeddings
bash run_pretrain_node_embedding.sh

# 2) Train / evaluate at three resolutions
bash 01_run_SGMCI_LR.sh   # HiPore-C_GM12878_1Mb
bash 02_run_SGMCI_MR.sh   # HiPore-C_GM12878_100kb
bash 03_run_SGMCI_HR.sh   # HiPore-C_GM12878_5kb
```

```bash
python scripts/SGMCI.py --use_nodeid --use_seed --use_maxzeroone --repeat 1 --device 0 \
  --dataset HiPore-C_GM12878_1Mb --ns_mode MIX --decompose ND \
  --test_chr chr1 --genome hg38 --binsize 1Mb
```

## Contact

Issues: please submit via repository issues (include error logs, commands, environment info, and reproduction)
