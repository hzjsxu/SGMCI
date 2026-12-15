#!/bin/bash
# Resolve package root regardless of invocation directory.
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

# Pretrain GAE structural node embeddings used by SGMCI.
# Outputs are written to ./Emb/ and later loaded by SGMCI*.py.

# Low resolution (1 Mb) — example GM12878
python scripts/GNNEmb.py --use_nodeid --device 0 \
    --dataset HiPore-C_GM12878_1Mb --name HiPore-C_GM12878_1Mb \
    --ns_mode RNS --decompose ND --genome hg38 --binsize 1Mb \
    --path Emb --optruns 1

# Medium resolution (100 kb): typically run per chromosome (GNNEmb_MR.py)
# python scripts/GNNEmb_MR.py --use_nodeid --device 0 \
#     --dataset HiPore-C_GM12878_chr1_100kb --name HiPore-C_GM12878_chr1_100kb \
#     --ns_mode RNS --decompose ND --genome hg38 --binsize 100kb \
#     --path Emb --optruns 1

# High resolution (5 kb): typically run per chromosome region (GNNEmb_HR.py)
# python scripts/GNNEmb_HR.py --use_nodeid --device 0 \
#     --dataset HiPore-C_GM12878_5kb --name HiPore-C_GM12878_5kb \
#     --ns_mode RNS --decompose ND --genome hg38 --binsize 5kb \
#     --path Emb --optruns 1
