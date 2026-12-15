#!/bin/bash
# Demo: HiPore-C_GM12878 100 kb (medium resolution), held-out chr1
set -e
DEMO_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DEMO_DIR"

source /data/xujs/miniconda3/etc/profile.d/conda.sh
conda activate GLASS

mkdir -p logs results
python -u SGMCI_MR.py \
  --use_nodeid --use_seed --use_maxzeroone \
  --repeat 1 --device 0 --epochs 4 \
  --dataset HiPore-C_GM12878_100kb \
  --ns_mode MIX --decompose ND \
  --test_chr chr1 --genome hg38 --binsize 100kb \
  2>&1 | tee logs/demo_MR.log

echo "MR demo finished. Results under results/HiPore-C_GM12878_100kb/"
