#!/bin/bash
# Demo: HiPore-C_GM12878 1 Mb (low resolution), held-out chr1
set -e
DEMO_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DEMO_DIR"

source /data/xujs/miniconda3/etc/profile.d/conda.sh
conda activate GLASS

mkdir -p logs results
python -u SGMCI.py \
  --use_nodeid --use_seed --use_maxzeroone \
  --repeat 1 --device 0 --epochs 5 \
  --dataset HiPore-C_GM12878_1Mb \
  --ns_mode MIX --decompose ND \
  --test_chr chr1 --genome hg38 --binsize 1Mb \
  2>&1 | tee logs/demo_LR.log

echo "LR demo finished. Results under results/HiPore-C_GM12878_1Mb/"
