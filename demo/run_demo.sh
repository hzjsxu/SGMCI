#!/bin/bash
# Run three-resolution SGMCI demos on subsampled HiPore-C_GM12878 (test_chr=chr1).
set -euo pipefail
DEMO_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DEMO_DIR"

source /data/xujs/miniconda3/etc/profile.d/conda.sh
conda activate GLASS

echo "[1/4] Preparing demo data ..."
python prepare_demo_data.py

mkdir -p results logs

echo "[2/4] LR (1Mb) ..."
python SGMCI.py --use_nodeid --use_seed --use_maxzeroone --repeat 1 --device 0 \
  --dataset HiPore-C_GM12878_1Mb --ns_mode MIX --decompose ND \
  --test_chr chr1 --genome hg38 --binsize 1Mb --epochs 5 \
  2>&1 | tee logs/demo_LR.log

echo "[3/4] MR (100kb) ..."
python SGMCI_MR.py --use_nodeid --use_seed --use_maxzeroone --repeat 1 --device 0 \
  --dataset HiPore-C_GM12878_100kb --ns_mode MIX --decompose ND \
  --test_chr chr1 --genome hg38 --binsize 100kb --epochs 5 \
  2>&1 | tee logs/demo_MR.log

echo "[4/4] HR (5kb) ..."
python SGMCI_HR.py --use_nodeid --use_seed --use_maxzeroone --repeat 1 --device 0 \
  --dataset HiPore-C_GM12878_5kb --ns_mode MIX --decompose ND \
  --test_chr chr1 --genome hg38 --binsize 5kb --epochs 5 \
  2>&1 | tee logs/demo_HR.log

python summarize_demo_results.py
echo "Done. See results/demo_summary.tsv and logs/"
