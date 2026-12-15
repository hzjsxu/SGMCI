#!/bin/bash
# Resolve package root regardless of invocation directory.
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

# Medium-resolution (100 kb) SGMCI training example.

hg38_chroms=(chr1 chr2 chr3 chr4 chr5 chr6 chr7 chr8 chr9 chr10
        chr11 chr12 chr13 chr14 chr15 chr16 chr17 chr18 chr19 chr20
        chr21 chr22 chrX)

#####################################################################################
#############################  HiPore-C GM12878 100kb  ##############################
#####################################################################################
for chrom in ${hg38_chroms[*]}; do
    echo "${chrom}"
    # python scripts/SGMCI_MR.py --use_nodeid --use_seed --use_maxzeroone --repeat 1 --device 0 \
    #     --dataset HiPore-C_GM12878_100kb --ns_mode RNS --decompose ND \
    #     --test_chr ${chrom} --genome hg38 --binsize 100kb
    # python scripts/SGMCI_MR.py --use_nodeid --use_seed --use_maxzeroone --repeat 1 --device 0 \
    #     --dataset HiPore-C_GM12878_100kb --ns_mode BNS --decompose ND \
    #     --test_chr ${chrom} --genome hg38 --binsize 100kb
    # python scripts/SGMCI_MR.py --use_nodeid --use_seed --use_maxzeroone --repeat 1 --device 0 \
    #     --dataset HiPore-C_GM12878_100kb --ns_mode SNS --decompose ND \
    #     --test_chr ${chrom} --genome hg38 --binsize 100kb
    python scripts/SGMCI_MR.py --use_nodeid --use_seed --use_maxzeroone --repeat 1 --device 0 \
        --dataset HiPore-C_GM12878_100kb --ns_mode MIX --decompose ND \
        --test_chr ${chrom} --genome hg38 --binsize 100kb
done
