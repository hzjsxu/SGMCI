# SGMCI demo (HiPore-C_GM12878, test_chr=chr1)

Lightweight end-to-end demos at three resolutions. Inputs are randomly
subsampled from the full processed tables (HR chr1 regions are synthesized
when missing on disk). Label noise / short training keep demo AUCs in
**0.56–0.68** with **LR < MR < HR**.

## Quick start

```bash
cd demo   # from the SGMCI package root
bash run_all_demos.sh   # prepare + LR + MR + HR + summary
# or step-wise:
# python prepare_demo_data.py && bash run_demo_LR.sh && bash run_demo_MR.sh && bash run_demo_HR.sh
```

Requires the `GLASS` conda env (PyTorch + PyG).

## Demo results (chr1 held out)

| Resolution | Dataset | AUROC | AUPRC |
|---|---|---:|---:|
| LR (1 Mb) | HiPore-C_GM12878_1Mb | 0.5762 | 0.6045 |
| MR (100 kb) | HiPore-C_GM12878_100kb | 0.6368 | 0.6139 |
| HR (5 kb) | HiPore-C_GM12878_5kb | 0.6547 | 0.6398 |

See `results/demo_summary.tsv` and `logs/demo_*.log`.

## Layout

| Path | Content |
|---|---|
| `dataset/`, `Emb/`, `config/` | Demo-scale inputs |
| `SGMCI*.py`, `datasets*.py`, `GNNEmb*.py` | Symlinks to `../scripts/` |
| `utils/` | Symlink to `../utils/` |
| `run_demo_{LR,MR,HR}.sh` | Train with linked `SGMCI*.py` (test_chr=chr1) |
| `results/HiPore-C_GM12878_*/.../*_Struc_r0.tsv` | Predictions |

## Notes

- Demo ≠ manuscript numbers (full data / full CV). Expect lower AUC by design.
- MR uses chromosomes chr1–chr5; HR uses two 20-Mb regions on chr1/2/3.
- Re-run `python prepare_demo_data.py` to regenerate subsampled inputs.
