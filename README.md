# ADReSSo RFA reproduction

Reproduction of Gogoi et al. 2025, *Leveraging AM and FM Rhythm Spectrograms for Dementia Classification and Assessment* ([arXiv 2506.00861](https://arxiv.org/abs/2506.00861)), on the ADReSSo-2021 dataset. The authors' code is at [seemark11/DhiNirnayaAMFM](https://github.com/seemark11/DhiNirnayaAMFM).

## Baseline reproduction

| # | Experiment | Result (AM / Mel / FM accuracy) | Paper |
|---|---|---|---|
| [01](Baseline_Reproduction/01_paper_fc_head) | ViT-BERT with the head as described in the paper: concat 1536 → one linear layer → 2 (3,074 parameters) | 70.95 / 66.19 / 63.81 | 74.29 / 73.33 / 71.43 |

More experiments will be added as subfolders of `Baseline_Reproduction/`.

## Data

The ADReSSo-2021 data is licensed through DementiaBank/TalkBank and is **not included** in this repository. Set `ADRESSO_SEARCH_ROOT` to a folder that contains the challenge audio, segmentation CSVs, `task1.csv` and `task2.csv`.
