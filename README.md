# ADReSSo RFA reproduction

Reproduction of Gogoi et al. 2025, *Leveraging AM and FM Rhythm Spectrograms for Dementia Classification and Assessment* ([arXiv 2506.00861](https://arxiv.org/abs/2506.00861)), on the ADReSSo-2021 dataset. The authors' code is at [seemark11/DhiNirnayaAMFM](https://github.com/seemark11/DhiNirnayaAMFM).

## Baseline reproduction

ViT-BERT test accuracy (%), mean ± std over seeds 1, 3 and 4, 70 test speakers. The training code is unchanged from the authors' notebook ("as coded").

| # | ViT input (C1, C2, C3) | Published | Paper's head: FC 1536 → 2 | Authors' code: MLP head |
|---|---|---|---|---|
| [01](Baseline_Reproduction/01_paper_fc_head) | Mel, ΔMel, ΔΔMel (baseline) | 73.33 ± 0.67 | 66.19 ± 1.35 | 75.24 ± 2.43 |
| [01](Baseline_Reproduction/01_paper_fc_head) | FM, ΔFM, ΔΔFM | 71.43 ± 0.10 | 63.81 ± 2.43 | 74.29 ± 3.50 |
| [01](Baseline_Reproduction/01_paper_fc_head) | AM, ΔAM, ΔΔAM | 74.29 ± 0.23 | 70.95 ± 1.78 | 75.71 ± 1.17 |
| [02](Baseline_Reproduction/02_delta_mel_am_fm) | ΔMel, ΔAM, ΔFM | – | 65.71 ± 1.17 | 71.43 ± 5.08 |
| [03](Baseline_Reproduction/03_mel_am_fm) | Mel, AM, FM | – | 67.14 ± 2.02 | 71.90 ± 2.69 |
| [04](Baseline_Reproduction/04_ddelta_mel_am_fm) | ΔΔMel, ΔΔAM, ΔΔFM | – | 68.57 ± 1.17 | 70.95 ± 3.75 |

- **The paper as described is not reproduced:** its single FC layer gives 64–71%.
- **The authors' notebook head does reproduce the published numbers.**
- **Mixing the three spectrograms across channels (02–04) does not beat the paper's [X, ΔX, ΔΔX] inputs.**
- The FM MLP-head value is from the 2026-12-29 run. The 2026-12-28 run gave 73.33.

## Data

The ADReSSo-2021 data is licensed through DementiaBank/TalkBank and is **not included** in this repository. Set `ADRESSO_SEARCH_ROOT` to a folder that contains the challenge audio, segmentation CSVs, `task1.csv` and `task2.csv`.
