# 01 · ViT-BERT with the classifier head as described in the paper

**Question:** if the ViT-BERT model is built exactly as the paper describes it, with one linear layer after the 1536-d concatenation, does it reproduce Table 2?

**Answer: no.** It gives 64–72% instead of the published 71–74%.

## Setup

| | |
|---|---|
| Paper | Gogoi et al. 2025, *Leveraging AM and FM Rhythm Spectrograms for Dementia Classification and Assessment* ([arXiv 2506.00861](https://arxiv.org/abs/2506.00861)), Table 2 |
| Authors' code followed | [seemark11/DhiNirnayaAMFM](https://github.com/seemark11/DhiNirnayaAMFM), `models/classification/dl_models/End-to-end-ViTs-BERT.ipynb` |
| Data | ADReSSo-2021: participant-only speech, 161 training and 70 test speakers |
| Acoustic branch | [X, ΔX, ΔΔX] of a Mel, FM or AM spectrogram, resized to 224×224 → frozen `vit_base_patch16_224.augreg_in21k` (the ViT named in the paper) → 768 |
| Linguistic branch | wav2vec2-large-960h transcript → frozen BERT-base (64 tokens, mean-pooled) → 768 |
| **Classifier head** | **concat (1536) → `Linear(1536, 2)` → softmax: 3,074 trainable parameters (paper Sec. 3.2)** |
| Training | 5-fold split of the training set, Adam lr 8e-5, batch 16, 100 epochs, class weights 1 / 2.05, the 5 fold models' weights averaged, seeds 1, 3, 4 |

The weights kept per fold are reported two ways:
- **as_coded:** what the authors' notebook actually keeps, which is the last epoch, because it saves a reference to `state_dict()` instead of a copy.
- **best_epoch_copy:** what the notebook intends, a real copy of the best-validation epoch.

## Results (70 test speakers, mean ± std over seeds 1, 3, 4)

| Input | Paper accuracy | **as_coded** accuracy / weighted F1 | best_epoch_copy accuracy / weighted F1 |
|---|---|---|---|
| Mel, Δ, ΔΔ (baseline) | 73.33 ± 0.67 | **66.19 ± 1.35** / 64.37 | 72.38 ± 2.94 / 71.89 |
| FM, Δ, ΔΔ | 71.43 ± 0.10 | **63.81 ± 2.43** / 60.75 | 64.76 ± 1.78 / 63.12 |
| AM, Δ, ΔΔ | 74.29 ± 0.23 | **70.95 ± 1.78** / 70.52 | 71.90 ± 1.78 / 71.61 |

- Source: Kaggle run on 2026-12-28, 2× T4. Per-seed values are in [`results/table2_paper_fc_head.csv`](results/table2_paper_fc_head.csv). The full Table 2 output of that run, including the notebook's MLP head and the notebook's ViT, is in [`results/kaggle_run_2026-12-28_table2_all_heads.txt`](results/kaggle_run_2026-12-28_table2_all_heads.txt).
- An earlier Kaggle run of the same code gave as_coded Mel 65.24, FM 64.29 and AM 67.62.

## Findings

- With the paper's own head, every row is **3–8 points below the paper**.
- The published numbers appear only with the authors' notebook head, `MultimodalFeedForwardModel`, which has about 526k parameters. That is experiment 02.
- The paper's ±0.10 and ±0.23 cannot come from 3 runs on 70 test speakers: one speaker is 1.43 points, so the smallest non-zero std is ±0.67.

## Run

The script runs on Kaggle with GPU T4 ×2 and Internet ON, and takes about 25 minutes:

```bash
export ADRESSO_SEARCH_ROOT=/path/to/ADReSSo21   # folder with the ADReSSo-2021 audio, segmentation CSVs and task1.csv
python rfa_vitbert_paper_fc_head.py
```

It writes `table2_paper_fc_head.csv` to `$RFA_WORK` (default `/kaggle/working/rfa_exact`).

**Gaps filled:**
- The notebook calls `apply_speed_perturbation` without defining it; it is implemented here as a resampling speed change.
- The notebook's augmentation is unseeded; here it is seeded with 0 so runs repeat.
