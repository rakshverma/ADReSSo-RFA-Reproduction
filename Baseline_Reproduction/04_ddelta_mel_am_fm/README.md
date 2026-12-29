# 04 · ViT input [ΔΔMel, ΔΔAM, ΔΔFM]

**Question:** the paper feeds the ViT [X, ΔX, ΔΔX] of one spectrogram. Is it better to put the second-order deltas of the three spectrograms into the three channels, (C1, C2, C3) = (ΔΔMel, ΔΔAM, ΔΔFM)?

**Answer: no.** With either head, it scores below the paper's single-spectrogram inputs.

## Setup

Same as [experiment 01](../01_paper_fc_head):
- paper's ViT (`vit_base_patch16_224.augreg_in21k`, frozen) and wav2vec2-large-960h transcripts → BERT-base (64 tokens);
- 5 folds, Adam lr 8e-5, batch 16, 100 epochs, class weights 1 / 2.05, fold weights averaged;
- seeds 1, 3 and 4; 161 training and 70 test speakers.

Only the ViT's three input channels change. Each channel is computed and resized to 224×224 exactly as in the authors' notebook, with no rescaling (Mel in dB, AM/FM rhythm magnitudes). Both classifier heads are run:
- **FC head:** the paper's description, concat 1536 → `Linear(1536, 2)`, 3,074 parameters;
- **MLP head:** the authors' notebook, `MultimodalFeedForwardModel`, about 526k parameters.

## Results (accuracy %, mean ± std over seeds 1, 3, 4; weighted F1 for as coded)

| Input (C1, C2, C3) | FC head (as coded) | FC weighted F1 | FC head (best-epoch copy) | MLP head (as coded) | MLP weighted F1 | MLP head (best-epoch copy) |
|---|---|---|---|---|---|---|
| **ΔΔMel, ΔΔAM, ΔΔFM** | **68.57 ± 1.17** | 66.48 | 70.95 ± 4.71 | **70.95 ± 3.75** | 69.64 | 70.00 ± 8.16 |

| Reference, same run: [X, ΔX, ΔΔX] | Paper | FC head (as coded) | FC head (best-epoch copy) | MLP head (as coded) | MLP head (best-epoch copy) |
|---|---|---|---|---|---|
| Mel, ΔMel, ΔΔMel | 73.33 | 66.19 ± 1.35 | 72.38 ± 2.94 | 75.24 ± 2.43 | 72.86 ± 5.35 |
| AM, ΔAM, ΔΔAM | 74.29 | 70.95 ± 1.78 | 71.90 ± 1.78 | 75.71 ± 1.17 | 74.29 ± 2.02 |
| FM, ΔFM, ΔΔFM | 71.43 | 63.81 ± 2.43 | 66.19 ± 2.43 | 74.29 ± 3.50 | 66.67 ± 5.39 |

- Source: Kaggle run on 2026-12-29 (2× T4, 36 min). All six inputs were computed in that one run, so these rows compare like for like.
- Per-seed values: [`results/table2_ddelta.csv`](results/table2_ddelta.csv). Full Table 2 output of the run: [`results/kaggle_run_2026-12-29_table2_all_inputs.txt`](results/kaggle_run_2026-12-29_table2_all_inputs.txt).

## Run

Experiments 02, 03 and 04 share one script, which computes all inputs in one pass. `RFA_INPUTS` picks which ones to train:

```bash
export ADRESSO_SEARCH_ROOT=/path/to/ADReSSo21
RFA_INPUTS=ddelta python rfa_vitbert_cross_inputs.py          # this experiment only
RFA_INPUTS=delta,raw,ddelta,mel,am,fm python rfa_vitbert_cross_inputs.py   # all, as in the reported run
```
