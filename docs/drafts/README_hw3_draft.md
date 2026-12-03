# HW3: Break the Network (DS 7400)

The experiment summary (1–2 pages) is in `hw3/HW3_experiment_summary.pdf`. Per-experiment notes with
predictions recorded before each run are in `hw3/experiments/EXP-01.md` and `EXP-02.md`.

## Task and dataset

- **Task:** classify one argumentative unit (a sentence or clause) into one of four types:
  fact, value, policy, testimony. My research goal is to find demands (policy) in organizations'
  comments on the U.S. AI Action Plan RFI, which has no labels, so the classifier is trained on CDCP.
- **Dataset:** CDCP (Park & Cardie, LREC 2018): 731 public comments on a CFPB debt-collection rule,
  segmented into units and labeled by two human annotators per comment, with a third resolving
  conflicts (Krippendorff's α = 0.648 for unit type). `reference` units are dropped.
  Split: train 2,742 / dev 525 / test 836.
- **Data is not committed.** CDCP has no license file in its distribution, so the repo contains a
  fetch script instead: `training/fetch_cdcp.py`.

## Baseline (HW2)

![architecture](hw3/figures/hw3_architecture.png)

Frozen `all-MiniLM-L6-v2` → mean pooling → L2 normalize → MLP 384→128 (ReLU, dropout 0.2) → 4.
Only the MLP is trained (49,796 parameters). Plain SGD, lr 0.1, batch 32, weight decay 1e-4,
unweighted cross-entropy, early stopping on dev loss (patience 20). Test error 0.292 ± 0.005.

**Problem: the value sink.** When unsure, the model defaults to value, the most frequent class
(45% of training data). On dev (seed 0) it sent 72% of missed policy (18/25), 55% of missed fact
(16/29) and 63% of missed testimony (15/24) sentences to value.

## Proposed modifications

### Experiment 1: encoder fine-tuning (Figure b)

- Train every MiniLM weight on CDCP, keeping the data, split, head and loss.
- Fine-tuning needs a different setup: AdamW, encoder lr 1e-5 (chosen on dev loss from
  {1e-5, 2e-5, 3e-5, 5e-5, 1e-4}), head lr 1e-3, weight decay 0.01, 50-step warmup, early stopping
  on dev loss with patience 3, max 15 epochs.
- **Frozen-encoder control:** the same setup with the encoder frozen, to separate the effect of the
  setup from the effect of training the encoder.
- **Ablation:** train only the top 2 of 6 encoder layers.

### Experiment 2: cue-preserving pooling with a learned gate (Figure c)

Built on the fine-tuned model. Only the pooling changes. From the token vectors h_t:

- mean branch: m = mean of h_t (the current pooling)
- cue branch: a_t = softmax_t(w · h_t) over word tokens ([CLS]/[SEP] excluded), c = Σ a_t h_t
- gate: g = sigmoid(W_g [m; c] + b), one value per sentence
- z = g·c + (1 − g)·m → L2 normalize → same head. CUE-GATE adds 1,153 parameters. CUE-ONLY adds 384
  and CUE-LIST 769.

| variant | cue scores | gate |
|---|---|---|
| CUE-GATE | learned | learned |
| CUE-ONLY | learned | fixed to 1 |
| CUE-LIST | fixed to my word list | learned |
| FT-all (reference) | – | fixed to 0 |

Word list for CUE-LIST, chosen before the run from my coding of dev errors:
should, must, required, need to, needs to, please, important, I, my, experience.

All conditions use seeds 0, 1, 2. Dev is used only for early stopping and the lr rule. Test is
scored once per final run.

## How to run

```bash
# environment
python3 -m venv training/.venv && training/.venv/bin/pip install -r training/requirements.txt

# data
training/.venv/bin/python training/fetch_cdcp.py

# Experiment 1 (lr grid, frozen-encoder control, top-2, FT-all, about 30 min on CPU)
caffeinate -i training/.venv/bin/python training/hw3_overnight.py   # macOS. Drop caffeinate elsewhere

# Experiment 2 (about 25 min on CPU). Needs Experiment 1's FT-all weights.
training/.venv/bin/python training/hw3_exp2.py occlusion
training/.venv/bin/python training/hw3_exp2.py check
training/.venv/bin/python training/hw3_exp2.py run
training/.venv/bin/python training/hw3_exp2.py analyze

# diagnostics used to form the hypotheses (no network training). frames.py needs Experiment 1.
training/.venv/bin/python hw3/diagnostics/diag.py
training/.venv/bin/python hw3/diagnostics/diag2.py
training/.venv/bin/python hw3/diagnostics/frames.py
```

Outputs: `training/results/hw3/` (Experiment 1), `training/results/hw3_exp2/` (Experiment 2),
`training/results/hw3_diag/` (diagnostics). Model weights go to `training/runs/` and are gitignored.
Files that contain CDCP text are gitignored (`training/results/hw3_diag/`,
`training/results/hw3/partC_*.json`, `training/results/hw3_exp2/occlusion.json`). Rerun the scripts
to regenerate them.
Per-run arrays (.npy) are not committed. The committed report.md already includes the near-tie
analysis and the t-SNE map. Regenerating those two sections requires rerunning Experiment 2 from
scratch.

## Main results

CDCP test set, mean ± std over 3 seeds.

| | HW2 | frozen-encoder control | top-2 | FT-all | CUE-GATE | CUE-ONLY | CUE-LIST |
|---|---|---|---|---|---|---|---|
| test error | 0.292 ± 0.005 | 0.290 ± 0.002 | 0.261 ± 0.011 | **0.223 ± 0.007** | 0.227 ± 0.007 | 0.226 ± 0.008 | 0.225 ± 0.009 |
| macro-F1 | 0.649 | 0.650 | 0.700 | **0.751** | 0.745 | 0.747 | 0.748 |
| policy F1 | 0.614 | 0.635 | 0.764 | **0.814** | 0.808 | 0.807 | 0.809 |
| testimony F1 | 0.749 | 0.746 | 0.756 | **0.808** | 0.802 | 0.805 | 0.808 |

- Experiment 1: the gain comes from training the encoder. The frozen-encoder control does not
  improve, and more trained layers help more. Missed policy sentences sent to value: 29 → 10 (seed 0).
- Experiment 2: no variant differs from FT-all beyond seed noise. Occlusion shows FT-all already
  reacts to "should". The CUE-LIST gate opens for policy cues (median 0.91) and stays shut for
  testimony sentences with list words (0.12).
- Cost: fine-tuning trains 22.6M parameters instead of 50K (about 22 s vs under 1 s per epoch on CPU).
- Not evaluated on the RFI (no gold labels). FT-all flags 73% of RFI sentences containing should, must,
  need to, ought to or require as policy, against 19% for HW2. Its precision there is unknown.

## Manual error coding

`hw3/coding/` holds my coding of 58 CDCP dev sentences (errors and contrast cases of FT-all, seed 0),
without sentence text. See `hw3/coding/README.md` for groups, tags and how to rebuild the sheet.

## What I learned

- Moving a decision boundary (class weights) cannot fix an intermixed representation. Changing the
  representation can.
- A control is what makes a gain attributable: without the frozen-encoder control, the optimizer
  change could have explained the result.
- Check whether a signal is already used before adding a mechanism to preserve it. Apart from policy,
  single words were not enough. Next, I would model relations between words and widen the unit to
  neighboring sentences or paragraphs.

## Limitations

One dataset and split. Encoder lr at the edge of the grid. Manual coding by a single coder, not blind
to labels or predictions.
