# AI Action Plan RFI: finding organizational demands

A web application for reading the 755 organizational responses to the 2025 AI
Action Plan RFI ([90 FR 9088](https://www.federalregister.gov/documents/2025/02/06/2025-02305/request-for-information-on-the-development-of-an-artificial-intelligence-ai-action-plan))
and finding the sentences in which an organization asks some actor to act. A
neural network labels every sentence as **policy** (a demand), **value**,
**fact** or **testimony**. The app shows those labels in the text, lets you test
the model on your own text, and maps the submissions by what they demand next to
the worker-related actions of *America's AI Action Plan*.

**DS 7400 Deep Learning, Fall 2026.** Built one homework at a time: HW1 reader →
HW2 network → HW3 architecture experiments → **HW4 final application** (this
version).

- [1. Quick start](#1-quick-start)
- [2. What the application does](#2-what-the-application-does)
- [3. The model](#3-the-model)
- [4. Evaluation](#4-evaluation)
- [5. Reproducing the results](#5-reproducing-the-results)
- [6. Repository layout](#6-repository-layout)
- [7. Development history (HW1–HW3)](#7-development-history-hw1hw3)
- [8. Limitations](#8-limitations)
- [9. Data, libraries, AI use and licenses](#9-data-libraries-ai-use-and-licenses)

## 1. Quick start

You need **Node.js 20+** and **Python 3.11+**. Everything below runs from the
repository root, and nothing is installed globally.

```bash
git clone https://github.com/kim-siwan/ai-corpus-discourse.git
cd ai-corpus-discourse
```

**Terminal 1: the backend (model server).**

```bash
python3 -m venv training/.venv
training/.venv/bin/pip install -r training/requirements.txt
training/.venv/bin/uvicorn app:app --app-dir backend --port 8000
```

**Terminal 2: the viewer.**

```bash
cd viewer && npm install && npm run dev
```

Then open <http://localhost:5173>.

- **Trained weights are in the repository**: `training/artifacts_hw4/ft_tapt_seed0/model.pt`
  (86 MB, plain git, no LFS). There is no separate download step.
- On its first start, the backend downloads the base encoder
  [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
  (about 90 MB) from Hugging Face. It supplies the tokenizer and the network's
  shape, and the committed weights then replace all of its parameters.
- **Without the backend** the viewer still works: the Corpus tab shows the
  stored predictions (`viewer/public/predictions/`), and the Voices tab reads
  `viewer/public/voices/voices.json`. Live prediction and the Model tab say
  "Prediction is off" and show the command to start the backend.
- **The HW2 model** can still be served for comparison:
  `RFI_MODEL=hw2 training/.venv/bin/uvicorn app:app --app-dir backend --port 8000`.
- **Interactive training** (Model tab) also needs the CDCP training data, which
  is not redistributed here: `training/.venv/bin/python training/fetch_cdcp.py`.

## 2. What the application does

The research question behind the app is *which organizations' demands were taken
up by the AI Action Plan, and whose were dropped*. Answering it needs the
demands first. The app finds them with a trained network and gives the reader
ways to check and explore them.

The workflow: open a submission, see its demands highlighted → check the model
on any sentence → compare submissions by what they demand → read the closest
demands next to a Plan action.

**Corpus tab: reading (HW1, HW2, HW4)**

- Search the 752 submissions with text by keyword, organization or respondent
  type. Each opens as numbered paragraphs.
- **Sentences predicted as demands are shaded.** Hover any sentence to see
  its four probabilities. The backend labels the whole submission when it
  opens (`GET /predict/document/{doc_id}`).
- "Show predicted types" switches the predictions off, for hand-coding without
  seeing the model.
- Tag a paragraph or a phrase with your own labels (stand-off annotations,
  stored in SQLite and in the browser).

**Model tab: inspecting the model (HW2–HW4)**

- **Try the model on any text.** Paste text and press Predict. Demand sentences
  come back shaded, with a table of every sentence's probabilities (`POST /predict`).
  Predict stays disabled until there is text, and an unreachable backend is
  reported in the panel.
- **Training monitor.** The served model's train and dev loss per epoch, its
  train / dev / test scores, and a comparison table with the earlier models.
- **Interactive training.** Choose a learning rate, the number of epochs and the
  class weighting, press Train, and watch the loss curves update. This trains
  the small HW2 network on frozen embeddings, so once the CDCP embeddings are
  cached a run takes seconds. Runs are
  saved to `training/runs/`; they never replace the served model and never score
  the test set.

**Voices tab: comparing submissions (new in HW4)**

- **Map.** One dot per submission (749 with at least one predicted demand),
  placed by *what its demands are about*. Colour shows the respondent type from
  the docket, and checkboxes filter by type.
- **Click a dot** to see its three most typical demand sentences, side by side
  with a comparison submission (its nearest neighbour by default; any other dot
  can be picked). Lines on the map connect it to its five nearest submissions.
- **Compare with Action Plan.** Choose one of the six actions under
  "Empower American Workers in the Age of AI" (W1–W6). The 10 submissions with
  the demand sentence most similar to the action get a ring. The panel shows the
  action text next to that sentence, and a list lets you step through the 10.
- Every sentence has **Show paragraph** and **Open in Corpus**, so the reader can
  always check the context.
- A search box on the map finds an organization by name.
- A ring means "the closest sentence to read next to this action". It is **not**
  evidence that the Plan took up that demand, and the panel says so.

## 3. The model

### Architectures compared

| | Encoder | What is trained | Role |
|---|---|---|---|
| HW2 | all-MiniLM-L6-v2, frozen, mean pooling | MLP 384→128→4 only (49,796 weights), plain SGD, own loop | first baseline |
| HW3 FT-all | MiniLM, fine-tuned end to end | encoder + MLP head (22.6 M weights) | **baseline for HW4** |
| **HW4 FT-TAPT (served)** | MiniLM after **task-adaptive pre-training** on RFI text | same as FT-all; only the encoder's starting weights differ | final model |

Every model has the same head: mean pooling → L2 normalization →
`Linear(384→128) → ReLU → Dropout(0.2) → Linear(128→4)`.

### Task-adaptive pre-training (TAPT)

TAPT (Gururangan et al., ACL 2020, *Don't Stop Pretraining*) was not covered in
class. The classifier must be trained on CDCP, because no labelled RFI data
exists: CDCP holds **citizen** comments on a debt-collection rule. The RFI holds
**organizational** policy prose about AI. TAPT lets the encoder continue its
original pre-training task, predicting masked words, on unlabelled text from the
target corpus before it is fine-tuned on CDCP.

- **Text:** 61,385 RFI sentences (≥ 4 words) from the 526 *pool* documents, plus
  1,000 held out to monitor the loss. The 226 *evaluation* documents were split
  off first and never seen (§4).
- **Two stages**, because the released MiniLM has no masked-word head:
  - Stage A trains only the new head (transform + bias; the output matrix is tied
    to the word embeddings) with the encoder frozen. A check confirms the word
    embeddings and layer 0 changed by exactly 0.
  - Stage B trains everything for 1 epoch (AdamW, lr 5e-5, 6% warmup, batch 32,
    15% masking).
- Held-out masked-word loss: **10.90 → 6.56 (after A) → 4.15 (after B)**, 57 min on
  Apple MPS.
- All settings were fixed before the first run; none was tuned on RFI data.

### Fine-tuning

Both FT-all and FT-TAPT use HW3's recipe unchanged: AdamW, encoder lr 1e-5, head
lr 1e-3, weight decay 0.01, 50 warmup steps, batch 32, early stopping on CDCP dev
loss (patience 3, max 15 epochs), seeds 0, 1 and 2.

- The lr 1e-5 sat at the edge of HW3's grid, so the grid was extended downward.
  CDCP dev loss: 3e-6 0.538 · 5e-6 0.515 · **1e-5 0.501** · 2e-5 0.523. 1e-5 is an
  interior optimum.
- **Model selection used CDCP dev loss only, never RFI data.** Of the six
  fine-tuned runs, FT-TAPT seed 0 has the lowest dev loss (0.490), so it is the
  served model.

Code: `training/tapt.py`, `training/hw4_finetune.py`, `training/finetune.py`
(model and loop), and `backend/predict.py` (serving).

## 4. Evaluation

Two test sets, neither used for training or model selection.

### 4.1 CDCP test (in-domain), 836 sentences, mean ± sd over 3 seeds

| Model | Test error | Macro-F1 | Policy F1 |
|---|---|---|---|
| Always `value` | 0.476 | — | — |
| TF-IDF + logistic regression | 0.327 | 0.615 | 0.71 |
| HW2 | 0.292 ± 0.005 | 0.649 | 0.61 |
| HW3 FT-all | 0.223 ± 0.007 | 0.751 | 0.81 |
| **HW4 FT-TAPT** | **0.221 ± 0.005** | 0.747 | 0.82 |

On CDCP, TAPT neither helps nor hurts: the difference from FT-all is within seed
noise. TAPT targets RFI text, so this shows the adaptation cost no in-domain
performance.

### 4.2 RFI demand detection on unseen documents (the test that matters)

**Held-out split.** Before any model saw RFI text, the 752 submissions were
split **by document** (seed 4, stratified by respondent type) into 226
evaluation and 526 pool documents (`training/results/hw4/doc_split.json`). TAPT
and the coding pilot used pool documents only.

**Gold labels.** I hand-coded RFI sentences from evaluation documents **blind**
(no model output visible), in a fixed random order, following
[`hw4/coding/codebook_v1.md`](hw4/coding/codebook_v1.md). The codebook asks
whether a sentence calls on some actor to act. A 30-sentence pilot from pool
documents fixed the rules and is excluded from every number. I coded 150
sentences and excluded 15 unreadable fragments. The random sample has **107
sentences, 47 of them demands (44%)**.

A sentence counts as predicted demand when `policy` is the network's top label.

| Model (random sample, n = 107) | Precision | Recall | F1 | F1 95% CI (bootstrap by document) |
|---|---|---|---|---|
| HW2 | 0.50 | 0.04 | 0.08 | 0.00–0.19 |
| HW3 FT-all, seeds 0 / 1 / 2 | 1.00 / 1.00 / 1.00 | 0.34 / 0.40 / 0.32 | 0.51 / 0.58 / 0.48 | seed 0: 0.36–0.63 |
| **HW4 FT-TAPT, seeds 0 / 1 / 2** | 0.86 / 0.89 / 0.88 | **0.51 / 0.53 / 0.45** | **0.64 / 0.67 / 0.59** | seed 0: 0.51–0.76 |

- **HW2 → fine-tuning: a clear gain.** HW2 finds 2 of 47 demands. Every HW2 vs
  fine-tuned pair differs on an exact McNemar test (p ≤ 0.0003).
- **FT-all → FT-TAPT: a consistent direction, not significant.** Every TAPT seed
  has higher recall than every FT-all seed (mean 0.35 → 0.50; F1 0.52 → 0.63), at
  a cost in precision (1.00 → 0.88). Pairwise McNemar p = 0.12–1.0. With 47
  demands this sample cannot confirm a difference of this size.
- **Why precision and recall.** The app is used to find demands to read, so
  recall says how many demands a reader would miss, and precision says how much
  of what is highlighted is not a demand. F1 summarizes both. Error rate would be
  dominated by the majority of non-demand sentences.
- **Corpus-wide check (no labels).** The served model labels 24.8% of all 90,806
  RFI sentences as policy (HW2: 5.2%). With 44% demands in the sample, that share
  fits a recall near 0.5 at high precision.
- **Sensitivity.** Three gold `y` labels contradict the codebook (found when
  re-reading errors). The main result keeps the blind labels. With the three
  recoded, FT-TAPT seed 0 reaches P 0.86 / R 0.55 / F1 0.67
  (`training/results/hw4/rfi_score_eval_sens_n6.md`).

Full tables, paired tests and every error: `training/results/hw4/rfi_score_eval.md`.

### 4.3 Successes and failures

Success: *"The Administration should fund shared compute for universities."*
HW2: policy 0.33 (missed). FT-TAPT: **0.98**.

Every error of the served model on the random sample, read with its paragraph:

| Type | n | Example (served model's p_policy) |
|---|---|---|
| Explicit recommendation in organizational register | 2 | "we recommend that the AI Action Plan direct the State Department…" (0.23) |
| Hedged proposal (*can*, *would*) | 2 | a proposal phrased as what a joint body "can" do |
| Necessity statement without an actor | 5 | "…collaboration between the EU and the US is vital…" (0.03) |
| Fragment that needs its context (list item, split sentence) | 6 | "(a) large-scale investments in basic and applied research," (0.10) |
| Implicit demand (argued through benefit or risk) | 5 | "Overly rigid or broad-brush regulation poses a real danger…" (0.01) |
| Coder slip (gold conflicts with the codebook) | 3 | see sensitivity above |
| Debris predicted as demand (heading, bullet, reference) | 4 | "• A multi-faceted AI action plan." (0.62) |

- Only the first two rows (4 sentences) are failures where the actor and the
  action are both in the sentence. "We recommend that…" is how organizations
  make demands, and CDCP's citizens rarely write that way.
- Necessity statements are a **definition gap**: the codebook counts them, while
  CDCP mostly labels them `value`.
- Fragments and implicit demands are limits of the **sentence unit**: the
  lead-in or the argument sits elsewhere in the paragraph.

So the app treats predicted demands as **candidates to read, not as counts**.

### 4.4 The Voices view

- **Two models, two questions.** The served classifier decides which sentences
  are demands (21,441 sentences of ≥ 4 words). The **base** MiniLM decides what a
  demand is about. The fine-tuned encoder was trained to separate sentence
  types, so in its space demands sit together whatever their topic.
- **Map:** mean demand embedding per submission → t-SNE (cosine, perplexity 30,
  seed 0). Trustworthiness at k = 10 is 0.85. No clusters are drawn.
- **Rings:** the score is the highest cosine between the action text and one
  demand sentence, and the top 10 per action get a ring. The type filter hides
  rings but never re-ranks them.
- **Ring check (blind, W1 and W5, ranks 1/3/5/8/10):** 6 of 10 pairs were the same
  kind of demand as the action, 3 overlapped in topic only, 1 was unrelated, and
  none asked for the opposite (`training/results/hw4/ring_pilot_score.json`).
- **Length bias, disclosed rather than corrected:** long submissions have more
  chances to hold one close sentence. Spearman ρ between a submission's number of
  demand sentences and its score is 0.46–0.57 per action.

## 5. Reproducing the results

The app runs from the committed files (§1). The steps below rebuild them.
Model weights go to `training/runs/` (gitignored), and the CDCP data is fetched
rather than committed.

```bash
# CDCP data (needed for any training)
training/.venv/bin/python training/fetch_cdcp.py

# HW2 baseline: lr / class-weight sweep on dev, final model, test scored once
training/.venv/bin/python training/sweep.py

# HW3 baselines: lr grid, frozen-encoder control, top-2, FT-all (seeds 0-2)
training/.venv/bin/python training/hw3_overnight.py

# HW4
training/.venv/bin/python training/tapt.py --name tapt              # ~57 min on Apple MPS
training/.venv/bin/python training/hw4_finetune.py grid             # lr grid below 1e-5
training/.venv/bin/python training/hw4_finetune.py tapt --encoder training/runs/hw4/tapt/encoder
# the served model = training/runs/hw4/ft_tapt_seed0/{config.json,model.pt}
# + training/results/hw4/ft_tapt_seed0/{history,metrics}.json + training/runs/hw4/tapt/tapt_log.json
cp training/runs/hw4/ft_tapt_seed0/{config.json,model.pt} training/artifacts_hw4/ft_tapt_seed0/

# label every RFI sentence with the served model (rewrites viewer/public/predictions/)
training/.venv/bin/python backend/predict_corpus.py

# score all models against the blind coding
training/.venv/bin/python training/hw4_score_rfi.py \
    --coded hw4/coding/eval_300_coded.csv --key hw4/coding/eval_300_key.json --out-tag eval \
    --run ft_all_seed0=training/runs/hw3/ft_all_seed0 --run ft_all_seed1=training/runs/hw3/ft_all_seed1 \
    --run ft_tapt_seed0=training/runs/hw4/ft_tapt_seed0 --run ft_tapt_seed1=training/runs/hw4/ft_tapt_seed1 \
    --run ft_tapt_seed2=training/runs/hw4/ft_tapt_seed2

# Voices data: map, rings, representative sentences
training/.venv/bin/python training/hw4_voices.py
```

- `hw4_score_rfi.py` reads HW2 and FT-all seed 2 probabilities from the key
  file, and scores other models from their weights.
- The split, the coding sheets and the ring pilot are fixed once, so their
  scripts (`hw4_split.py`, `hw4_pilot_sample.py`, `hw4_eval_sample.py`,
  `hw4_ring_pilot.py`) refuse to overwrite the committed files. The coded
  sheets are in `hw4/coding/`. The sheets' instructions and buttons are in
  Korean, my first language, and are kept as used; the codes are stored in the
  CSV files, and the codebook used for coding (`codebook_v1.md`) is in English.
  `codebook_v0.md` is the Korean draft that the pilot replaced.
- The corpus itself is rebuilt by `pipeline/` (see `pipeline/README.md`).

## 6. Repository layout

```
pipeline/            NITRD listing → documents → PDF text → paragraphs (stdlib only)
  data/              documents.json, segments.json, fulltext/*.txt
backend/             FastAPI
  app.py             HW1: annotations, search, progress (SQLite)
  predict.py         sentence splitting + model serving (/predict…)
  predict_corpus.py  labels every RFI sentence once
  train_api.py       training monitor and interactive training (/train…)
viewer/              React 19 + Vite: Corpus, Model and Voices tabs
  public/            corpus data, stored predictions, voices.json
training/
  train.py, model.py           HW2 network and its explicit training loop
  finetune.py, cue_pool.py     HW3 fine-tuning and pooling variants
  tapt.py, hw4_*.py            HW4 TAPT, fine-tuning, sampling, scoring, Voices
  artifacts/                   HW2 weights and records
  artifacts_hw4/ft_tapt_seed0/ served model (weights, config, history, metrics, TAPT log)
  results/                     metrics JSON and reports per homework
hw3/                 HW3 summary PDF, experiment notes, coding, figures
hw4/
  coding/            codebooks, blind coding sheets and results, ring pilot
  actions/           W1–W6 action texts from the Plan
```

## 7. Development history (HW1–HW3)

- **HW1: reader.** Collected the 755 organizational submissions from NITRD,
  extracted text and cut it into 31,384 paragraphs. The viewer offers search,
  filters, a document view and stand-off paragraph tagging.
- **HW2: first network.** Frozen MiniLM embeddings → an MLP trained with a
  hand-written SGD loop on CDCP. It beat the TF-IDF benchmark on CDCP (error
  0.292 vs 0.327), but the gain came from the encoder: logistic regression on
  the same embeddings scored 0.291. On the RFI it labelled only 5.2% of sentences
  as policy. Missed demands fell into `value`, the majority class.
- **HW3: architecture experiments** (summary: `hw3/HW3_experiment_summary.pdf`).
  - *Experiment 1, encoder fine-tuning:* test error 0.292 → 0.223 and policy F1
    0.61 → 0.81. A frozen-encoder control with the same optimizer did not improve,
    so the gain comes from training the encoder.
  - *Experiment 2, cue-preserving pooling with a learned gate:* no variant
    differed from FT-all beyond seed noise. The fine-tuned model already reacted
    to "should".
  - So HW3 left the in-domain problem largely solved and the transfer to
    organizational text untested. HW4 adapts the encoder to that text and builds
    the first labelled RFI test.

## 8. Limitations

- **One coder.** There is no inter-coder agreement, and only model errors were
  re-read (hence the sensitivity analysis).
- **47 demands give wide intervals.** The TAPT gain on the RFI is a consistent
  direction, not a confirmed effect.
- **The sentence-level gold validates the classifier, not the map.** The 150 coded
  sentences cover 102 documents, most with one sentence, so per-document error
  cannot be estimated.
- **TAPT was run once**, with one schedule; which part of it matters is untested.
- **Rings were checked on 2 of 6 actions.**
- **Unit mismatch:** CDCP is cut into clause-level propositions, the RFI into
  `pysbd` sentences. PDF extraction leaves footnote markers in paragraph text,
  and three submissions have no text.

## 9. Data, libraries, AI use and licenses

**RFI.** Public records published by
[NITRD](https://www.nitrd.gov/coordination-areas/ai/90-fr-9088-responses/):
10,067 responses, 755 from organizations, 752 with extracted text. Respondent
type comes from the docket. Topic tags from the
[IFP database](https://www.aiactionplan.org) are LLM-generated and are never
fed to a model.

**CDCP.** Park & Cardie (2018), *A Corpus of eRulemaking User Comments for
Measuring Evaluability of Arguments*, LREC. Fetched from
[HITSZ-HLT/GMAM](https://github.com/HITSZ-HLT/GMAM) by `training/fetch_cdcp.py`.
It has no license file, so it is not redistributed here.

**Action Plan.** *America's AI Action Plan* (July 2025), pp. 6–7, "Empower
American Workers in the Age of AI": action texts in `hw4/actions/worker_actions.json`.

**Libraries.** React 19, Vite 8 (no UI, chart or state library) · FastAPI,
Uvicorn, Pydantic, SQLite · PyTorch, Hugging Face Transformers,
sentence-transformers
([all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2),
Apache-2.0), pysbd · scikit-learn (TF-IDF benchmark, t-SNE), NumPy, Matplotlib ·
`pdftotext`.

**AI use.** This project was built with Claude (Anthropic): design discussions
on claude.ai, and code written by Claude Code under my direction. Claude also
drafted this README, which I reviewed. I chose the research question, the
training data, the unit of analysis, the experiments and their decision rules,
and the final model by the rules fixed beforehand. I wrote the codebook and
hand-coded all gold labels myself, blind to model output. Commits made with AI
help carry a `Co-Authored-By: Claude` line. The HW4 report describes the AI use
in detail.

**Borrowed code.** None copied from other projects. Libraries are used through
their public APIs. TAPT follows the method of Gururangan et al. (2020); the
implementation is in `training/tapt.py`.

**Licenses.** Code: MIT (`LICENSE`) · Data: CC BY 4.0 (`LICENSE-DATA.md`) ·
Citation: `CITATION.cff` · CDCP and MiniLM keep their own terms.
