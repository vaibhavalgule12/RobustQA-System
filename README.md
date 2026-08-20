
---
# RobustQA System

A DistilBERT-based extractive QA baseline
(Sec 4), plus three of the adaptation methods from Sec 5 —

| Method | Handout section | File |
|---|---|---|
| Robustness via Data Augmentation | 5.3 | `augment.py` |
| Task Adaptive Fine-Tuning (TAPT) | 5.2 | `model.py` (`use_tapt`) |
| Domain Adversarial Training | 5.4 | `model.py` (`use_domain_adv`) |

DistilBERT is the only pretrained transformer used.

## Repository layout

```
robustqa/
├── args.py            # CLI flags (Section-referenced below)
├── util.py             # data loading, (384, stride-128) chunking, EM/F1, submission CSV
├── augment.py          # Sec 5.3: label-preserving synonym/swap augmentation
├── model.py             # DistilBERT + QA head + optional TAPT/domain-adversarial heads
├── train.py            # entrypoint: --do-train / --do-eval
├── environment.yml     # conda spec (Sec 2.2)
├── requirements.txt    # pip-only alternative
├── datasets/           # tiny SAMPLE data (see note below) matching the real folder layout
│   ├── indomain_train/{squad,newsqa,nat_questions}.json
│   ├── indomain_val/{squad,newsqa,nat_questions}.json
│   ├── oodomain_train/{race,duorc,relation_extraction}.json
│   ├── oodomain_val/{race,duorc,relation_extraction}.json
│   └── oodomain_test/{race,duorc,relation_extraction}.json
└── cache/               # tokenized feature cache (auto-created)
```
## 0. Before you start

- This codebase implements the **baseline** exactly as specified in Sec 4,
  plus three opt-in adaptation methods from Sec 5.

---

## 1. Environment setup (handout Sec 2.2)

1. Install Miniconda/Anaconda on whichever machine you're using.
2. From the project root:
   ```bash
   conda env create -f environment.yml
   source activate robustqa
   ```
   (If you'd rather use plain pip/venv: `pip install -r requirements.txt`.)
3. Develop and debug on a CPU machine first — the baseline model is small
   enough to run a few training steps on CPU in seconds, which is enough to
   catch bugs before you spend Azure credits.

---

## 2. Get the real data onto your machine

1. Download `datasets_50k.tar.gz` from the link in the course-provided
   README.
2. `tar -xvzf datasets_50k.tar.gz` and copy its contents into `datasets/`,
   **overwriting** the placeholder files this repo ships:
   ```
   datasets/indomain_train/{squad,newsqa,nat_questions}.json
   datasets/indomain_val/{squad,newsqa,nat_questions}.json
   datasets/oodomain_train/{race,relation_extraction,duorc}.json
   datasets/oodomain_val/{race,relation_extraction,duorc}.json
   datasets/oodomain_test/{race,relation_extraction,duorc}.json
   ```
3. Delete any stale cached features so the real data gets re-tokenized:
   ```bash
   rm -rf cache/
   ```
   (Sec 4.1's warning applies here too: if you ever change `util.featurize`,
   also clear `cache/` or pass `--create-features`.)

---

## 3. Sanity-check the pipeline (fast, CPU, sample data)

Run this **before** training — it exercises loading, chunking,
training, checkpointing, evaluation, and submission-writing end-to-end on
the bundled sample data in under a minute:

```bash
python train.py --do-train --run-name smoke_test --num-epochs 1 \
  --batch-size 2 --eval-batch-size 2 --eval-every 1
```

If this finishes without errors and prints an `EM`/`F1` line, the codebase
is wired correctly and you're ready to move to real data and a GPU.

---



### 4.Training progress (Sec 4.4 / 4.5)

```bash
tensorboard --logdir save --port 5678
```
- Local machine: open `http://localhost:5678/`.
- `train/NLL` is logged every step; `val/EM` and `val/F1` are logged every
  `--eval-every` steps (default 5000 — lower this for the small sample data,
  as in step 3).
- This codebase logs scalar curves; for the qualitative "Text tab" style
  inspection described in Sec 4.5, use the printed `EM`/`F1` from
  `train.py`'s logger together with `evaluate()` in `train.py`, which you
  can call from a notebook to print individual `(question, context, gold,
  prediction)` tuples for error analysis.

---

## 5. Explore adaptation methods (handout Sec 5)

Each method is an independent flag; combine as you like. All are implemented
from scratch (not copied from a paper's public repo), per the honor code.

| Flag | What it does | Handout section |
|---|---|---|
| `--augment [--augment-prob P] [--augment-alpha A]` | Adds label-preserving synonym/word-swap paraphrases to a `P` fraction of answerable training examples | 5.3 |
| `--tapt [--tapt-mlm-prob M] [--tapt-loss-weight W]` | Adds an auxiliary masked-language-modeling loss (weight `W`) alongside the QA loss | 5.2 |
| `--domain-adv [--domain-adv-lambda L]` | Adds a gradient-reversal-layer domain discriminator on the `[CLS]` representation, pushing the encoder toward domain-invariant features | 5.4 |
| `--use-oodomain-train` | Folds the small `oodomain_train` sets into the training set for few-shot finetuning | 3.1 / 5.5 |

Examples:
```bash
# just data augmentation
python train.py --do-train --run-name augmented --augment

# TAPT + few-shot finetuning on oodomain_train
python train.py --do-train --run-name tapt --tapt --use-oodomain-train

# everything at once
python train.py --do-train --run-name full --augment --tapt --domain-adv --use-oodomain-train
```

`model.py` and `train.py` are structured so you can add a fourth head/loss
the same way TAPT and domain-adversarial training were added, if you want to
pursue one of these for extra originality credit (Sec 1.3, Sec 7).

For the "Few Sample Finetuning" direction (Sec 5.5), sweep `--lr`,
`--num-epochs`, and consider freezing early DistilBERT layers (you'd add a
`--freeze-layers N` flag that sets `requires_grad = False` on
`model.encoder.transformer.layer[:N]`) — a good, low-effort robustness
experiment to report on.

**Recommended workflow:** train one method at a time first, compare
`val/F1` in TensorBoard against the plain baseline, then combine whichever
individually help. Log this comparison — it's exactly the kind of analysis
Sec 7 rewards.

## 6. Error analysis for your report (handout Sec 7)

Useful entry points already in the code:
- `train.evaluate(args, model, tokenizer, device, examples, features, split="val")`
  returns per-corpus `EM`/`F1` if you filter `examples`/`features` by
  `ex["dataset"]` before calling it — e.g. compare in-domain SQuAD F1 vs.
  each oodomain_val set to see which domains the model struggles with.
- Every feature retains its source `dataset` name (`util.featurize`'s
  `"dataset"` field), so you can slice predictions by domain without
  re-running inference.
- Because `util.compute_em` / `compute_f1` are standalone functions, you can
  call them directly on individual predictions to build qualitative examples
  (right-for-wrong-reason cases, near-misses, etc.) for your write-up.

---

