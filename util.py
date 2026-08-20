"""Utility functions and classes for RobustQA.

Implements:
  * MRQA/SQuAD-style JSON loading
  * the (384, stride 128) chunking procedure described in Sec 4.1 of the handout
  * official-style EM / F1 metrics (Sec 1.2)
  * a torch Dataset/collate pair used by train.py
  * Kaggle-style submission CSV writing (Sec 6.1)
"""
import os
import re
import csv
import json
import string
import logging
import collections

import numpy as np
import torch
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_dataset_dir(data_dir):
    """Load every JSON file in `data_dir` (SQuAD-format) into one flat list of
    dicts with keys: id, question, context, answers (list of {text, answer_start}).
    `answers` is empty for test-time files that have no gold answers.
    """
    examples = []
    if not os.path.isdir(data_dir):
        logger.warning("Data directory not found: %s (skipping)", data_dir)
        return examples

    for fname in sorted(os.listdir(data_dir)):
        if not fname.endswith(".json"):
            continue
        fpath = os.path.join(data_dir, fname)
        with open(fpath, "r", encoding="utf-8") as f:
            raw = json.load(f)
        dataset_name = os.path.splitext(fname)[0]
        for article in raw["data"]:
            for para in article["paragraphs"]:
                context = para["context"]
                for qa in para["qas"]:
                    answers = qa.get("answers", [])
                    examples.append({
                        "id": qa["id"],
                        "question": qa["question"].strip(),
                        "context": context,
                        "answers": [{"text": a["text"], "answer_start": a["answer_start"]}
                                    for a in answers],
                        "dataset": dataset_name,
                        "is_impossible": qa.get("is_impossible", len(answers) == 0),
                    })
        logger.info("Loaded %d examples from %s", len(raw["data"]), fpath)
    return examples


def load_multiple_dirs(dirs):
    all_examples = []
    for d in dirs:
        all_examples.extend(load_dataset_dir(d))
    return all_examples


# ---------------------------------------------------------------------------
# Chunking / featurization (Sec 4.1)
# ---------------------------------------------------------------------------
def featurize(examples, tokenizer, max_seq_len=384, doc_stride=128,
              max_query_len=64, is_train=True):
    """Convert (question, context) pairs into overlapping chunks of size
    `max_seq_len` with stride `doc_stride`, following the [CLS] q [SEP] p [SEP]
    layout described in the handout. Chunks that don't contain the answer are
    labeled (0, 0).
    """
    features = []
    for ex_idx, ex in enumerate(examples):
        question = ex["question"]
        context = ex["context"]

        # gold char span (use the first answer for training, as in the handout)
        gold_start_char, gold_end_char = None, None
        if is_train and ex["answers"]:
            ans = ex["answers"][0]
            gold_start_char = ans["answer_start"]
            gold_end_char = gold_start_char + len(ans["text"])

        tokenized = tokenizer(
            question,
            context,
            max_length=max_seq_len,
            truncation="only_second",
            stride=doc_stride,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding="max_length",
        )

        for chunk_idx in range(len(tokenized["input_ids"])):
            offsets = tokenized["offset_mapping"][chunk_idx]
            sequence_ids = tokenized.sequence_ids(chunk_idx)

            # default: unanswerable in this chunk
            start_position, end_position = 0, 0

            if is_train and gold_start_char is not None:
                # find the token span of the context in this chunk
                ctx_start_tok = 0
                while sequence_ids[ctx_start_tok] != 1:
                    ctx_start_tok += 1
                ctx_end_tok = len(sequence_ids) - 1
                while sequence_ids[ctx_end_tok] != 1:
                    ctx_end_tok -= 1

                if not (offsets[ctx_start_tok][0] <= gold_start_char and
                        offsets[ctx_end_tok][1] >= gold_end_char):
                    # answer not (fully) inside this chunk -> (0,0)
                    start_position, end_position = 0, 0
                else:
                    tok_idx = ctx_start_tok
                    while tok_idx <= ctx_end_tok and offsets[tok_idx][0] <= gold_start_char:
                        tok_idx += 1
                    start_position = tok_idx - 1

                    tok_idx = ctx_end_tok
                    while tok_idx >= ctx_start_tok and offsets[tok_idx][1] >= gold_end_char:
                        tok_idx -= 1
                    end_position = tok_idx + 1

            features.append({
                "example_idx": ex_idx,
                "qas_id": ex["id"],
                "input_ids": tokenized["input_ids"][chunk_idx],
                "attention_mask": tokenized["attention_mask"][chunk_idx],
                "offset_mapping": [o if sequence_ids[i] == 1 else None
                                    for i, o in enumerate(offsets)],
                "start_position": start_position,
                "end_position": end_position,
                "dataset": ex.get("dataset", "unknown"),
            })
    return features


class QADataset(Dataset):
    def __init__(self, features):
        self.features = features

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        f = self.features[idx]
        return {
            "input_ids": torch.tensor(f["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(f["attention_mask"], dtype=torch.long),
            "start_position": torch.tensor(f["start_position"], dtype=torch.long),
            "end_position": torch.tensor(f["end_position"], dtype=torch.long),
            "domain": f.get("dataset", "unknown"),
            "idx": idx,
        }


def collate_fn(batch):
    out = {
        "input_ids": torch.stack([b["input_ids"] for b in batch]),
        "attention_mask": torch.stack([b["attention_mask"] for b in batch]),
        "start_position": torch.stack([b["start_position"] for b in batch]),
        "end_position": torch.stack([b["end_position"] for b in batch]),
        "domain": [b["domain"] for b in batch],
        "idx": [b["idx"] for b in batch],
    }
    return out


# ---------------------------------------------------------------------------
# Inference: best (start, end) span subject to i <= j, j - i + 1 <= Lmax
# ---------------------------------------------------------------------------
def get_best_span(start_logits, end_logits, offset_mapping, context, max_ans_len=15,
                   n_best=20):
    start_indices = np.argsort(start_logits)[::-1][:n_best]
    end_indices = np.argsort(end_logits)[::-1][:n_best]

    best_score, best_text = -1e9, ""
    for i in start_indices:
        for j in end_indices:
            if offset_mapping[i] is None or offset_mapping[j] is None:
                continue
            if j < i or (j - i + 1) > max_ans_len:
                continue
            score = start_logits[i] + end_logits[j]
            if score > best_score:
                start_char = offset_mapping[i][0]
                end_char = offset_mapping[j][1]
                best_score = score
                best_text = context[start_char:end_char]
    return best_text, best_score


# ---------------------------------------------------------------------------
# EM / F1 (official SQuAD-style, Sec 1.2)
# ---------------------------------------------------------------------------
def normalize_answer(s):
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def compute_em(prediction, gold):
    return int(normalize_answer(prediction) == normalize_answer(gold))


def compute_f1(prediction, gold):
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(gold).split()
    common = collections.Counter(pred_tokens) & collections.Counter(gold_tokens)
    num_same = sum(common.values())
    if len(pred_tokens) == 0 or len(gold_tokens) == 0:
        return int(pred_tokens == gold_tokens)
    if num_same == 0:
        return 0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def metric_max_over_ground_truths(metric_fn, prediction, ground_truths):
    if not ground_truths:
        # unanswerable: correct iff prediction is empty
        return metric_fn(prediction, "")
    return max(metric_fn(prediction, gt) for gt in ground_truths)


def eval_dicts(examples, preds):
    """examples: list of raw examples (with 'id' and 'answers')
    preds: dict id -> predicted text
    Returns {'EM': ..., 'F1': ...} averaged over examples.
    """
    em_total, f1_total = 0.0, 0.0
    for ex in examples:
        pred = preds.get(ex["id"], "")
        gold_texts = [a["text"] for a in ex["answers"]]
        em_total += metric_max_over_ground_truths(compute_em, pred, gold_texts)
        f1_total += metric_max_over_ground_truths(compute_f1, pred, gold_texts)
    n = max(len(examples), 1)
    return {"EM": 100.0 * em_total / n, "F1": 100.0 * f1_total / n}


# ---------------------------------------------------------------------------
# Kaggle-style submission file (Sec 6.1)
# ---------------------------------------------------------------------------
def write_submission(preds, out_path):
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Id", "Predicted"])
        for qid, pred in preds.items():
            writer.writerow([qid, pred])
    logger.info("Wrote submission file with %d predictions to %s", len(preds), out_path)
