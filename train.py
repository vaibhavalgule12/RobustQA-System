"""Top-level entrypoint for training as well as performing inference.

Usage (mirrors the handout, Sec 4.3 / Sec 6.2):

    # baseline
    python train.py --do-train --run-name baseline

    # baseline + all three adaptation methods
    python train.py --do-train --run-name full --augment --tapt --domain-adv --use-oodomain-train

    # generate a leaderboard submission
    python train.py --do-eval --eval-dir datasets/oodomain_test \
        --sub-file test_submission.csv --save-dir save/baseline-01
"""
import os
import json
import random
import logging
import pickle

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from transformers import DistilBertTokenizerFast, get_linear_schedule_with_warmup
from tqdm import tqdm

from args import get_train_test_args
import util
from augment import augment_dataset
from model import (RobustQAModel, qa_loss, mlm_loss, domain_loss,
                    mask_tokens_for_mlm)

logging.basicConfig(level=logging.INFO,
                     format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_save_dir(base_dir, run_name):
    os.makedirs(base_dir, exist_ok=True)
    n = 1
    while True:
        save_dir = os.path.join(base_dir, f"{run_name}-{n:02d}")
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
            return save_dir
        n += 1


# ---------------------------------------------------------------------------
# Feature caching (Sec 4.1: "An easy to miss bug is changing the preprocessing
# functions and failing to recompute cached features.")
# ---------------------------------------------------------------------------
def get_cached_features(cache_path, examples, tokenizer, args, is_train):
    if os.path.exists(cache_path) and not args.create_features:
        logger.info("Loading cached features from %s", cache_path)
        with open(cache_path, "rb") as f:
            return pickle.load(f)
    logger.info("Featurizing %d examples -> %s", len(examples), cache_path)
    features = util.featurize(examples, tokenizer, args.max_seq_len,
                               args.doc_stride, args.max_query_len, is_train=is_train)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump(features, f)
    return features


def build_domain_vocab(examples):
    domains = sorted({ex.get("dataset", "unknown") for ex in examples})
    return {d: i for i, d in enumerate(domains)}


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train(args, model, tokenizer, device, save_dir):
    train_examples = util.load_multiple_dirs([args.train_dir])
    if args.use_oodomain_train:
        train_examples += util.load_multiple_dirs([args.oodomain_train_dir])

    if args.augment:
        logger.info("Applying data augmentation (Sec 5.3) ...")
        train_examples = augment_dataset(train_examples,
                                          augment_prob=args.augment_prob,
                                          alpha=args.augment_alpha,
                                          seed=args.seed)
        logger.info("Train set size after augmentation: %d", len(train_examples))

    domain_vocab = build_domain_vocab(train_examples)
    with open(os.path.join(save_dir, "domain_vocab.json"), "w") as f:
        json.dump(domain_vocab, f)

    val_examples = util.load_multiple_dirs([args.val_dir, args.oodomain_val_dir])

    train_cache = os.path.join(args.cache_dir, f"train_{len(train_examples)}.pkl")
    val_cache = os.path.join(args.cache_dir, f"val_{len(val_examples)}.pkl")
    train_features = get_cached_features(train_cache, train_examples, tokenizer, args, True)
    val_features = get_cached_features(val_cache, val_examples, tokenizer, args, True)

    train_loader = DataLoader(util.QADataset(train_features), batch_size=args.batch_size,
                               shuffle=True, collate_fn=util.collate_fn)

    total_steps = len(train_loader) * args.num_epochs
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(args.warmup_ratio * total_steps),
        num_training_steps=total_steps)

    writer = SummaryWriter(save_dir)
    log_path = os.path.join(save_dir, "log_train.txt")
    with open(log_path, "w") as f:
        f.write(json.dumps(vars(args), indent=2, default=str))
        f.write("\n")

    best_f1, global_step = -1.0, 0
    model.train()
    for epoch in range(args.num_epochs):
        pbar = tqdm(train_loader, desc=f"epoch={epoch + 1}")
        for batch in pbar:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            start_positions = batch["start_position"].to(device)
            end_positions = batch["end_position"].to(device)

            mlm_input_ids, mlm_labels = None, None
            if args.tapt:
                mlm_input_ids, mlm_labels = mask_tokens_for_mlm(
                    input_ids.cpu(), tokenizer, args.tapt_mlm_prob)
                mlm_input_ids, mlm_labels = mlm_input_ids.to(device), mlm_labels.to(device)

            domain_labels = None
            if args.domain_adv:
                domain_labels = torch.tensor(
                    [domain_vocab.get(d, 0) for d in batch["domain"]],
                    dtype=torch.long, device=device)

            outputs = model(input_ids, attention_mask,
                             mlm_input_ids=mlm_input_ids, mlm_labels=mlm_labels,
                             domain_labels=domain_labels)

            loss = qa_loss(outputs["start_logits"], outputs["end_logits"],
                            start_positions, end_positions)
            nll = loss.item()

            if args.tapt and "mlm_logits" in outputs:
                loss = loss + args.tapt_loss_weight * mlm_loss(outputs["mlm_logits"], mlm_labels)
            if args.domain_adv and "domain_logits" in outputs:
                loss = loss + domain_loss(outputs["domain_logits"], domain_labels)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            scheduler.step()

            global_step += 1
            pbar.set_postfix(NLL=f"{nll:.2f}", epoch=epoch + 1)
            writer.add_scalar("train/NLL", nll, global_step)

            if global_step % args.eval_every == 0:
                metrics = evaluate(args, model, tokenizer, device, val_examples,
                                    val_features, split="val")
                writer.add_scalar("val/EM", metrics["EM"], global_step)
                writer.add_scalar("val/F1", metrics["F1"], global_step)
                logger.info("step %d val EM=%.2f F1=%.2f", global_step,
                            metrics["EM"], metrics["F1"])
                if metrics["F1"] > best_f1:
                    best_f1 = metrics["F1"]
                    save_checkpoint(model, tokenizer, save_dir, domain_vocab, args)
                model.train()

    # final eval + checkpoint if we never hit eval_every
    metrics = evaluate(args, model, tokenizer, device, val_examples, val_features, split="val")
    if metrics["F1"] > best_f1:
        save_checkpoint(model, tokenizer, save_dir, domain_vocab, args)
    writer.close()
    return best_f1


def save_checkpoint(model, tokenizer, save_dir, domain_vocab, args):
    ckpt_dir = os.path.join(save_dir, "checkpoint")
    os.makedirs(ckpt_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(ckpt_dir, "model.pt"))
    tokenizer.save_pretrained(ckpt_dir)
    with open(os.path.join(ckpt_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, default=str)
    logger.info("Saved best checkpoint to %s", ckpt_dir)


# ---------------------------------------------------------------------------
# Evaluation / inference (Sec 4.2 "Inference Details" + Sec 6 submission)
# ---------------------------------------------------------------------------
def evaluate(args, model, tokenizer, device, examples, features, split="val"):
    model.eval()
    loader = DataLoader(util.QADataset(features), batch_size=args.eval_batch_size,
                         shuffle=False, collate_fn=util.collate_fn)

    example_by_id = {ex["id"]: ex for ex in examples}
    # example_idx -> best (score, text)
    best_per_example = {}

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            outputs = model(input_ids, attention_mask)
            start_logits = outputs["start_logits"].cpu().numpy()
            end_logits = outputs["end_logits"].cpu().numpy()

            for i, feat_idx in enumerate(batch["idx"]):
                feat = features[feat_idx]
                ex = examples[feat["example_idx"]]
                text, score = util.get_best_span(
                    start_logits[i], end_logits[i], feat["offset_mapping"],
                    ex["context"], max_ans_len=args.max_ans_len)
                qid = feat["qas_id"]
                if qid not in best_per_example or score > best_per_example[qid][0]:
                    best_per_example[qid] = (score, text)

    preds = {qid: text for qid, (score, text) in best_per_example.items()}
    if split == "val":
        return util.eval_dicts(examples, preds)
    return preds


def load_model_for_eval(args, device):
    ckpt_dir = os.path.join(args.save_dir, "checkpoint")
    with open(os.path.join(ckpt_dir, "config.json")) as f:
        train_args = json.load(f)
    domain_vocab_path = os.path.join(args.save_dir, "domain_vocab.json")
    num_domains = 3
    if os.path.exists(domain_vocab_path):
        with open(domain_vocab_path) as f:
            num_domains = max(len(json.load(f)), 1)

    tokenizer = DistilBertTokenizerFast.from_pretrained(ckpt_dir)
    model = RobustQAModel(model_name=train_args.get("model_name", args.model_name),
                           num_domains=num_domains,
                           use_tapt=False,  # MLM head not needed at inference time
                           use_domain_adv=False)
    state_dict = torch.load(os.path.join(ckpt_dir, "model.pt"), map_location=device)
    # tapt/domain_adv params (if any) are simply ignored via strict=False
    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    return model, tokenizer


def main():
    args = get_train_test_args()
    set_seed(args.seed)
    device = torch.device(args.device if args.device else
                           ("cuda" if torch.cuda.is_available() else "cpu"))
    logger.info("Using device: %s", device)

    if args.do_train:
        tokenizer = DistilBertTokenizerFast.from_pretrained(args.model_name)
        domain_vocab_guess = 3  # squad / newsqa / nat_questions
        model = RobustQAModel(model_name=args.model_name,
                               num_domains=domain_vocab_guess,
                               use_tapt=args.tapt,
                               use_domain_adv=args.domain_adv,
                               domain_adv_lambda=args.domain_adv_lambda).to(device)
        save_dir = get_save_dir("save", args.run_name)
        logger.info("Results will be saved to %s", save_dir)
        train(args, model, tokenizer, device, save_dir)

    if args.do_eval:
        assert args.save_dir, "--save-dir is required for --do-eval"
        model, tokenizer = load_model_for_eval(args, device)
        examples = util.load_multiple_dirs([args.eval_dir])
        cache_path = os.path.join(args.cache_dir, f"eval_{os.path.basename(args.eval_dir)}.pkl")
        # test sets have no gold answers -> is_train=False (no label computation)
        features = get_cached_features(cache_path, examples, tokenizer, args, is_train=False)
        preds = evaluate(args, model, tokenizer, device, examples, features, split="test")
        util.write_submission(preds, args.sub_file)


if __name__ == "__main__":
    main()
