"""Command-line arguments for train.py.

Mirrors the interface described in the CS224N RobustQA handout: baseline
training/eval, plus flags for the three adaptation methods implemented in
this codebase (data augmentation, TAPT, domain-adversarial training).
"""
import argparse


def get_train_test_args():
    parser = argparse.ArgumentParser("Train/eval a RobustQA system.")

    # ---- run bookkeeping -------------------------------------------------
    parser.add_argument("--run-name", type=str, default="baseline",
                         help="Name for this run; logs/checkpoints go to save/<run-name>-NN")
    parser.add_argument("--save-dir", type=str, default=None,
                         help="Existing save dir to load a checkpoint from (required for --do-eval)")
    parser.add_argument("--seed", type=int, default=42)

    # ---- data --------------------------------------------------------------
    parser.add_argument("--train-dir", type=str, default="datasets/indomain_train")
    parser.add_argument("--val-dir", type=str, default="datasets/indomain_val")
    parser.add_argument("--oodomain-train-dir", type=str, default="datasets/oodomain_train")
    parser.add_argument("--oodomain-val-dir", type=str, default="datasets/oodomain_val")
    parser.add_argument("--eval-dir", type=str, default="datasets/oodomain_val",
                         help="Directory of JSON files to evaluate on with --do-eval")
    parser.add_argument("--sub-file", type=str, default="submission.csv",
                         help="Where to write the Kaggle-style leaderboard CSV during --do-eval")
    parser.add_argument("--use-oodomain-train", action="store_true",
                         help="Fold the small oodomain_train sets into the training set (few-shot finetuning)")
    parser.add_argument("--create-features", action="store_true",
                         help="Recompute cached tokenized features instead of loading from cache")
    parser.add_argument("--cache-dir", type=str, default="cache")

    # ---- model / chunking ---------------------------------------------------
    parser.add_argument("--model-name", type=str, default="distilbert-base-uncased")
    parser.add_argument("--max-seq-len", type=int, default=384)
    parser.add_argument("--doc-stride", type=int, default=128)
    parser.add_argument("--max-ans-len", type=int, default=15,
                         help="Lmax: max predicted answer length in inference")
    parser.add_argument("--max-query-len", type=int, default=64)

    # ---- optimization --------------------------------------------------------
    parser.add_argument("--do-train", action="store_true")
    parser.add_argument("--do-eval", action="store_true")
    parser.add_argument("--num-epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-every", type=int, default=5000,
                         help="Run validation every N training steps")
    parser.add_argument("--num-visuals", type=int, default=10,
                         help="Number of (question, context, gold, pred) examples logged to the TensorBoard Text tab")
    parser.add_argument("--device", type=str, default=None,
                         help="Force 'cuda' or 'cpu'; default auto-detects")

    # ---- adaptation methods (Section 5 of the handout) ------------------------
    parser.add_argument("--augment", action="store_true",
                         help="Apply EDA-style label-preserving data augmentation (Sec 5.3) to the train set")
    parser.add_argument("--augment-prob", type=float, default=0.3,
                         help="Fraction of training examples to augment")
    parser.add_argument("--augment-alpha", type=float, default=0.1,
                         help="Fraction of words perturbed per augmented example")

    parser.add_argument("--tapt", action="store_true",
                         help="Add a Task-Adaptive-Pretraining MLM auxiliary loss (Sec 5.2)")
    parser.add_argument("--tapt-mlm-prob", type=float, default=0.15)
    parser.add_argument("--tapt-loss-weight", type=float, default=1.0)

    parser.add_argument("--domain-adv", action="store_true",
                         help="Add a gradient-reversal domain discriminator (Sec 5.4)")
    parser.add_argument("--domain-adv-lambda", type=float, default=0.1,
                         help="Weight / GRL strength for the domain-adversarial loss")

    args = parser.parse_args()
    return args
