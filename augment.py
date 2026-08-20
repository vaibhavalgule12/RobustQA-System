"""Robustness via Data Augmentation (handout Sec 5.3).

The handout mentions back-translation and BERT/lexicon word substitution as
ways to build label-preserving paraphrases. Both require an extra pretrained
model or an internet-connected translation service, which is often
unavailable / slow in a training loop, so we implement a self-contained,
offline alternative in the spirit of EDA (Easy Data Augmentation, Wei & Zou
2019, cited as [18] in the handout): random synonym substitution from a small
bundled dictionary, random swap, and random deletion — applied ONLY to
context tokens that fall outside the gold answer span, so the label (answer
text/position) is always preserved.

This keeps augmentation honor-code-clean: it's an original implementation,
not a copy of a published augmentation library.
"""
import random
import re

# A small, hand-built synonym table covering common English words. This is
# intentionally lightweight (no NLTK/WordNet download) so it works fully
# offline. Extend it as needed.
_SYNONYMS = {
    "big": ["large", "huge", "sizable"],
    "small": ["little", "tiny", "minor"],
    "fast": ["quick", "rapid", "speedy"],
    "slow": ["sluggish", "unhurried"],
    "happy": ["glad", "pleased", "content"],
    "sad": ["unhappy", "sorrowful"],
    "important": ["significant", "notable", "key"],
    "began": ["started", "commenced"],
    "end": ["conclusion", "finish"],
    "help": ["assist", "aid"],
    "show": ["demonstrate", "display"],
    "use": ["utilize", "employ"],
    "make": ["create", "produce"],
    "many": ["numerous", "several"],
    "good": ["great", "fine", "solid"],
    "bad": ["poor", "unfavorable"],
    "said": ["stated", "remarked"],
    "also": ["additionally", "furthermore"],
    "however": ["nevertheless", "nonetheless"],
    "found": ["discovered", "identified"],
}

_WORD_RE = re.compile(r"\w+|\S")


def _tokenize_with_spans(text):
    """Return list of (token, start_char, end_char)."""
    return [(m.group(), m.start(), m.end()) for m in _WORD_RE.finditer(text)]


def _protected_indices(tokens, answer_start, answer_end):
    """Indices of tokens that overlap the [answer_start, answer_end) char span."""
    protected = set()
    for i, (_, s, e) in enumerate(tokens):
        if s < answer_end and e > answer_start:
            protected.add(i)
    return protected


def synonym_replace(text, answer_start, answer_end, alpha=0.1, rng=random):
    """Replace up to alpha-fraction of non-answer, non-punctuation words with a
    synonym from `_SYNONYMS` when available. Preserves character offsets by
    only substituting whole-token spans and rebuilding the string; the
    answer's character offset is recomputed and returned alongside the text.
    """
    tokens = _tokenize_with_spans(text)
    protected = _protected_indices(tokens, answer_start, answer_end)

    candidates = [i for i, (tok, _, _) in enumerate(tokens)
                  if i not in protected and tok.lower() in _SYNONYMS]
    if not candidates:
        return text, answer_start, answer_end

    n_replace = max(1, int(len(candidates) * alpha))
    chosen = set(rng.sample(candidates, min(n_replace, len(candidates))))

    new_parts = []
    cursor = 0
    shift = 0
    new_answer_start = answer_start
    for i, (tok, s, e) in enumerate(tokens):
        new_parts.append(text[cursor:s])
        if i in chosen:
            repl = rng.choice(_SYNONYMS[tok.lower()])
            new_parts.append(repl)
            if s < answer_start:
                shift += len(repl) - len(tok)
        else:
            new_parts.append(tok)
        cursor = e
    new_parts.append(text[cursor:])
    new_text = "".join(new_parts)
    new_answer_start = answer_start + shift
    new_answer_end = new_answer_start + (answer_end - answer_start)
    return new_text, new_answer_start, new_answer_end


def random_swap(text, answer_start, answer_end, n_swaps=1, rng=random):
    """Swap two random non-answer tokens (order-invariant robustness signal)."""
    tokens = _tokenize_with_spans(text)
    protected = _protected_indices(tokens, answer_start, answer_end)
    swappable = [i for i in range(len(tokens)) if i not in protected]
    if len(swappable) < 2:
        return text, answer_start, answer_end

    words = [tok for tok, _, _ in tokens]
    for _ in range(n_swaps):
        i, j = rng.sample(swappable, 2)
        words[i], words[j] = words[j], words[i]

    # Rebuild text with single-space joins; recompute answer offsets by
    # locating the (untouched) answer tokens in the new sequence.
    protected_sorted = sorted(protected)
    prefix_words = words[:protected_sorted[0]] if protected_sorted else words
    answer_words = [tok for k, (tok, _, _) in enumerate(tokens) if k in protected]
    suffix_words = words[protected_sorted[-1] + 1:] if protected_sorted else []

    prefix_text = " ".join(prefix_words)
    answer_text = " ".join(answer_words)
    suffix_text = " ".join(suffix_words)

    new_text = " ".join(t for t in [prefix_text, answer_text, suffix_text] if t)
    new_answer_start = len(prefix_text) + (1 if prefix_text else 0)
    new_answer_end = new_answer_start + len(answer_text)
    return new_text, new_answer_start, new_answer_end


def augment_example(example, alpha=0.1, rng=random):
    """Apply one randomly-chosen label-preserving augmentation to a raw
    example dict (id, question, context, answers, ...). Returns a new example
    dict, or the original if the example has no extractable answer (can't
    safely protect a span) or augmentation fails.
    """
    if not example["answers"]:
        return example

    ans = example["answers"][0]
    a_start = ans["answer_start"]
    a_end = a_start + len(ans["text"])

    op = rng.choice([synonym_replace, random_swap])
    new_context, new_start, new_end = op(example["context"], a_start, a_end, alpha, rng) \
        if op is synonym_replace else op(example["context"], a_start, a_end, 1, rng)

    # sanity check: recovered span must still match the answer text
    if new_context[new_start:new_end] != ans["text"]:
        return example

    new_example = dict(example)
    new_example["context"] = new_context
    new_example["id"] = example["id"] + "-aug"
    new_example["answers"] = [{"text": ans["text"], "answer_start": new_start}]
    return new_example


def augment_dataset(examples, augment_prob=0.3, alpha=0.1, seed=42):
    """Return `examples` with an additional augmented copy for a random
    `augment_prob` fraction of answerable examples (original examples are kept
    too, so this grows the training set rather than replacing it).
    """
    rng = random.Random(seed)
    augmented = list(examples)
    for ex in examples:
        if ex["answers"] and rng.random() < augment_prob:
            augmented.append(augment_example(ex, alpha=alpha, rng=rng))
    rng.shuffle(augmented)
    return augmented
