"""RobustQA model.

Wraps a single DistilBERT encoder (the only pretrained transformer allowed
per the honor code, Sec 8.1) with:
  * a standard QA span-extraction head (Sec 4.2, the baseline)
  * an optional MLM head for Task-Adaptive Fine-Tuning / TAPT (Sec 5.2)
  * an optional gradient-reversal-layer (GRL) domain discriminator for
    Domain Adversarial Training (Sec 5.4)

Both adaptation heads are opt-in via args.tapt / args.domain_adv so the
default configuration is exactly the baseline described in Sec 4.
"""
import torch
import torch.nn as nn
from torch.autograd import Function
from transformers import DistilBertModel, DistilBertConfig


class GradientReversal(Function):
    """Standard gradient reversal layer (Ganin & Lempitsky, 2015), used to
    implement the adversarial min-max game in Sec 5.4: the discriminator is
    trained normally, but gradients flowing back into the encoder are negated
    (scaled by -lambda), so the encoder is pushed to produce domain-invariant
    features while the discriminator tries to identify the domain.
    """

    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None


def grad_reverse(x, lambd=1.0):
    return GradientReversal.apply(x, lambd)


class RobustQAModel(nn.Module):
    def __init__(self, model_name="distilbert-base-uncased", num_domains=3,
                 use_tapt=False, use_domain_adv=False, domain_adv_lambda=0.1):
        super().__init__()
        self.encoder = DistilBertModel.from_pretrained(model_name)
        hidden_size = self.encoder.config.hidden_size

        # --- baseline QA head (Sec 4.2) ---
        self.qa_outputs = nn.Linear(hidden_size, 2)  # start logit, end logit

        # --- TAPT: MLM head (Sec 5.2) ---
        self.use_tapt = use_tapt
        if use_tapt:
            self.mlm_head = nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.GELU(),
                nn.LayerNorm(hidden_size),
            )
            self.mlm_decoder = nn.Linear(hidden_size, self.encoder.config.vocab_size)
            self.mlm_decoder.weight = self.encoder.embeddings.word_embeddings.weight

        # --- Domain-adversarial discriminator (Sec 5.4) ---
        self.use_domain_adv = use_domain_adv
        self.domain_adv_lambda = domain_adv_lambda
        if use_domain_adv:
            self.domain_discriminator = nn.Sequential(
                nn.Linear(hidden_size, hidden_size // 2),
                nn.ReLU(),
                nn.Linear(hidden_size // 2, num_domains),
            )

    def forward(self, input_ids, attention_mask, mlm_input_ids=None,
                mlm_labels=None, domain_labels=None):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        sequence_output = outputs.last_hidden_state  # (B, T, H)

        logits = self.qa_outputs(sequence_output)  # (B, T, 2)
        start_logits, end_logits = logits.split(1, dim=-1)
        start_logits = start_logits.squeeze(-1)
        end_logits = end_logits.squeeze(-1)

        result = {"start_logits": start_logits, "end_logits": end_logits}

        # TAPT auxiliary pass: re-encode a separately-masked view of the input
        if self.use_tapt and mlm_input_ids is not None:
            mlm_hidden = self.encoder(input_ids=mlm_input_ids,
                                       attention_mask=attention_mask).last_hidden_state
            mlm_hidden = self.mlm_head(mlm_hidden)
            mlm_logits = self.mlm_decoder(mlm_hidden)
            result["mlm_logits"] = mlm_logits

        # Domain-adversarial branch on the [CLS] representation
        if self.use_domain_adv:
            cls_repr = sequence_output[:, 0, :]
            reversed_repr = grad_reverse(cls_repr, self.domain_adv_lambda)
            result["domain_logits"] = self.domain_discriminator(reversed_repr)

        return result


def qa_loss(start_logits, end_logits, start_positions, end_positions):
    loss_fct = nn.CrossEntropyLoss()
    start_loss = loss_fct(start_logits, start_positions)
    end_loss = loss_fct(end_logits, end_positions)
    return (start_loss + end_loss) / 2.0


def mlm_loss(mlm_logits, mlm_labels, ignore_index=-100):
    loss_fct = nn.CrossEntropyLoss(ignore_index=ignore_index)
    return loss_fct(mlm_logits.view(-1, mlm_logits.size(-1)), mlm_labels.view(-1))


def domain_loss(domain_logits, domain_labels):
    loss_fct = nn.CrossEntropyLoss()
    return loss_fct(domain_logits, domain_labels)


def mask_tokens_for_mlm(input_ids, tokenizer, mlm_prob=0.15):
    """Standard BERT-style MLM masking (80% [MASK], 10% random, 10% keep),
    used by the TAPT auxiliary loss (Sec 5.2). Returns (masked_input_ids, labels).
    """
    labels = input_ids.clone()
    probability_matrix = torch.full(labels.shape, mlm_prob)

    special_tokens_mask = [
        tokenizer.get_special_tokens_mask(val, already_has_special_tokens=True)
        for val in labels.tolist()
    ]
    special_tokens_mask = torch.tensor(special_tokens_mask, dtype=torch.bool)
    probability_matrix.masked_fill_(special_tokens_mask, value=0.0)

    masked_indices = torch.bernoulli(probability_matrix).bool()
    labels[~masked_indices] = -100  # only compute loss on masked tokens

    # 80% -> [MASK]
    indices_replaced = torch.bernoulli(torch.full(labels.shape, 0.8)).bool() & masked_indices
    input_ids = input_ids.clone()
    input_ids[indices_replaced] = tokenizer.mask_token_id

    # 10% -> random token
    indices_random = (torch.bernoulli(torch.full(labels.shape, 0.5)).bool()
                       & masked_indices & ~indices_replaced)
    random_words = torch.randint(len(tokenizer), labels.shape, dtype=torch.long)
    input_ids[indices_random] = random_words[indices_random]

    # remaining 10% -> unchanged
    return input_ids, labels
