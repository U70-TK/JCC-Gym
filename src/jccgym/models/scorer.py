"""Board scorers: ModernBERT (the default) and a small pooled-embedding baseline."""

from __future__ import annotations

import torch
from torch import nn

from jccgym.models.base import register_scorer
from jccgym.models.policy import layer_types
from jccgym.tokens import BOS, CLS, EOS, PAD, SEP

DEFAULT_TARGETS = ("win", "own_left", "enemy_left", "duration")


@register_scorer("modernbert")
def modernbert_scorer(vocab, hidden_size: int = 384, num_hidden_layers: int = 10, num_attention_heads: int = 6, intermediate_size: int = 576,
                      global_attn_every_n_layers: int = 3, local_attention: int = 128, classifier_pooling: str = "cls", attention_dropout: float = 0.0,
                      embedding_dropout: float = 0.0, mlp_dropout: float = 0.0, classifier_dropout: float = 0.0, targets=DEFAULT_TARGETS):  # fmt: skip
    """``ModernBertForSequenceClassification`` over game tokens, one output per target.

    Returned as the Transformers model itself, so ``Trainer``, ``save_pretrained`` and serving
    engines work on it directly. ``multi_label_classification`` gives a sigmoid per output and a
    binary cross-entropy that accepts the soft labels (win share over several fights).
    """
    from transformers import ModernBertConfig, ModernBertForSequenceClassification

    targets = list(targets)
    config = ModernBertConfig(
        vocab_size=vocab.size, hidden_size=hidden_size, num_hidden_layers=num_hidden_layers, num_attention_heads=num_attention_heads,
        intermediate_size=intermediate_size, max_position_embeddings=vocab.cfg.duel_max_len, local_attention=local_attention,
        layer_types=layer_types(num_hidden_layers, global_attn_every_n_layers), classifier_pooling=classifier_pooling,
        attention_dropout=attention_dropout, embedding_dropout=embedding_dropout, mlp_dropout=mlp_dropout, classifier_dropout=classifier_dropout,
        num_labels=len(targets), problem_type="multi_label_classification", id2label=dict(enumerate(targets)), label2id={t: i for i, t in enumerate(targets)},
        pad_token_id=PAD, bos_token_id=BOS, eos_token_id=EOS, cls_token_id=CLS, sep_token_id=SEP,
    )  # fmt: skip
    return ModernBertForSequenceClassification(config)


class BagScorer(nn.Module):
    """Mean of the token embeddings through an MLP; a baseline and an interface example."""

    def __init__(self, vocab, hidden_size: int = 256, layers: int = 2, targets=DEFAULT_TARGETS):
        super().__init__()
        self.embed = nn.Embedding(vocab.size, hidden_size, padding_idx=PAD)
        blocks = []
        for _ in range(layers):
            blocks += [nn.Linear(hidden_size, hidden_size), nn.GELU()]
        self.mlp = nn.Sequential(*blocks, nn.Linear(hidden_size, len(list(targets))))

    def forward(self, input_ids, attention_mask=None, labels=None, **_):
        m = (input_ids != PAD if attention_mask is None else attention_mask.bool()).unsqueeze(-1).to(self.embed.weight.dtype)
        logits = self.mlp((self.embed(input_ids) * m).sum(1) / m.sum(1).clamp(min=1.0))
        out = {"logits": logits}
        if labels is not None:
            out["loss"] = nn.functional.binary_cross_entropy_with_logits(logits, labels.to(logits.dtype))
        return out


@register_scorer("bag")
def _bag(vocab, **cfg):
    return BagScorer(vocab, **cfg)


@torch.no_grad()
def score(model: nn.Module, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Probabilities ``[B, len(targets)]`` (win share, units left on each side, relative duration)."""
    out = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = out["logits"] if isinstance(out, dict) else out.logits
    return torch.sigmoid(logits.float())
