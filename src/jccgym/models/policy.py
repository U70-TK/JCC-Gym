"""Policies: ModernBERT-decoder (the default) and a small pooled-embedding baseline."""

from __future__ import annotations

import torch
from torch import nn

from jccgym.game import actions as A
from jccgym.game.state import ITEM_SLOTS, SLOTS
from jccgym.models.base import Heads, register_policy, trim_left_padding
from jccgym.tokens import BOS, CLS, EOS, PAD, SEP


def layer_types(n_layers: int, global_every: int) -> list[str]:
    """ModernBERT's pattern: full attention every ``global_every``-th layer, sliding windows between."""
    return ["full_attention" if i % max(1, global_every) == 0 else "sliding_attention" for i in range(n_layers)]


class ModernBertDecoderPolicy(nn.Module):
    """``ModernBertDecoderForCausalLM`` over game tokens.

    The game state is the prompt and the next token is the action: the logits of the action tokens
    at the last position are the policy. The language-model head is the model's own (tied to the
    token embeddings), so an action's logit is the match between the state and that action's
    embedding. Value and placement heads read the same last hidden state.

    The prompt also holds the player's memory when ``tokens.memory`` is on: finished rounds and
    earlier shops before the state, this round's own actions (as the same action tokens the
    model outputs) right before the acting position.
    """

    def __init__(self, vocab, n_actions: int, hidden_size: int = 384, num_hidden_layers: int = 10, num_attention_heads: int = 6,
                 intermediate_size: int = 576, global_attn_every_n_layers: int = 3, local_attention: int = 128, attention_dropout: float = 0.0,
                 embedding_dropout: float = 0.0, mlp_dropout: float = 0.0, tie_word_embeddings: bool = True, value_hidden: int = 512,
                 factorised_targets: bool = True):  # fmt: skip
        super().__init__()
        from transformers import ModernBertDecoderConfig, ModernBertDecoderForCausalLM

        self.config = ModernBertDecoderConfig(
            vocab_size=vocab.size, hidden_size=hidden_size, num_hidden_layers=num_hidden_layers, num_attention_heads=num_attention_heads,
            intermediate_size=intermediate_size, max_position_embeddings=vocab.cfg.policy_max_len, local_attention=local_attention,
            layer_types=layer_types(num_hidden_layers, global_attn_every_n_layers), attention_dropout=attention_dropout,
            embedding_dropout=embedding_dropout, mlp_dropout=mlp_dropout, tie_word_embeddings=tie_word_embeddings,
            pad_token_id=PAD, bos_token_id=BOS, eos_token_id=EOS, cls_token_id=CLS, sep_token_id=SEP,
        )  # fmt: skip
        self.lm = ModernBertDecoderForCausalLM(self.config)
        self.hidden_size = hidden_size
        self.heads = Heads(hidden_size, value_hidden)
        self.action_base, self.n_actions = vocab.action_base, n_actions
        # Actions with two targets (move unit s to slot d, put item i on unit s) get a score that
        # is a sum over their targets, read against the slot and item tokens' embeddings. Without
        # it each of the 1,739 pairs is a token of its own and has to be learned one by one.
        self.factorised = bool(factorised_targets) and n_actions == A.N_ACTIONS
        if self.factorised:
            self.pair = nn.ModuleDict({k: nn.Linear(hidden_size, hidden_size, bias=False) for k in ("move_from", "move_to", "equip_item", "equip_to")})
            for layer in self.pair.values():
                nn.init.normal_(layer.weight, std=0.02)

    def trunk(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        input_ids, attention_mask = trim_left_padding(input_ids, attention_mask)
        out = self.lm.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        return out.last_hidden_state[:, -1]

    def action_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        logits = self.lm.decoder(self.lm.lm_head(hidden))
        logits = logits[:, self.action_base : self.action_base + self.n_actions]
        if not self.factorised:
            return logits
        emb = self.lm.get_input_embeddings().weight
        slots = emb[self.action_base + A.SELL : self.action_base + A.SELL + SLOTS].to(hidden.dtype)
        items = emb[self.action_base + A.USE : self.action_base + A.USE + ITEM_SLOTS].to(hidden.dtype)
        move = (self.pair["move_from"](hidden) @ slots.T).unsqueeze(2) + (self.pair["move_to"](hidden) @ slots.T).unsqueeze(1)
        equip = (self.pair["equip_item"](hidden) @ items.T).unsqueeze(2) + (self.pair["equip_to"](hidden) @ slots.T).unsqueeze(1)
        return torch.cat([logits[:, : A.MOVE], logits[:, A.MOVE : A.EQUIP] + move.flatten(1), logits[:, A.EQUIP : A.USE] + equip.flatten(1), logits[:, A.USE :]], dim=1)

    def value(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.heads.value(hidden).squeeze(-1)

    def placement_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.heads.placement(hidden)


@register_policy("modernbert_decoder")
def _modernbert_decoder(vocab, n_actions, **cfg):
    return ModernBertDecoderPolicy(vocab, n_actions, **cfg)


class BagPolicy(nn.Module):
    """Mean of the token embeddings through an MLP. Fast, weak; a baseline and an interface example."""

    def __init__(self, vocab, n_actions: int, hidden_size: int = 256, layers: int = 2, value_hidden: int = 256):
        super().__init__()
        self.embed = nn.Embedding(vocab.size, hidden_size, padding_idx=PAD)
        blocks = []
        for _ in range(layers):
            blocks += [nn.Linear(hidden_size, hidden_size), nn.GELU()]
        self.mlp = nn.Sequential(*blocks)
        self.actions = nn.Linear(hidden_size, n_actions)
        self.hidden_size = hidden_size
        self.heads = Heads(hidden_size, value_hidden)

    def trunk(self, input_ids, attention_mask):
        m = attention_mask.unsqueeze(-1).to(self.embed.weight.dtype)
        return self.mlp((self.embed(input_ids) * m).sum(1) / m.sum(1).clamp(min=1.0))

    def action_logits(self, hidden):
        return self.actions(hidden)

    def value(self, hidden):
        return self.heads.value(hidden).squeeze(-1)

    def placement_logits(self, hidden):
        return self.heads.placement(hidden)


@register_policy("bag")
def _bag(vocab, n_actions, **cfg):
    return BagPolicy(vocab, n_actions, **cfg)


@torch.no_grad()
def act(policy: nn.Module, input_ids: torch.Tensor, attention_mask: torch.Tensor, action_mask: torch.Tensor, greedy: bool = False):
    """Sample (or take the best of) the legal actions. Returns ``action, log_prob, value``."""
    h = policy.trunk(input_ids, attention_mask)
    logits = policy.action_logits(h).float().masked_fill(~action_mask, float("-inf"))
    logp = torch.log_softmax(logits, dim=-1)
    action = logits.argmax(-1) if greedy else torch.multinomial(logp.exp(), 1).squeeze(-1)
    return action, logp.gather(-1, action.unsqueeze(-1)).squeeze(-1), policy.value(h).float()
