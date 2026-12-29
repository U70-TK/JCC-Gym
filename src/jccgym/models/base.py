"""What the gym expects of a model, so that any architecture can be plugged in.

A **policy** plays the game. It is an ``nn.Module`` with

``trunk(input_ids, attention_mask) -> hidden``   one vector per observation (``[B, H]``)
``action_logits(hidden) -> [B, n_actions]``      unmasked logits over ``jccgym.game.actions``
``value(hidden) -> [B]``                         expected return, for PPO
``placement_logits(hidden) -> [B, 8]``           distribution over the final placement (auxiliary)
``hidden_size``                                  H

Observations are the token ids of ``jccgym.tokens.encode_player``, left-padded: the last position
is the one that acts. The training code only uses these four methods, so a policy may be anything
from a transformer to a table.

A policy keeps no state between two decisions. What it remembers of the game (earlier rounds,
earlier shops, its own actions of this round) is kept by the game (``Player.memory``) and written
into each observation, so every decision can be trained and served on its own.

A **scorer** judges a pair of boards. It is an ``nn.Module`` whose
``forward(input_ids, attention_mask, labels=None)`` returns an object or dict with ``logits``
(``[B, len(targets)]``, read through a sigmoid) and, when ``labels`` are given, ``loss``; this is
the contract of the Transformers ``Trainer``.

Register a new architecture with ``@register_policy("name")`` / ``@register_scorer("name")`` and
select it with ``model/policy=<your option>`` whose YAML has ``name: name``.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn

POLICIES: dict[str, Callable] = {}
SCORERS: dict[str, Callable] = {}


def register_policy(name: str):
    def deco(factory):
        POLICIES[name] = factory
        return factory

    return deco


def register_scorer(name: str):
    def deco(factory):
        SCORERS[name] = factory
        return factory

    return deco


def build_policy(cfg, vocab, n_actions: int | None = None) -> nn.Module:
    """``cfg``: the ``model.policy`` node (a mapping with ``name`` and the architecture's own keys)."""
    from jccgym.game import actions as A

    cfg = dict(cfg)
    name = cfg.pop("name")
    if name not in POLICIES:
        raise KeyError(f"unknown policy architecture {name!r}; registered: {sorted(POLICIES)}")
    return POLICIES[name](vocab, n_actions or A.N_ACTIONS, **cfg)


def build_scorer(cfg, vocab) -> nn.Module:
    cfg = dict(cfg)
    name = cfg.pop("name")
    if name not in SCORERS:
        raise KeyError(f"unknown scorer architecture {name!r}; registered: {sorted(SCORERS)}")
    return SCORERS[name](vocab, **cfg)


def trim_left_padding(input_ids: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Drop the columns that are padding in every row of a left-padded batch."""
    keep = attention_mask.any(dim=0)
    first = int(torch.argmax(keep.to(torch.int8))) if bool(keep.any()) else input_ids.shape[1] - 1
    return input_ids[:, first:], attention_mask[:, first:]


class Heads(nn.Module):
    """Value and placement heads shared by the policy architectures."""

    def __init__(self, hidden: int, width: int, placements: int = 8):
        super().__init__()
        self.value = nn.Sequential(nn.Linear(hidden, width), nn.GELU(), nn.Linear(width, 1))
        self.placement = nn.Sequential(nn.Linear(hidden, width), nn.GELU(), nn.Linear(width, placements))
        nn.init.zeros_(self.value[-1].weight)
        nn.init.zeros_(self.value[-1].bias)
