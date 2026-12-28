"""Lineup building as a single-agent Gymnasium task: pick units, then items, and get judged in fights.

This is the board evaluator turned into an environment. An episode builds one board for a given
player level: first one champion per board slot, then completed items one at a time. The reward
at the end is the board's win share against a field of opposing boards (the simulator decides).
It answers "which lineup and which items" without the economy of a full game.

Action ids: ``0 .. C-1`` choose a champion (C = number of purchasable champions), then
``C .. C + I*S - 1`` put item ``i`` on the unit in board position ``s`` (S = ``max_units``),
and ``C + I*S`` stops giving items.
"""

from __future__ import annotations

import random

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from jccgym.data import load_game_data
from jccgym.envs.evaluator import FightEvaluator
from jccgym.sim.engine import SimConfig
from jccgym.sim.unit import TeamSpec, UnitSpec
from jccgym.tokens import PAD, TokenConfig, Vocab, encode_duel, pad_right

MAX_UNITS = 12


def place(gd, keys: list[str]) -> list[int]:
    """Board hexes for a list of champions: short range in the front rows, long range at the back."""
    used: set[int] = set()
    out = []
    for key in keys:
        front = gd.champion(key).attack_range <= 1
        rows = (0, 1, 2, 3) if front else (3, 2, 1, 0)
        spot = next(r * 7 + c for r in rows for c in (3, 2, 4, 1, 5, 0, 6) if r * 7 + c not in used)
        used.add(spot)
        out.append(spot)
    return out


def random_board(gd, rng: random.Random, level: int, stage: int = 4, star: int | None = None, items: int | None = None, max_cost: int | None = None) -> TeamSpec:
    """A legal random board for a player level: distinct champions, some completed items."""
    cap = max_cost or (2 if level <= 4 else 3 if level <= 5 else 4 if level <= 7 else 5)
    pool = [c.key for c in gd.roster if c.cost <= cap]
    keys = rng.sample(pool, min(level, len(pool)))
    hexes = place(gd, keys)
    completed = [i.name for i in gd.items_of("completed") if "冠冕" not in i.name]
    n_items = items if items is not None else rng.randint(0, max(1, (stage - 1) * 3))
    units = [UnitSpec(k, star or rng.choice((1, 2, 2, 2, 3) if stage >= 4 else (1, 1, 2)), (), h) for k, h in zip(keys, hexes)]
    for _ in range(n_items):
        u = rng.choice(units)
        if len(u.items) < 3:
            u.items = u.items + (rng.choice(completed),)
    return TeamSpec(units, (), level, stage)


class LineupEnv(gym.Env):
    metadata = {"render_modes": ["ansi"]}

    def __init__(self, gd=None, level: int = 8, stage: int = 4, star: int = 2, items: int = 6, field: list[TeamSpec] | None = None,
                 field_size: int = 16, fights: int = 2, workers: int = 1, sim_cfg: SimConfig | None = None, token_cfg: TokenConfig | None = None, seed: int = 0):  # fmt: skip
        self.gd = gd or load_game_data()
        self.level, self.stage, self.star, self.n_items, self.fights = level, stage, star, items, fights
        self.vocab = Vocab(self.gd, token_cfg)
        self.champions = [c.key for c in self.gd.roster]
        self.items = [i.name for i in self.gd.items_of("completed") if "冠冕" not in i.name] + [i.name for i in self.gd.items_of("emblem")]
        self.C, self.I = len(self.champions), len(self.items)
        self.stop = self.C + self.I * MAX_UNITS
        self.action_space = spaces.Discrete(self.stop + 1)
        n = self.vocab.cfg.duel_max_len
        self.observation_space = spaces.Dict({
            "tokens": spaces.Box(0, self.vocab.size - 1, (n,), np.int32),
            "attention_mask": spaces.MultiBinary(n),
            "action_mask": spaces.MultiBinary(self.stop + 1),
        })  # fmt: skip
        self.rng = random.Random(seed)
        self.evaluator = FightEvaluator(self.gd, sim_cfg, workers)
        self.field = field or [random_board(self.gd, self.rng, level, stage) for _ in range(field_size)]
        self.keys: list[str] = []
        self.unit_items: list[list[str]] = []
        self.given = 0

    def board(self) -> TeamSpec:
        hexes = place(self.gd, self.keys)
        return TeamSpec([UnitSpec(k, self.star, tuple(it), h) for k, it, h in zip(self.keys, self.unit_items, hexes)], (), self.level, self.stage)

    def action_masks(self) -> np.ndarray:
        m = np.zeros(self.stop + 1, dtype=bool)
        if len(self.keys) < self.level:
            for i, key in enumerate(self.champions):
                m[i] = key not in self.keys
            return m
        if self.given < self.n_items:
            for s, held in enumerate(self.unit_items):
                if len(held) < 3:
                    m[self.C + s : self.stop : MAX_UNITS] = True  # every item on position s
        m[self.stop] = True
        return m

    def _obs(self) -> dict:
        empty = TeamSpec([], (), self.level, self.stage)
        ids, attn = pad_right([encode_duel(self.vocab, self.board(), empty)], self.vocab.cfg.duel_max_len)
        assert PAD == 0
        return {"tokens": ids[0], "attention_mask": attn[0].astype(np.int8), "action_mask": self.action_masks().astype(np.int8)}

    def reset(self, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = random.Random(seed)
        self.keys, self.unit_items, self.given = [], [], 0
        return self._obs(), {}

    def step(self, action: int):
        action = int(action)
        if not self.action_masks()[action]:
            return self._obs(), -1.0, True, False, {"illegal": True}
        done = False
        if action < self.C:
            self.keys.append(self.champions[action])
            self.unit_items.append([])
        elif action < self.stop:
            item, s = divmod(action - self.C, MAX_UNITS)
            self.unit_items[s].append(self.items[item])
            self.given += 1
            done = self.given >= self.n_items
        else:
            done = True
        reward, info = 0.0, {}
        if done:
            reward = self.evaluator.win_rates([self.board()], self.field, self.fights, seed=self.rng.getrandbits(30))[0]
            info = {"board": self.board(), "win_rate": reward}
        return self._obs(), reward, done, False, info

    def render(self) -> str:
        return " | ".join(f"{k}★{self.star} {'+'.join(it)}" for k, it in zip(self.keys, self.unit_items))

    def close(self) -> None:
        self.evaluator.close()
