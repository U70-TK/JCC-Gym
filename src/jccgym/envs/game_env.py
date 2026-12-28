"""The eight-player game as a PettingZoo parallel environment.

Every step, each living player submits one action (``jccgym.game.actions``). A player who has
passed is skipped until the round is over; when all have passed, the round is played out and the
next planning phase begins. Observations are token ids (``jccgym.tokens.encode_player``) with the
legal-action mask.
"""

from __future__ import annotations

import functools

import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

from jccgym.data import load_game_data
from jccgym.envs.rewards import RewardConfig, RoundRewards
from jccgym.game import actions as A
from jccgym.game.game import Game, GameRules
from jccgym.sim.engine import SimConfig
from jccgym.tokens import TokenConfig, Vocab, encode_player, pad_left


class JccGameEnv(ParallelEnv):
    metadata = {"name": "jcc_game_v0", "render_modes": ["ansi"], "is_parallelizable": True}

    def __init__(self, gd=None, rules: GameRules | None = None, sim_cfg: SimConfig | None = None, token_cfg: TokenConfig | None = None,
                 reward: RewardConfig | None = None, fight=None, render_mode: str | None = None):  # fmt: skip
        self.gd = gd or load_game_data()
        self.rules = rules or GameRules()
        self.sim_cfg = sim_cfg or SimConfig()
        self.vocab = Vocab(self.gd, token_cfg)
        self.reward_cfg = reward or RewardConfig()
        self.fight = fight
        self.render_mode = render_mode
        self.possible_agents = [f"player_{i}" for i in range(self.rules.players)]
        self.agents: list[str] = []
        self.game: Game | None = None
        self._rr = RoundRewards(self.reward_cfg)

    @classmethod
    def from_config(cls, cfg, **kwargs) -> "JccGameEnv":
        """Build from a composed configuration (``jccgym.config.load_config``)."""
        gd = load_game_data(cfg.game.data, cfg.game.tables)
        return cls(gd, GameRules.from_config(cfg.game.rules), SimConfig.from_config(cfg.sim), TokenConfig.from_config(cfg.tokens),
                   RewardConfig.from_config(cfg.env.game.reward), **kwargs)  # fmt: skip

    # -- spaces --------------------------------------------------------------------------------
    @functools.lru_cache(maxsize=None)  # noqa: B019 - one space object per agent name, as PettingZoo asks
    def observation_space(self, agent: str):
        n = self.vocab.cfg.policy_max_len
        return spaces.Dict({
            "tokens": spaces.Box(0, self.vocab.size - 1, (n,), np.int32),
            "attention_mask": spaces.MultiBinary(n),
            "action_mask": spaces.MultiBinary(A.N_ACTIONS),
        })  # fmt: skip

    @functools.lru_cache(maxsize=None)  # noqa: B019
    def action_space(self, agent: str):
        return spaces.Discrete(A.N_ACTIONS)

    # -- API -----------------------------------------------------------------------------------
    def reset(self, seed: int | None = None, options: dict | None = None):
        self.game = Game(self.gd, self.rules, seed=seed or 0, sim_cfg=self.sim_cfg, fight=self.fight)
        self.agents = list(self.possible_agents)
        return self._observe(self.agents), {a: {} for a in self.agents}

    def _observe(self, agents: list[str]) -> dict:
        g = self.game
        seqs = [encode_player(self.vocab, g, int(a.split("_")[1])) for a in agents]
        ids, attn = pad_left(seqs, self.vocab.cfg.policy_max_len)
        return {a: {"tokens": ids[i], "attention_mask": attn[i].astype(np.int8), "action_mask": g.mask(int(a.split("_")[1])).astype(np.int8)} for i, a in enumerate(agents)}

    def step(self, actions: dict):
        g = self.game
        rewards = {a: 0.0 for a in self.agents}
        terminations = {a: False for a in self.agents}
        for agent, action in actions.items():
            pid = int(agent.split("_")[1])
            p = g.players[pid]
            if p.alive and not p.passed:
                g.act(pid, int(action))
        if g.all_passed() and not g.done:
            self._rr.before(g)
            g.resolve_round()
            for pid, (r, ended) in self._rr.after(g).items():
                agent = f"player_{pid}"
                rewards[agent] += r
                terminations[agent] = ended
        infos = {a: {"placement": g.players[int(a.split("_")[1])].placement, "round": g.label()} for a in self.agents}
        alive = [a for a in self.agents if not terminations[a]]
        observations = self._observe(self.agents)
        truncations = {a: False for a in self.agents}
        self.agents = alive
        return observations, rewards, terminations, truncations, infos

    def state(self) -> Game:
        return self.game

    def render(self) -> str:
        g = self.game
        lines = [f"round {g.label()} ({g.kind})"]
        for p in g.players:
            board = " ".join(f"{u.key}{'★' * u.star}" for _i, u in p.board())
            lines.append(f"  P{p.pid} hp {p.hp:.0f} lvl {p.level} gold {p.gold:.0f} {'' if p.alive else '(out, place %d)' % p.placement}| {board}")
        return "\n".join(lines)
