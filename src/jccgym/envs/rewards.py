"""Rewards of the full game, shared by the PettingZoo environment and the self-play collector."""

from __future__ import annotations

from dataclasses import dataclass, field

DEFAULT_PLACEMENT = (1.0, 0.7, 0.4, 0.15, -0.15, -0.4, -0.7, -1.0)


@dataclass
class RewardConfig:
    placement: tuple = DEFAULT_PLACEMENT  # paid once, when the player is out or the game ends
    per_hp_lost: float = 0.0  # shaping per point of player health lost in a round
    per_round_win: float = 0.0  # shaping per player combat won
    _extra: dict = field(default_factory=dict, repr=False)

    @classmethod
    def from_config(cls, cfg=None) -> "RewardConfig":
        if cfg is None:
            return cls()
        d = dict(cfg)
        return cls(tuple(d.get("placement", DEFAULT_PLACEMENT)), float(d.get("per_hp_lost", 0.0)), float(d.get("per_round_win", 0.0)))


class RoundRewards:
    """Call ``before(game)`` then ``game.resolve_round()`` then ``after(game)`` -> {pid: (reward, ended)}."""

    def __init__(self, cfg: RewardConfig):
        self.cfg = cfg
        self._hp: dict[int, float] = {}
        self._wins: dict[int, float] = {}

    def before(self, game) -> None:
        self._hp = {p.pid: p.hp for p in game.players if p.alive}
        self._wins = {p.pid: p.stats.get("wins", 0) for p in game.players if p.alive}

    def after(self, game) -> dict[int, tuple[float, bool]]:
        cfg = self.cfg
        out: dict[int, tuple[float, bool]] = {}
        for pid, hp in self._hp.items():
            p = game.players[pid]
            r = cfg.per_hp_lost * max(0.0, hp - max(p.hp, 0.0)) + cfg.per_round_win * (p.stats.get("wins", 0) - self._wins[pid])
            ended = (not p.alive) or game.done
            if ended:
                r += cfg.placement[max(1, min(len(cfg.placement), p.placement)) - 1]
            out[pid] = (r, ended)
        return out
