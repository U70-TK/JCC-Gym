"""Board-versus-board evaluation: the simulator as a batch function."""

from __future__ import annotations

import multiprocessing as mp
from dataclasses import dataclass

from jccgym.sim.engine import Combat, SimConfig
from jccgym.sim.unit import TeamSpec, UnitSpec

_STATE: dict = {}


@dataclass
class FightStats:
    """Outcome of one pairing over its seeds, from side A's point of view."""

    win: float  # share of fights won (a draw counts half)
    own_left: float  # share of A's own units alive at the end
    enemy_left: float
    duration: float  # mean fight length in game seconds
    damage: float  # mean total damage dealt by A

    def as_targets(self, limit: float) -> list[float]:
        return [self.win, self.own_left, self.enemy_left, min(1.0, self.duration / limit)]


def fight_stats(gd, a: TeamSpec, b: TeamSpec, seeds, cfg: SimConfig | None = None, registry=None) -> FightStats:
    win = own = enemy = dur = dmg = 0.0
    na, nb = max(1, len(a.units)), max(1, len(b.units))
    for seed in seeds:
        res = Combat(gd, a, b, seed=seed, cfg=cfg, registry=registry).run()
        win += 1.0 if res.winner == 0 else 0.5 if res.winner not in (0, 1) else 0.0
        own += res.units_left[0] / na
        enemy += res.units_left[1] / nb
        dur += res.duration
        dmg += res.events[0].get("damage", 0.0)
    n = max(1, len(seeds))
    return FightStats(win / n, own / n, enemy / n, dur / n, dmg / n)


def _plain(x):
    """Keep what JSON can hold (numbers, strings, lists and dicts of them)."""
    if isinstance(x, (int, float, str, bool)) or x is None:
        return x
    if isinstance(x, (list, tuple, set)):
        return [_plain(v) for v in (sorted(x) if isinstance(x, set) else x)]
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    return str(x)


def spec_to_json(t: TeamSpec) -> dict:
    """A board as plain data; ``spec_from_json`` restores a board that fights identically."""
    return {
        "level": t.level, "stage": t.stage, "gold": t.gold, "hp": t.player_hp, "augments": list(t.augments), "ctx": _plain(t.ctx),
        "units": [{"c": u.champ, "s": u.star, "i": list(u.items), "h": u.hex, "x": list(u.extra_traits), "f": dict(u.flags), "p": dict(u.perm)} for u in t.units],
    }  # fmt: skip


def spec_from_json(d: dict) -> TeamSpec:
    units = [
        UnitSpec(u["c"], u["s"], tuple(u["i"]), u["h"], dict(u.get("p", {})), tuple(u.get("x", ())), dict(u.get("f", {})), -1 - k)
        for k, u in enumerate(d["units"])
    ]
    return TeamSpec(units, tuple(d.get("augments", ())), d.get("level", len(units)), d.get("stage", 3), d.get("gold", 0), d.get("hp", 100), dict(d.get("ctx", {})))


def _init(data_path, tables_path, sim_cfg) -> None:
    from jccgym.data import load_game_data

    _STATE["gd"] = load_game_data(data_path, tables_path)
    _STATE["cfg"] = sim_cfg


def _job(args) -> FightStats:
    a, b, seeds = args
    return fight_stats(_STATE["gd"], a, b, seeds, _STATE["cfg"])


class FightEvaluator:
    """Runs many pairings, in worker processes when ``workers`` > 1.

    >>> ev = FightEvaluator(gd, workers=16)
    >>> stats = ev.evaluate([(board_a, board_b), ...], fights=4)      # list of FightStats
    >>> ev.win_rates(candidates, field, fights=2)                      # each candidate against a field
    """

    def __init__(self, gd, sim_cfg: SimConfig | None = None, workers: int = 1, data_path=None, tables_path=None):
        self.gd = gd
        self.cfg = sim_cfg or SimConfig()
        self.pool = None
        if workers > 1:
            ctx = mp.get_context("spawn")
            self.pool = ctx.Pool(workers, initializer=_init, initargs=(data_path, tables_path, self.cfg))

    def evaluate(self, pairs: list[tuple[TeamSpec, TeamSpec]], fights: int = 1, seed: int = 0) -> list[FightStats]:
        jobs = [(a, b, [seed + i * 7919 + k for k in range(fights)]) for i, (a, b) in enumerate(pairs)]
        if self.pool is None:
            return [fight_stats(self.gd, a, b, s, self.cfg) for a, b, s in jobs]
        return self.pool.map(_job, jobs, chunksize=max(1, len(jobs) // (4 * self.pool._processes) or 1))

    def win_rates(self, candidates: list[TeamSpec], field: list[TeamSpec], fights: int = 1, seed: int = 0) -> list[float]:
        """Mean win share of each candidate against every board of the field."""
        pairs = [(c, f) for c in candidates for f in field]
        stats = self.evaluate(pairs, fights, seed)
        n = len(field)
        return [sum(s.win for s in stats[i * n : (i + 1) * n]) / n for i in range(len(candidates))]

    def close(self) -> None:
        if self.pool is not None:
            self.pool.close()
            self.pool.join()
            self.pool = None
