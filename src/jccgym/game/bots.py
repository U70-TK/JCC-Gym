"""Scripted players: a random legal-move player for tests, baselines and data generation."""

from __future__ import annotations

import random

import numpy as np

from jccgym.game import actions as A
from jccgym.game.game import Game, GameRules

# How much more often the random player picks each kind of action. Uniform play over the raw
# action space would mostly shuffle units around (1369 of the 1818 actions are moves).
DEFAULT_WEIGHTS = {"pass": 3.0, "sell": 0.05, "buy": 6.0, "equip": 3.0, "buy_xp": 1.0, "reroll": 0.5, "move": 0.02}
_KIND = [A.decode(a)[0] for a in range(A.N_ACTIONS)]


def random_action(game: Game, pid: int, rng: random.Random, weights: dict | None = None) -> int:
    legal = np.flatnonzero(game.mask(pid))
    w = weights or DEFAULT_WEIGHTS
    return int(rng.choices(legal.tolist(), [w.get(_KIND[a], 1.0) for a in legal])[0])


def play_random_game(gd, seed: int = 0, rules: GameRules | None = None, weights: dict | None = None, augments: tuple[str, ...] = (), sim_cfg=None, fight=None) -> Game:
    """Play one whole game with random legal moves. ``augments`` are given to every player at the start."""
    g = Game(gd, rules or GameRules(), seed=seed, sim_cfg=sim_cfg, fight=fight)
    rng = random.Random(seed)
    for key in augments:
        for p in g.players:
            g.add_augment(p, key)
    while not g.done:
        for p in g.players:
            while p.alive and not p.passed and not g.done:
                g.act(p.pid, random_action(g, p.pid, rng, weights))
        if g.all_passed():
            g.resolve_round()
    return g


# ---------------------------------------------------------------------------------------------
class HeuristicBot:
    """A scripted player that plays a recognisable game: economy, level timings, one trait focus.

    It exists to fill seats and to produce realistic boards before any policy is trained. With
    ``target`` (a trait name) it builds around that trait; without, around whatever it has most of.
    It decides one action at a time from the current state, like any other player.
    """

    # gold kept back at each stage (interest), and the level to reach by (stage, round)
    RESERVE = {1: 0, 2: 10, 3: 30, 4: 50, 5: 50, 6: 30, 7: 0, 8: 0, 9: 0}
    LEVEL_BY = (((2, 1), 4), ((2, 5), 5), ((3, 2), 6), ((4, 1), 7), ((4, 5), 8), ((5, 5), 9), ((6, 5), 10))

    def __init__(self, seed: int = 0, target: str | list[str] | None = None, greed: float = 1.0, commit: bool = False):
        self.rng = random.Random(seed)
        self.target = target
        self.targets = {target} if isinstance(target, str) else set(target or ())
        self.greed = greed  # scales the gold reserve: 0 spends everything, 2 hoards
        self.commit = commit  # build the targets only, whatever the board holds now (a pivot)

    # -- helpers -------------------------------------------------------------------------------
    def _focus(self, g: Game, p) -> set[str]:
        """The traits this player is building: the target plus the traits it has most units of."""
        if self.commit and self.targets:
            return set(self.targets)
        counts: dict[str, int] = {}
        for _i, u in p.units():
            for t in g.gd.champion(u.key).traits:
                if not g.gd.trait(t).unique:
                    counts[t] = counts.get(t, 0) + u.star
        top = sorted(counts, key=lambda t: -counts[t])[:2]
        return set(top) | self.targets

    def _value(self, g: Game, u, focus: set[str]) -> float:
        cdef = g.gd.champion(u.key)
        return cdef.cost * (3.0 ** (u.star - 1)) * (1.0 + 0.6 * len(focus & set(cdef.traits))) + 0.3 * len(u.items)

    def _want(self, g: Game, p, key: str, focus: set[str]) -> float:
        """How much the bot wants a shop champion (0 = not at all)."""
        if key not in g.cost:
            return 3.0  # a mystical instrument
        cdef = g.gd.champion(key)
        owned = sum(1 for _i, u in p.units() if u.key == key)
        score = 4.0 * (owned > 0) + 2.0 * len(focus & set(cdef.traits))
        if len(p.units()) < g.board_cap(p):
            score += 1.0  # anything beats an empty hex
        if cdef.cost >= 4 and p.level >= 7:
            score += 1.0
        return score

    def _reserve(self, g: Game, p) -> float:
        if p.hp < 35:
            return 0.0
        return self.RESERVE.get(g.stage, 0) * self.greed

    # -- one decision --------------------------------------------------------------------------
    def act(self, g: Game, pid: int) -> int:
        p = g.players[pid]
        m = g.mask(pid)
        if p.pending:
            return self._choose(g, p, m)
        if g.kind == "carousel" or p.actions_left <= 1:
            return A.PASS
        focus = self._focus(g, p)
        spare = p.gold - self._reserve(g, p)
        # 1. make room: a full bench sells its least valuable unit that is not half of a pair
        if p.free_bench() < 0:
            bench = [(i, u) for i, u in p.bench() if sum(1 for _j, x in p.units() if x.key == u.key and x.star == u.star) < 2]
            if bench:
                i, _u = min(bench, key=lambda iu: self._value(g, iu[1], focus))
                return A.SELL + i
        # 2. buy what fits
        wants = [(self._want(g, p, p.shop[i], focus), i) for i in range(len(p.shop)) if p.shop[i] is not None and m[A.BUY + i]]
        wants = [(w, i) for w, i in wants if w >= 2.0 and (g.price(p.shop[i]) <= spare or w >= 4.0 or g.stage <= 2)]
        if wants:
            return A.BUY + max(wants)[1]
        # 3. level on schedule
        if m[A.BUY_XP]:
            due = max((lv for (st, rd), lv in self.LEVEL_BY if (g.stage, g.round) >= (st, rd)), default=3)
            if p.level < due and spare >= g.xp_cost(p):
                return A.BUY_XP
            if p.level < 9 and p.gold >= 50 + g.xp_cost(p) + self.RESERVE.get(g.stage, 0) * (self.greed - 1.0) and g.stage >= 4:
                return A.BUY_XP
        # 4. refresh with spare gold once the board is level-appropriate, or when in danger
        if m[A.REROLL] and (p.free_rerolls > 0 or spare >= g.reroll_cost(p) + 2) and (g.stage >= 3 or p.free_rerolls > 0) and p.actions_left > 6:
            return A.REROLL
        # 5. items: open what can be opened, then give items to the best unit that can take them
        for i in range(min(10, len(p.items))):
            if m[A.USE + i]:
                return A.USE + i
        board = sorted(p.board(), key=lambda iu: -self._value(g, iu[1], focus))
        for i, _name in enumerate(p.items[:10]):
            for slot, _u in board:
                if m[A.EQUIP + i * 37 + slot]:
                    return A.EQUIP + i * 37 + slot
        # 6. field the best units and put them where their range wants them
        move = self._arrange(g, p, m, focus)
        if move is not None:
            return move
        return A.PASS

    def _choose(self, g: Game, p, m) -> int:
        ch = p.pending[0]
        n = int(m[A.CHOOSE : A.CHOOSE + A.N_CHOOSE].sum())
        if ch.kind == "carousel":
            focus = self._focus(g, p)
            best = max(range(n), key=lambda k: (len(focus & set(g.gd.champion(ch.options[k][0]).traits)), g.cost.get(ch.options[k][0], 0), -k))
            return A.CHOOSE + best
        if ch.kind == "unit":
            focus = self._focus(g, p)
            return A.CHOOSE + max(range(n), key=lambda k: (self._want(g, p, ch.options[k], focus), -k))
        return A.CHOOSE + self.rng.randrange(max(1, n))

    def _arrange(self, g: Game, p, m, focus: set[str]) -> int | None:
        cap = g.board_cap(p)
        units = sorted(p.units(), key=lambda iu: -self._value(g, iu[1], focus))
        chosen, seen, spare_copies = [], set(), []
        for iu in units:  # a second copy of a champion adds no trait, so it only fills a leftover hex
            (spare_copies if iu[1].key in seen else chosen).append(iu)
            seen.add(iu[1].key)
        chosen = (chosen + spare_copies)[:cap]
        chosen_slots = {i for i, _u in chosen}
        # bring a chosen bench unit onto the board (swap with the weakest fielded unit if it is full)
        for i, u in chosen:
            if i >= 28:
                front = g.gd.champion(u.key).attack_range <= 1
                rows = (0, 1, 2, 3) if front else (3, 2, 1, 0)
                for r in rows:
                    for c in (3, 2, 4, 1, 5, 0, 6):
                        d = r * 7 + c
                        if p.slots[d] is None and m[A.MOVE + i * 37 + d]:
                            return A.MOVE + i * 37 + d
                weakest = [j for j, _x in p.board() if j not in chosen_slots]
                if weakest and m[A.MOVE + weakest[0] * 37 + i]:
                    return A.MOVE + weakest[0] * 37 + i
        # a ranged unit standing in the front row, or a melee unit in the back row, moves once
        for i, u in p.board():
            front = g.gd.champion(u.key).attack_range <= 1
            row = i // 7
            if (front and row >= 2) or (not front and row <= 1):
                rows = (0, 1) if front else (3, 2)
                for r in rows:
                    for c in (3, 2, 4, 1, 5, 0, 6):
                        d = r * 7 + c
                        if p.slots[d] is None:
                            a = A.MOVE + i * 37 + d
                            if m[a]:
                                return a
        return None


def make_bot(kind: str, seed: int = 0, target: str | None = None):
    """``random`` or ``heuristic``; returns an object with ``act(game, pid) -> action``."""
    if kind == "random":
        rng = random.Random(seed)

        class _Random:
            def act(self, g, pid):
                return random_action(g, pid, rng)

        return _Random()
    if kind == "heuristic":
        return HeuristicBot(seed, target)
    raise ValueError(f"unknown bot {kind!r}")


def play_bot_game(gd, bots: list, seed: int = 0, rules: GameRules | None = None, sim_cfg=None, fight=None) -> Game:
    """Play one whole game with a bot in every seat."""
    return finish_game(Game(gd, rules or GameRules(), seed=seed, sim_cfg=sim_cfg, fight=fight), bots)


def finish_game(g: Game, bots: list, until_stage: int | None = None) -> Game:
    """Play a game on from its current state, with a bot in every seat.

    To the end, or with ``until_stage`` until the first round after that stage is about to start.
    """
    while not g.done and (until_stage is None or g.stage <= until_stage):
        for p in g.players:
            guard = 0
            while p.alive and not p.passed and not g.done:
                a = bots[p.pid].act(g, p.pid)
                if not g.act(p.pid, a):
                    guard += 1
                guard += 1
                if guard > 200:  # a bot that loops is stopped by passing for it
                    p.passed = True
        if g.all_passed():
            g.resolve_round()
    return g
