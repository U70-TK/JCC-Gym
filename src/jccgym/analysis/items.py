"""Items: what worked in the logged games, and controlled fights that vary one unit's items.

``logged_items``   per champion, how its fights went with each item and each full build (cheap,
                   but confounded: good players hold good items).
``best_builds``    per champion, a controlled test: take a board that fields it, change only its
                   items, and fight a fixed field of opposing boards. The answer is causal for
                   that board and that field.
``best_from_components``  the best build that can be crafted from the components at hand.
"""

from __future__ import annotations

import itertools
import random
from collections import Counter, defaultdict

from jccgym.sim.unit import TeamSpec, UnitSpec


def logged_items(games: list[dict], min_fights: int = 40) -> dict[str, dict]:
    acc: dict[str, dict] = defaultdict(lambda: {"fights": 0, "wins": 0, "single": defaultdict(lambda: [0, 0]), "builds": defaultdict(lambda: [0, 0])})
    for g in games:
        for rd in g["rounds"]:
            for s in rd["players"]:
                won = s["result"] == "win"
                for key, _star, items, *_ in s["board"]:
                    a = acc[key]
                    a["fights"] += 1
                    a["wins"] += won
                    for it in set(items):
                        a["single"][it][0] += won
                        a["single"][it][1] += 1
                    if len(items) == 3:
                        b = a["builds"][tuple(sorted(items))]
                        b[0] += won
                        b[1] += 1
    out = {}
    for key, a in acc.items():
        if a["fights"] < min_fights:
            continue
        base = a["wins"] / a["fights"]
        single = sorted(((w / n - base, it, n) for it, (w, n) in a["single"].items() if n >= min_fights), reverse=True)
        builds = sorted(((w / n, list(b), n) for b, (w, n) in a["builds"].items() if n >= min_fights), reverse=True)
        out[key] = {"fights": a["fights"], "win_rate": round(base, 3),
                    "items": [{"item": it, "lift": round(lift, 3), "fights": n} for lift, it, n in single[:6]],
                    "builds": [{"build": b, "win_rate": round(wr, 3), "fights": n} for wr, b, n in builds[:5]]}  # fmt: skip
    return out


def board_of(record: dict, stage: int) -> TeamSpec:
    units = [UnitSpec(u[0], u[1], tuple(u[2]), u[3]) for u in record["board"]]
    return TeamSpec(units, tuple(record.get("augments", ())), record["level"], stage)


def context_and_field(games: list[dict], champion: str, rng: random.Random, field: int, min_stage: int = 4) -> tuple[TeamSpec | None, list[TeamSpec]]:
    """A board that fields the champion (from the best-placed player who did) and opposing boards of that stage."""
    best, best_place, stage = None, 99, min_stage
    pool: dict[int, list[dict]] = defaultdict(list)
    for g in games:
        for rd in g["rounds"]:
            if rd["stage"] < min_stage:
                continue
            for s in rd["players"]:
                pool[rd["stage"]].append(s)
                if any(u[0] == champion for u in s["board"]):
                    place = g["placements"][s["pid"]]
                    if place < best_place or (place == best_place and rd["stage"] > stage):
                        best, best_place, stage = s, place, rd["stage"]
    if best is None:
        return None, []
    others = [s for s in pool[stage] if s is not best]
    rng.shuffle(others)
    return board_of(best, stage), [board_of(s, stage) for s in others[:field]]


def with_items(board: TeamSpec, champion: str, items: tuple[str, ...], star: int | None = None) -> TeamSpec:
    """The board with the (first) unit of that champion carrying exactly ``items``."""
    units, done = [], False
    for u in board.units:
        if u.champ == champion and not done:
            units.append(UnitSpec(u.champ, star or u.star, tuple(items), u.hex, dict(u.perm), u.extra_traits, dict(u.flags), u.uid))
            done = True
        else:
            units.append(u)
    return TeamSpec(units, board.augments, board.level, board.stage, board.gold, board.player_hp, dict(board.ctx))


def _rate(evaluator, boards: list[TeamSpec], field: list[TeamSpec], fights: int, rng: random.Random) -> list[float]:
    """Win share of each board over ``fights`` fights spread over the field."""
    per = max(1, fights // max(1, len(field)))
    return evaluator.win_rates(boards, field, per, seed=rng.getrandbits(30))


def best_builds(gd, evaluator, games: list[dict], champion: str, cfg, rng: random.Random, candidates: list[str] | None = None) -> dict | None:
    """Rank single items, then three-item builds made of the best singles, for one champion."""
    board, field = context_and_field(games, champion, rng, int(cfg.field))
    if board is None or not field:
        return None
    star = int(cfg.star)
    pool = candidates or [i.name for i in gd.items_of("completed") if "冠冕" not in i.name]
    base = _rate(evaluator, [with_items(board, champion, (), star)], field, int(cfg.fights), rng)[0]
    singles = _rate(evaluator, [with_items(board, champion, (it,), star) for it in pool], field, int(cfg.fights), rng)
    ranked = sorted(zip(singles, pool), reverse=True)
    # three-item builds from the best singles; an item marked unique appears once
    k = 3
    while len(list(itertools.combinations_with_replacement(range(k + 1), 3))) <= int(cfg.max_candidates) and k < len(ranked):
        k += 1
    top = [it for _wr, it in ranked[:k]]
    builds = [b for b in itertools.combinations_with_replacement(top, 3) if gd.can_hold(b)]
    builds += [(it,) for it in top if gd.item(it).slots == 3]  # an item that fills every slot is a build by itself
    builds = builds[: int(cfg.max_candidates)]
    rates = _rate(evaluator, [with_items(board, champion, b, star) for b in builds], field, int(cfg.fights), rng)
    best = sorted(zip(rates, builds), reverse=True)[:5]
    return {
        "champion": champion, "stage": board.stage, "star": star, "fights_per_build": int(cfg.fights), "field": len(field), "no_items": round(base, 3),
        "board": [u.champ for u in board.units],
        "single_items": [{"item": it, "win_rate": round(wr, 3), "components": list(gd.item(it).recipe or ())} for wr, it in ranked[:8]],
        "builds": [{"build": list(b), "win_rate": round(wr, 3), "components": sorted(Counter(c for it in b for c in (gd.item(it).recipe or ())).elements())} for wr, b in best],
    }  # fmt: skip


def craftable(gd, components: list[str], slots: int = 3) -> list[tuple[str, ...]]:
    """Every set of up to ``slots`` completed items that can be crafted from the components."""
    out: set[tuple[str, ...]] = set()

    def go(left: tuple[str, ...], made: tuple[str, ...]):
        if made:
            out.add(tuple(sorted(made)))
        if len(made) >= slots or len(left) < 2:
            return
        seen = set()
        for i, j in itertools.combinations(range(len(left)), 2):
            pair = tuple(sorted((left[i], left[j])))
            if pair in seen:
                continue
            seen.add(pair)
            item = gd.craft(left[i], left[j])
            if item is not None:
                go(tuple(c for k, c in enumerate(left) if k not in (i, j)), made + (item,))

    go(tuple(components), ())
    return sorted(out, key=lambda b: (-len(b), b))


def best_from_components(gd, evaluator, board: TeamSpec, field: list[TeamSpec], champion: str, components: list[str], fights: int, rng: random.Random, star: int | None = None) -> list[dict]:
    """Rank the builds craftable from ``components`` for one champion on a given board."""
    builds = [b for b in craftable(gd, components) if gd.can_hold(b)]
    rates = _rate(evaluator, [with_items(board, champion, b, star) for b in builds], field, fights, rng)
    return [{"build": list(b), "win_rate": round(wr, 3), "uses": sorted(c for it in b for c in (gd.item(it).recipe or ()))} for wr, b in sorted(zip(rates, builds), reverse=True)]
