"""Forced switches: does it pay to turn an early lineup into a given late lineup?

The logged games only show the switches the players chose to make, and scripted players never
abandon a lineup. So this replays games to the end of the early stage, copies the state, and
plays each copy out twice from the same random stream: once with every player as it was, once
with one player committed to a target lineup. The difference in that player's final placement
is what the switch is worth, and how often the target is on the final board is how reachable
it is.

The staying player keeps whatever aim it had; most scripted players aim for a trait drawn at
random, so "staying" is an average over good and bad plans, not the best alternative.
"""

from __future__ import annotations

import copy
import multiprocessing as mp
import random
import re
from collections import Counter, defaultdict

from jccgym.analysis.collect import compact, seat_bots
from jccgym.analysis.lineups import last_boards, signature


def parse_lineup(name: str) -> dict[str, int]:
    """``5心之钢+4舞者`` -> ``{"心之钢": 5, "舞者": 4}``."""
    out = {}
    for part in name.split("+"):
        m = re.fullmatch(r"(\d+)(.+)", part)
        if m:
            out[m.group(2)] = int(m.group(1))
    return out


def pick_targets(tiers: list[dict], n: int, min_games: int) -> list[str]:
    """The best ``n`` lineups of a tier list that differ in their traits.

    ``6舞者+3心之钢`` and ``5心之钢+4舞者`` ask a player to build the same two traits, so only the
    better ranked of them is kept.
    """
    out, seen = [], set()
    for r in tiers:
        key = frozenset(parse_lineup(r["lineup"]))
        if key and key not in seen and r["games"] >= min_games:
            seen.add(key)
            out.append(r["lineup"])
        if len(out) >= n:
            break
    return out


def _final(gd, game, pid: int, max_traits: int) -> tuple[dict, set[str], str]:
    """Trait counts, units and lineup name of a player's last fielded board."""
    rec = last_boards([compact(game)]).get((0, pid))
    if rec is None:
        return {}, set(), "无羁绊"
    return rec["traits"], {u[0] for u in rec["board"]}, signature(gd, rec["traits"], 1, max_traits)


def _switch_job(args) -> list[dict]:
    seed, cfg = args
    from jccgym.data import load_game_data
    from jccgym.game.bots import HeuristicBot, finish_game
    from jccgym.game.game import Game, GameRules
    from jccgym.sim.engine import SimConfig

    gd = load_game_data(cfg["data"], cfg["tables"])
    rules = GameRules.from_config({**cfg["rules"], "log_boards": True})
    bots, _kinds = seat_bots(gd, cfg["player"], seed, rules.players)
    g = finish_game(Game(gd, rules, seed=seed, sim_cfg=SimConfig.from_config(cfg["sim"])), bots, until_stage=cfg["early_stage"])
    if g.done:
        return []
    rng = random.Random(seed ^ 0x5EED)
    alive = [p.pid for p in g.players if p.alive]
    stay = finish_game(g.clone(), copy.deepcopy(bots))
    stay_places = stay.placements()
    rows = []
    for pid in rng.sample(alive, min(cfg["players_per_game"], len(alive))):
        p = g.players[pid]
        early = signature(gd, g.traits(p), 0, cfg["max_traits"])
        early_units = {u.key for _slot, u in p.board()}
        for name in cfg["targets"]:
            want = parse_lineup(name)
            branch = copy.deepcopy(bots)
            branch[pid] = HeuristicBot(seed * 8 + pid, list(want), commit=True)
            h = finish_game(g.clone(), branch)
            traits, units, late = _final(gd, h, pid, cfg["max_traits"])
            main, main_count = next(iter(want.items()))
            rows.append({"early": early, "target": name, "stay": stay_places[pid], "switch": h.placements()[pid], "late": late,
                         "reached": all(traits.get(t, 0) >= n for t, n in want.items()), "reached_main": traits.get(main, 0) >= main_count,
                         "added": sorted(units - early_units), "dropped": sorted(early_units - units)})  # fmt: skip
    return rows


def forced_switches(cfg, targets: list[str]) -> list[dict]:
    """One row per (early lineup, target lineup) with enough tries, best switch first per early lineup."""
    from omegaconf import OmegaConf

    a = cfg.analysis
    sw = a.switch
    if int(sw.games) <= 0 or not targets or str(a.player) == "policy":
        return []
    job = {"data": cfg.game.data, "tables": cfg.game.tables, "rules": OmegaConf.to_container(cfg.game.rules, resolve=True),
           "sim": OmegaConf.to_container(cfg.sim, resolve=True), "player": str(a.player), "early_stage": int(a.transition.early_stage),
           "players_per_game": int(sw.players_per_game), "targets": list(targets), "max_traits": int(a.lineup.max_traits)}  # fmt: skip
    jobs = [(int(cfg.seed) * 1_000_003 + 500_000 + i, job) for i in range(int(sw.games))]
    workers = max(1, min(int(a.workers), len(jobs)))
    if workers == 1:
        parts = [_switch_job(j) for j in jobs]
    else:
        with mp.get_context("spawn").Pool(workers) as pool:
            parts = pool.map(_switch_job, jobs, chunksize=1)
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for part in parts:
        for r in part:
            groups[(r["early"], r["target"])].append(r)
    out = []
    for (early, target), rows in groups.items():
        n = len(rows)
        if n < int(sw.min_tries):
            continue
        hit = [r for r in rows if r["reached"]]
        stay = sum(r["stay"] for r in rows) / n
        switch = sum(r["switch"] for r in rows) / n
        reach = len(hit) / n
        gain = stay - switch  # places gained by switching
        verdict = "good" if reach >= float(sw.easy_reach) and gain >= float(sw.good_gain) else "easy" if reach >= float(sw.easy_reach) and gain > -float(sw.good_gain) \
            else "costly" if reach >= float(sw.easy_reach) else "possible" if reach >= float(sw.possible_reach) else "hard"  # fmt: skip
        added, dropped = Counter(), Counter()
        for r in hit:
            added.update(r["added"])
            dropped.update(r["dropped"])
        out.append({
            "early": early, "target": target, "tries": n, "reached": round(reach, 3), "reached_main": round(sum(r["reached_main"] for r in rows) / n, 3),
            "placement_switch": round(switch, 2), "placement_stay": round(stay, 2),
            "places_gained": round(gain, 2), "top4_switch": round(sum(r["switch"] <= 4 for r in rows) / n, 3),
            "placement_when_reached": round(sum(r["switch"] for r in hit) / len(hit), 2) if hit else None, "verdict": verdict,
            "add": [k for k, c in added.most_common(6) if c / max(1, len(hit)) >= 0.4], "drop": [k for k, c in dropped.most_common(4) if c / max(1, len(hit)) >= 0.4],
        })  # fmt: skip
    out.sort(key=lambda r: (r["early"], r["placement_switch"]))
    return out
