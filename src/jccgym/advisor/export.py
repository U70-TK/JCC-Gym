"""Decisions with measured option values, for training a Jev-style advisor.

A row is one decision of one player: the game state as text, the options, and for each option
what happened when the game was played on from there (``rollouts_per_option`` times, every seat
played by the scripted player): average placement and the share of top-four finishes.

The rows are written as parquet in the layout of verl's example datasets (``data_source``,
``prompt``, ``ability``, ``reward_model``, ``extra_info``) next to ``reward.py``, whose
``compute_score`` is the matching reward function. verl is not a dependency of this project
and the export has not been run through it here.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import random
import shutil
import time
from pathlib import Path

from jccgym.game import actions as A

LETTERS = "ABCDEFGHIJKLMNOP"


def _unit(gd, u) -> str:
    c = gd.champion(u.key)
    items = f" [{' '.join(u.items)}]" if u.items else ""
    return f"{c.name}{'★' * u.star}{items}"


def describe_state(game, pid: int) -> str:
    """The state a player decides in, as text (names are the game's Chinese names)."""
    gd, p = game.gd, game.players[pid]
    need = gd.xp_to_next(p.level)
    lines = [
        f"Round {game.label()} ({game.kind}). Level {p.level}" + (f" ({int(p.xp)}/{need} xp)" if need else " (max)")
        + f", {int(p.gold)} gold, {int(p.hp)} health, " + (f"{p.streak}-win streak" if p.streak > 0 else f"{-p.streak}-loss streak" if p.streak < 0 else "no streak") + ".",
        f"Board ({len(p.board())}/{game.board_cap(p)}): " + (", ".join(_unit(gd, u) for _i, u in p.board()) or "empty"),
        "Bench: " + (", ".join(_unit(gd, u) for _i, u in p.bench()) or "empty"),
        "Items not equipped: " + (", ".join(p.items) or "none"),
        "Shop: " + (", ".join(f"{gd.champion(k).name}({gd.champion(k).cost})" for k in p.shop if k) or "empty"),
    ]  # fmt: skip
    tiers = game.trait_tiers(p)
    active = [f"{name} {n}" for name, n in sorted(game.traits(p).items(), key=lambda kv: -kv[1]) if tiers[name] >= 0]
    lines.append("Active traits: " + (", ".join(active) or "none"))
    if p.augments:
        lines.append("Augments: " + ", ".join(gd.augment_by_key[k].name for k in p.augments if k in gd.augment_by_key))
    others = []
    for q in sorted((q for q in game.players if q.alive and q.pid != pid), key=lambda q: -q.hp):
        qt = game.trait_tiers(q)
        top = sorted(((n, name) for name, n in game.traits(q).items() if qt[name] >= 0), reverse=True)[:3]
        others.append(f"{int(q.hp)} health, level {q.level}, " + ("+".join(f"{n}{name}" for n, name in top) or "no traits"))
    lines.append("Opponents: " + "; ".join(others))
    lines += describe_memory(game, pid)
    return "\n".join(lines)


def describe_memory(game, pid: int, rounds: int = 5) -> list[str]:
    """What the player remembers (``jccgym.game.memory``): the last rounds and this round's actions."""
    gd, mem = game.gd, game.players[pid].memory
    name = lambda key: gd.champion(key).name if key in game.cost else str(key)  # noqa: E731
    lines = []
    past = []
    for r in mem.rounds[-rounds:]:
        what = {"win": "won", "loss": f"lost {r.lost:.0f} health", "draw": "drew", "pve": "monsters", "carousel": "carousel"}[r.result]
        bought = f", bought {' '.join(name(k) for k in r.bought[:4])}" if r.bought else ""
        past.append(f"{r.stage}-{r.round} {what}{f', {r.rerolls} refreshes' if r.rerolls else ''}{bought}")
    if past:
        lines.append("Earlier rounds: " + "; ".join(past))
    done = []
    for action, objects in mem.actions:
        kind = A.decode(action)[0]
        done.append(f"{kind} {' '.join(name(n) if k == 'c' else str(n) for k, n in objects)}".strip())
    if done:
        lines.append("Done this round: " + ", ".join(done))
    return lines


def describe_option(game, pid: int, action: int) -> str:
    gd, p = game.gd, game.players[pid]
    kind, a, _b = A.decode(action)
    if kind == "choose" and p.pending:
        ch = p.pending[0]
        opt = ch.options[a]
        if ch.kind == "augment":
            aug = gd.augment_by_key[opt]
            return f"Augment {aug.name} ({aug.tier}): {aug.desc}"
        if ch.kind == "item":
            return f"Item {opt}: {gd.item(opt).desc}" if opt in gd.item_by_name else f"Item {opt}"
        if ch.kind == "unit":
            c = gd.champion(opt)
            return f"Champion {c.name} (cost {c.cost}; {' '.join(c.traits)})"
        if ch.kind == "carousel":
            c = gd.champion(opt[0])
            return f"Carousel: {c.name} (cost {c.cost}; {' '.join(c.traits)}) holding {opt[1]}"
        return f"Option: {opt}"
    return {"pass": "Keep the gold and end the turn", "reroll": "Refresh the shop", "buy_xp": "Buy experience"}.get(kind, A.describe(action))


def options_at(game, pid: int, max_options: int) -> tuple[str, list[int]]:
    """The kind of decision the player faces and the actions that are its options ("" if none worth asking)."""
    p = game.players[pid]
    m = game.mask(pid)
    if p.pending:
        acts = [A.CHOOSE + k for k in range(A.N_CHOOSE) if m[A.CHOOSE + k]][:max_options]
        return (p.pending[0].kind, acts) if len(acts) >= 2 else ("", [])
    acts = [a for a in (A.BUY_XP, A.REROLL, A.PASS) if m[a]]
    return ("economy", acts) if len(acts) >= 2 else ("", [])


def measure(game, pid: int, action: int, targets: list, rollouts: int, seed: int) -> dict:
    """Play on from ``game`` after ``action``; every seat is the scripted player afterwards."""
    from jccgym.game.bots import finish_game, make_bot

    places = []
    for k in range(rollouts):
        g = game.clone()
        g.rng.seed(seed * 7919 + k)
        g.act(pid, action)
        bots = [make_bot("heuristic", seed * 131 + k * 17 + i, targets[i]) for i in range(len(g.players))]
        places.append(finish_game(g, bots).placements()[pid])
    return {"avg_placement": sum(places) / len(places), "top4": sum(x <= 4 for x in places) / len(places)}


def _rows(args) -> list[dict]:
    index, n_rows, seed, cfg = args
    from jccgym.data import load_game_data
    from jccgym.game.bots import make_bot
    from jccgym.game.game import Game, GameRules
    from jccgym.sim.engine import SimConfig

    gd = load_game_data(cfg["data"], cfg["tables"])
    rules = GameRules.from_config({**cfg["rules"], "log_boards": False})
    sim_cfg = SimConfig.from_config(cfg["sim"])
    rng = random.Random(seed)
    traits = [t.name for t in gd.traits if not t.unique]
    rows: list[dict] = []
    game_no = 0
    while len(rows) < n_rows:
        game_no += 1
        targets = [rng.choice(traits) if rng.random() < 0.8 else None for _ in range(rules.players)]
        bots = [make_bot("heuristic", rng.getrandbits(30), targets[i]) for i in range(rules.players)]
        g = Game(gd, rules, seed=seed * 1013 + game_no, sim_cfg=sim_cfg)
        while not g.done and len(rows) < n_rows:
            for p in g.players:
                guard = 0
                asked_economy = False
                while p.alive and not p.passed and not g.done:
                    kind, acts = options_at(g, p.pid, cfg["max_options"])
                    if kind and not (kind == "economy" and asked_economy) and rng.random() < cfg["sample"].get(kind, 0.0) and len(rows) < n_rows:
                        asked_economy = asked_economy or kind == "economy"
                        res = [measure(g, p.pid, a, targets, cfg["rollouts"], rng.getrandbits(30)) for a in acts]
                        letters = list(LETTERS[: len(acts)])
                        text = (
                            "You are playing 金铲铲之战 (season 棱彩音乐盛典).\n" + describe_state(g, p.pid) + "\n\nOptions:\n"
                            + "\n".join(f"{letter}. {describe_option(g, p.pid, a)}" for letter, a in zip(letters, acts))
                            + "\n\nWhich option gives the best chance of finishing in the top four? Reply with `Answer: <letter>`."
                        )  # fmt: skip
                        values = {letter: r["top4"] + (8 - r["avg_placement"]) / 1000.0 for letter, r in zip(letters, res)}  # top-4 share; average placement breaks ties
                        rows.append({
                            "data_source": "jccgym/advisor", "prompt": [{"role": "user", "content": text}], "ability": f"jcc/{kind}",
                            "reward_model": {"style": "rule", "ground_truth": json.dumps({"values": values, "best": max(values, key=values.get)})},
                            "extra_info": {"index": index * 1_000_000 + len(rows), "round": g.label(), "kind": kind, "rollouts": cfg["rollouts"],
                                           "top4": json.dumps({letter: r["top4"] for letter, r in zip(letters, res)}),
                                           "avg_placement": json.dumps({letter: round(r["avg_placement"], 3) for letter, r in zip(letters, res)})},
                        })  # fmt: skip
                    if not g.act(p.pid, bots[p.pid].act(g, p.pid)):
                        guard += 1
                    guard += 1
                    if guard > 200:
                        p.passed = True
            if g.all_passed():
                g.resolve_round()
    return rows


def export(cfg) -> dict:
    """Write ``train.parquet``, ``test.parquet`` and ``reward.py`` to ``cfg.advisor.out``."""
    from datasets import Dataset
    from omegaconf import OmegaConf

    a = cfg.advisor
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    job = {"data": cfg.game.data, "tables": cfg.game.tables, "rules": OmegaConf.to_container(cfg.game.rules, resolve=True),
           "sim": OmegaConf.to_container(cfg.sim, resolve=True), "max_options": int(a.max_options), "rollouts": int(a.rollouts_per_option),
           "sample": {k: float(v) for k, v in dict(a.sample).items()}}  # fmt: skip
    workers = max(1, min(int(a.workers), int(a.decisions)))
    per = -(-int(a.decisions) // workers)
    jobs = [(i, per, int(cfg.seed) * 6007 + i + 1, job) for i in range(workers)]
    t0 = time.perf_counter()
    if workers == 1:
        parts = [_rows(j) for j in jobs]
    else:
        with mp.get_context("spawn").Pool(workers) as pool:
            parts = pool.map(_rows, jobs, chunksize=1)
    rows = [r for part in parts for r in part][: int(a.decisions)]
    random.Random(int(cfg.seed)).shuffle(rows)
    n_test = max(1, int(len(rows) * float(a.test_fraction)))
    Dataset.from_list(rows[n_test:]).to_parquet(str(out / "train.parquet"))
    Dataset.from_list(rows[:n_test]).to_parquet(str(out / "test.parquet"))
    shutil.copyfile(Path(__file__).with_name("reward.py"), out / "reward.py")
    kinds: dict[str, int] = {}
    for r in rows:
        kinds[r["extra_info"]["kind"]] = kinds.get(r["extra_info"]["kind"], 0) + 1
    summary = {"rows": len(rows), "train": len(rows) - n_test, "test": n_test, "by_kind": kinds, "seconds": round(time.perf_counter() - t0, 1), "out": str(out)}
    with open(out / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    return summary
