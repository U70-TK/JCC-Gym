"""The meta report: lineup tiers, winners per stage, transitions, items. Written as JSON and Markdown."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

from jccgym.analysis import items as items_mod
from jccgym.analysis import lineups, switches
from jccgym.analysis.collect import collect_games, load_games, save_games


def _table(headers: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _top_per(rows: list[dict], key: str, n: int, size: str = "games", best=None) -> list[dict]:
    """``n`` rows of each group, groups ordered by their size (the sum of ``size``).

    Within a group the rows with the largest ``size`` are kept, or the first by ``best`` if given.
    """
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(r[key], []).append(r)
    ordered = sorted(groups.values(), key=lambda g: -sum(r[size] for r in g))
    return [r for g in ordered for r in sorted(g, key=best or (lambda r: -r[size]))[:n]]


def to_markdown(rep: dict) -> str:
    m = rep["meta"]
    md = [
        "# JinChanChan lineup report",
        "",
        f"Patch {m['patch']}. {m['games']} simulated games played by `{m['player']}` players. "
        "Rankings describe this simulated field, not the live ladder: they are as good as the simulator and the players in it.",
        "",
        "## Lineup tiers",
        "",
        "A lineup is named after its strongest traits on a player's last board. Ranked by average final placement (1 is best), "
        "pulled toward the lobby average for lineups seen in few games (the \"Adjusted\" column). "
        "The carry is the commonly fielded unit that deals the most damage per fight, with the items it most often held.",
        "",
        _table(["Tier", "Lineup", "Games", "Avg place", "Adjusted", "Top 4", "1st", "Fights won", "Core units", "Carry and items"],
               [[r["tier"], r["lineup"], r["games"], r["avg_placement"], r["adj_placement"], f"{r['top4']:.0%}", f"{r['first']:.0%}", f"{r['fight_win_rate']:.0%}",
                 " ".join(r["core_units"]), f"{r['main_carry'] or ''}: {' + '.join(r['carry_items'])}"] for r in rep["tiers"]]),
    ]  # fmt: skip
    md += ["", "## Strongest lineups by stage", "", "Share of player combats won while fielding the lineup during that stage."]
    for stage, rows in rep["stages"].items():
        md += ["", f"### Stage {stage}", "", _table(["Lineup", "Fights", "Won", "Health lost per round", "Common units"],
               [[r["lineup"], r["fights"], f"{r['win_rate']:.0%}", r["hp_lost_per_round"], " ".join(r["common_units"])] for r in rows[:12]])]  # fmt: skip
    t = m["transition"]
    md += ["", "## Transitions", "",
           f"What the lineup held at the end of stage {t['early_stage']} had become by the end of stage {t['late_stage']}. "
           "\"Units kept\" is the share of the early board still fielded; easy means 60% or more.", "",
           "The three most common outcomes of each early lineup are listed; report.json has all of them.", "",
           _table(["Early lineup", "Late lineup", "Games", "Share", "Avg place", "Top 4", "Units kept", "Switch", "Add", "Drop", "Level"],
                  [[r["early"], r["late"], r["games"], f"{r['share_of_early']:.0%}", r["avg_placement"], f"{r['top4']:.0%}", f"{r['units_kept']:.0%}", r["ease"],
                    " ".join(r["add"]), " ".join(r["drop"]), f"{r['level_early']}→{r['level_late']}"] for r in _top_per(rep["transitions"], "early", 3)])]  # fmt: skip
    if rep.get("switches"):
        md += ["", "## Forced switches", "",
               f"Games copied at the end of stage {t['early_stage']} and played out twice from the same random stream: as they were, and with one player committed "
               "to the target lineup. \"Reached\" is the share of tries that ended on the whole target (\"Main trait\": on its first trait at least); "
               "\"Places gained\" is the staying placement minus the switching one (positive: switching did better). Units to add and drop are those of the tries "
               "that reached the target. A staying scripted player keeps its own aim, which is often a trait drawn at random, so gains are measured against an average plan.", "",
               "The three best targets of each early lineup are listed; report.json has all of them.", "",
               _table(["Early lineup", "Target", "Tries", "Reached", "Main trait", "Place if switching", "If staying", "Places gained", "Top 4", "Place when reached", "Verdict", "Add", "Drop"],
                      [[r["early"], r["target"], r["tries"], f"{r['reached']:.0%}", f"{r['reached_main']:.0%}", r["placement_switch"], r["placement_stay"], f"{r['places_gained']:+.2f}", f"{r['top4_switch']:.0%}",
                        r["placement_when_reached"] if r["placement_when_reached"] is not None else "", r["verdict"], " ".join(r["add"]), " ".join(r["drop"])]
                       for r in _top_per(rep["switches"], "early", 3, size="tries", best=lambda r: r["placement_switch"])])]  # fmt: skip
    if rep.get("builds"):
        md += ["", "## Best items per champion (controlled fights)", "",
               "Each champion on a board that fielded it, with only its items changed, against a fixed field of boards from the same stage.", "",
               _table(["Champion", "No items", "Best build", "Won", "Components", "Best single items"],
                      [[b["champion"], f"{b['no_items']:.0%}", " + ".join(b["builds"][0]["build"]) if b["builds"] else "", f"{b['builds'][0]['win_rate']:.0%}" if b["builds"] else "",
                        " ".join(b["builds"][0]["components"]) if b["builds"] else "", ", ".join(f"{s['item']} {s['win_rate']:.0%}" for s in b["single_items"][:3])] for b in rep["builds"]])]  # fmt: skip
    md += ["", "## Items seen in the games", "",
           "From the logged fights. \"Lift\" is the change in the champion's fight win share when it holds the item; it is a correlation.", "",
           _table(["Champion", "Fights", "Won", "Items with the highest lift", "Most successful full builds"],
                  [[k, v["fights"], f"{v['win_rate']:.0%}", ", ".join(f"{i['item']} {i['lift']:+.0%}" for i in v["items"][:3]),
                    "; ".join(f"{' + '.join(b['build'])} {b['win_rate']:.0%}" for b in v["builds"][:2])] for k, v in sorted(rep["logged_items"].items(), key=lambda kv: -kv[1]["fights"])])]  # fmt: skip
    return "\n".join(md) + "\n"


def build(cfg, games: list[dict] | None = None, champions: list[str] | None = None) -> dict:
    """Play the games (unless given), compute every table, write ``report.json`` and ``report.md``."""
    from jccgym.data import load_game_data
    from jccgym.envs.evaluator import FightEvaluator
    from jccgym.sim.engine import SimConfig

    a = cfg.analysis
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    gd = load_game_data(cfg.game.data, cfg.game.tables)
    t0 = time.perf_counter()
    if games is None:
        cache = out / "games.jsonl.gz"
        if cache.is_file() and a.get("reuse_games", False):
            games = load_games(cache)
        else:
            games = collect_games(cfg)
            save_games(games, cache)
    rep = {
        "meta": {"patch": gd.patch, "games": len(games), "player": str(a.player), "collect_seconds": round(time.perf_counter() - t0, 1),
                 "transition": {"early_stage": int(a.transition.early_stage), "late_stage": int(a.transition.late_stage)}},
        "tiers": lineups.tier_list(gd, games, a),
        "stages": {str(k): v for k, v in lineups.stage_winners(gd, games, a).items()},
        "transitions": lineups.transitions(gd, games, a),
        "logged_items": items_mod.logged_items(games, int(a["items"].min_fights)),
        "builds": [],
    }  # fmt: skip
    rep["switches"] = switches.forced_switches(cfg, switches.pick_targets(rep["tiers"], int(a.switch.targets), int(a.switch.target_min_games)))
    earlier = out / "report.json"
    if a.get("reuse_builds", False) and earlier.is_file():
        with open(earlier, encoding="utf-8") as fh:
            rep["builds"] = json.load(fh).get("builds", [])
    elif int(a["items"].fights) > 0:
        rng = random.Random(int(cfg.seed))
        ev = FightEvaluator(gd, SimConfig.from_config(cfg.sim), int(a.workers), cfg.game.data, cfg.game.tables)
        try:
            seen = {u[0] for g in games for rd in g["rounds"] for s in rd["players"] for u in s["board"]}
            for champ in champions or sorted((c.key for c in gd.roster if c.key in seen), key=lambda k: (gd.champion(k).cost, k)):
                res = items_mod.best_builds(gd, ev, games, champ, a["items"], rng)
                if res is not None:
                    rep["builds"].append(res)
        finally:
            ev.close()
    rep["meta"]["seconds"] = round(time.perf_counter() - t0, 1)
    with open(out / "report.json", "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1)
    with open(out / "report.md", "w", encoding="utf-8") as fh:
        fh.write(to_markdown(rep))
    track(cfg, rep, out)
    return rep


def track(cfg, rep: dict, out) -> None:
    """Upload the report's tables to the tracking run (nothing happens when tracking is off)."""
    from jccgym import tracking

    tracker = tracking.start(cfg, "report", out, gpus=[])
    if not tracker.on:
        return
    try:
        tracker.summary({"games": rep["meta"]["games"], "player": rep["meta"]["player"], "patch": str(rep["meta"]["patch"]),
                         "lineups": len(rep["tiers"]), "seconds": rep["meta"]["seconds"]})  # fmt: skip
        tracker.table("tiers", rep["tiers"])
        tracker.table("stage_winners", [{"stage": stage, **r} for stage, rows in rep["stages"].items() for r in rows])
        tracker.table("transitions", rep["transitions"])
        tracker.table("forced_switches", rep.get("switches") or [])
        tracker.table("item_builds", [{"champion": b.get("champion"), "star": b.get("star"), "stage": b.get("stage"),
                                       "best_build": " + ".join(b["builds"][0]["build"]) if b.get("builds") else "",
                                       "win_rate": b["builds"][0]["win_rate"] if b.get("builds") else None,
                                       "components": " ".join(b["builds"][0]["components"]) if b.get("builds") else "",
                                       "single_items": ", ".join(f"{s['item']} {s['win_rate']:.0%}" for s in b.get("single_items", [])[:5])}
                                      for b in rep["builds"]])  # fmt: skip
    finally:
        tracker.finish()
