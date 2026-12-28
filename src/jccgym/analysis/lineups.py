"""Lineups: naming them, ranking them into tiers, the winners of each stage, and transitions."""

from __future__ import annotations

from collections import Counter, defaultdict


def signature(gd, traits: dict, min_tier: int = 1, max_traits: int = 2) -> str:
    """A lineup's name from its trait counts, e.g. ``5心之钢+4护卫``.

    The strongest active traits name the lineup: non-unique traits at breakpoint index
    ``min_tier`` or higher, best first, at most ``max_traits``. A board without such a trait is
    named after its best trait at any breakpoint, or ``无羁绊`` if it has none.
    """
    rows = []
    for name, count in traits.items():
        t = gd.trait_by_name.get(name)
        if t is None or t.unique or not t.breakpoints:
            continue
        tier = t.tier(count)
        if tier >= 0:
            rows.append((tier, t.breakpoints[tier], name))
    rows.sort(key=lambda r: (-r[0], -r[1], r[2]))
    strong = [r for r in rows if r[0] >= min_tier][:max_traits]
    chosen = strong or rows[:1]
    return "+".join(f"{bp}{name}" for _tier, bp, name in chosen) if chosen else "无羁绊"


def _rows(games: list[dict]):
    """Yield ``(game index, stage, round, player record)`` for every player combat."""
    for gi, g in enumerate(games):
        for rd in g["rounds"]:
            for s in rd["players"]:
                yield gi, rd["stage"], rd["round"], s


def last_boards(games: list[dict], until_stage: int | None = None) -> dict[tuple[int, int], dict]:
    """Each player's last fielded board (up to the end of ``until_stage``), keyed by (game, pid)."""
    out: dict[tuple[int, int], dict] = {}
    for gi, stage, rnd, s in _rows(games):
        if until_stage is None or stage <= until_stage:
            out[(gi, s["pid"])] = {**s, "stage": stage, "round": rnd}
    return out


def grade(rows: list[dict], tiers) -> None:
    """Give each ranked row its tier letter.

    ``tiers.by = quantile``: the rows are already sorted best first, and each tier takes the share
    of them up to its cumulative value (S: 0.06 is the best 6%). ``tiers.by = placement``: a row
    gets the first tier whose value its adjusted average placement does not exceed.
    """
    levels = dict(tiers.levels)
    names = list(levels)
    for i, r in enumerate(rows):
        x = (i + 0.5) / len(rows) if str(tiers.by) == "quantile" else r["adj_placement"]
        r["tier"] = next((n for n in names if x <= float(levels[n])), names[-1])


def _held_together(gd, by_frequency: list[str], slots: int = 3) -> list[str]:
    """The most often held items that one unit can hold at once (秘法手套 fills all three slots)."""
    out: list[str] = []
    for name in by_frequency:
        if gd.can_hold(out + [name], slots):
            out.append(name)
        if gd.slots_used(out) >= slots:
            break
    return out


def tier_list(gd, games: list[dict], cfg) -> list[dict]:
    """Final lineups ranked by average placement, with a tier letter each."""
    lu = cfg.lineup
    finals = last_boards(games)
    stats: dict[str, dict] = defaultdict(lambda: {"placements": [], "units": Counter(), "items": defaultdict(Counter), "damage": Counter(), "wins": 0, "fights": 0})
    fight = defaultdict(lambda: [0, 0])
    for gi, _stage, _rnd, s in _rows(games):
        f = fight[(gi, s["pid"])]
        f[0] += s["result"] == "win"
        f[1] += 1
    for (gi, pid), s in finals.items():
        placement = games[gi]["placements"][pid]
        sig = signature(gd, s["traits"], int(lu.min_tier), int(lu.max_traits))
        st = stats[sig]
        st["placements"].append(placement)
        st["wins"] += fight[(gi, pid)][0]
        st["fights"] += fight[(gi, pid)][1]
        for key, _star, items, _hex, damage, _taken in s["board"]:
            st["units"][key] += 1
            st["damage"][key] += damage
            for it in items:
                if gd.item(it).category != "component":
                    st["items"][key][it] += 1
    out = []
    prior = float(lu.prior_games)
    mean_place = (len(next(iter(games))["placements"]) + 1) / 2 if games else 4.5
    for sig, st in stats.items():
        n = len(st["placements"])
        if n < int(lu.min_games):
            continue
        avg = sum(st["placements"]) / n
        core = [k for k, c in st["units"].most_common(10) if c / n >= 0.5]
        # the carry: among the units most games field, the one that deals the most damage per fight
        carry = max(core, key=lambda k: st["damage"][k] / st["units"][k], default=None)
        out.append({
            "lineup": sig, "tier": "", "games": n, "avg_placement": round(avg, 2),
            "adj_placement": round((sum(st["placements"]) + mean_place * prior) / (n + prior), 2),
            "top4": round(sum(p <= 4 for p in st["placements"]) / n, 3), "first": round(sum(p == 1 for p in st["placements"]) / n, 3),
            "fight_win_rate": round(st["wins"] / max(1, st["fights"]), 3), "core_units": core,
            "main_carry": carry, "carry_items": _held_together(gd, [it for it, _c in st["items"][carry].most_common()]) if carry else [],
        })  # fmt: skip
    out.sort(key=lambda r: r["adj_placement"])
    grade(out, cfg.tiers)
    return out


def stage_winners(gd, games: list[dict], cfg) -> dict[int, list[dict]]:
    """For each stage: the lineups fielded in it, ranked by the share of their fights they won."""
    lu = cfg.lineup
    acc: dict[int, dict[str, list]] = defaultdict(lambda: defaultdict(lambda: [0, 0, 0.0, Counter()]))
    last = max(int(s) for s in cfg.stages)
    for _gi, stage, _rnd, s in _rows(games):
        if stage < min(int(x) for x in cfg.stages):
            continue
        st = min(stage, last)  # the last listed stage stands for itself and everything later
        sig = signature(gd, s["traits"], 0 if st <= 2 else int(lu.min_tier), int(lu.max_traits))
        a = acc[st][sig]
        a[0] += s["result"] == "win"
        a[1] += 1
        a[2] += s["lost"]
        for key, *_ in s["board"]:
            a[3][key] += 1
    out: dict[int, list[dict]] = {}
    for st in sorted(acc):
        rows = []
        for sig, (wins, fights, lost, units) in acc[st].items():
            if fights < int(lu.min_games) * 2:
                continue
            rows.append({"lineup": sig, "fights": fights, "win_rate": round(wins / fights, 3), "hp_lost_per_round": round(lost / fights, 2),
                         "common_units": [k for k, c in units.most_common(8) if c / fights >= 0.4]})  # fmt: skip
        rows.sort(key=lambda r: -r["win_rate"])
        out[st] = rows
    return out


def transitions(gd, games: list[dict], cfg) -> list[dict]:
    """What early lineups turn into, how (units dropped and added), and how those games end."""
    lu, tr = cfg.lineup, cfg.transition
    early = last_boards(games, int(tr.early_stage))
    late = last_boards(games, int(tr.late_stage))
    groups: dict[tuple[str, str], dict] = defaultdict(lambda: {"placements": [], "kept": [], "added": Counter(), "dropped": Counter(), "levels": []})
    early_total: Counter = Counter()
    for key, e in early.items():
        gi, pid = key
        l = late.get(key)  # noqa: E741
        if l is None:
            continue
        a = signature(gd, e["traits"], 0, int(lu.max_traits))
        b = signature(gd, l["traits"], int(lu.min_tier), int(lu.max_traits))
        early_total[a] += 1
        g = groups[(a, b)]
        g["placements"].append(games[gi]["placements"][pid])
        eu, lunits = {u[0] for u in e["board"]}, {u[0] for u in l["board"]}
        g["kept"].append(len(eu & lunits) / max(1, len(eu)))
        g["added"].update(lunits - eu)
        g["dropped"].update(eu - lunits)
        g["levels"].append((e["level"], l["level"]))
    out = []
    for (a, b), g in groups.items():
        n = len(g["placements"])
        if n < int(tr.min_games):
            continue
        kept = sum(g["kept"]) / n
        out.append({
            "early": a, "late": b, "games": n, "share_of_early": round(n / early_total[a], 3), "avg_placement": round(sum(g["placements"]) / n, 2),
            "top4": round(sum(p <= 4 for p in g["placements"]) / n, 3), "units_kept": round(kept, 2),
            "ease": "easy" if kept >= 0.6 else "moderate" if kept >= 0.35 else "rebuild",
            "add": [k for k, c in g["added"].most_common(5) if c / n >= 0.3], "drop": [k for k, c in g["dropped"].most_common(5) if c / n >= 0.3],
            "level_early": round(sum(x for x, _ in g["levels"]) / n, 1), "level_late": round(sum(y for _, y in g["levels"]) / n, 1),
        })  # fmt: skip
    out.sort(key=lambda r: (r["early"], r["avg_placement"]))
    return out
