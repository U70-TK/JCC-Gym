"""Authoring aids: print the official text and compiled values of entities, and report coverage.

    python -m jccgym.content.tools skills --cost 1
    python -m jccgym.content.tools items --category artifact
    python -m jccgym.content.tools traits
    python -m jccgym.content.tools augments --grep 护甲
    python -m jccgym.content.tools coverage
    python -m jccgym.content.tools smoke skills --cost 2      run them in fights, report crashes
    python -m jccgym.content.tools smoke items --category artifact
    python -m jccgym.content.tools smoke augments --file keys.txt   only the augments listed in a file
    python -m jccgym.content.tools play --augments 飞升 --games 2    whole random games with an augment
"""

from __future__ import annotations

import argparse

from jccgym.data import load_game_data


def _fmt_var(var) -> str:
    if var.ratio_of:
        return f"{var.ratio:g} x [{var.ratio_of}]"
    parts = []
    for name in ("ad", "ap", "const", "hp_pct", "res_pct", "adaptive"):
        vals = getattr(var, name)
        if any(vals):
            parts.append(f"{name}={'/'.join(f'{v:g}' for v in vals)}")
    if var.as_scale:
        parts.append(f"as_scale={var.as_scale:g}")
    return " + ".join(parts) + (" (percent)" if var.percent else "")


def show_skills(cost: int | None, grep: str | None, special: bool = False) -> None:
    gd = load_game_data()
    for c in gd.champions:
        if c.special != special or (cost is not None and c.cost != cost) or (grep and grep not in c.key + c.skill_desc):
            continue
        print(f"## {c.key}  cost {c.cost}  {c.role}/{c.damage_type}  range {c.attack_range}  mana {c.mana_start:g}/{c.mana_max:g}")
        print(f"   hp {'/'.join(f'{v:g}' for v in c.hp)}  ad {'/'.join(f'{v:g}' for v in c.ad)}  as {c.attack_speed:g}  armor {c.armor:g}  mr {c.mr:g}  traits {', '.join(c.traits)}")
        print(f"   skill {c.skill_name}: {c.skill_desc}".replace("\n", "\n      "))
        print(f"   desc numbers (1 star): {c.desc_nums()}")
        for label, var in c.vars.items():
            print(f"   v[{label!r}] = {_fmt_var(var)}")
        for note in gd.formula_notes.get(c.key, ()):
            print(f"   note: {note}")
        print()


def show_items(category: str | None, grep: str | None) -> None:
    gd = load_game_data()
    for i in gd.items:
        if (category and i.category != category) or (grep and grep not in i.name + i.desc):
            continue
        extra = f" base={i.base_item}" if i.base_item else ""
        extra += f" trait={i.grants_trait}" if i.grants_trait else ""
        print(f"## {i.name} [{i.category}]{extra}\n   stats {i.stats}\n   {i.desc}".replace("\n", "\n   ") + f"\n   n = {i.desc_nums()}\n")


def show_traits(grep: str | None) -> None:
    gd = load_game_data()
    for t in gd.traits:
        if grep and grep not in t.name + t.desc:
            continue
        print(f"## {t.name} [{t.kind}{' unique' if t.unique else ''}] members: {', '.join(t.members)}")
        print(f"   {t.desc}".replace("\n", "\n   "))
        for i, (bp, eff) in enumerate(zip(t.breakpoints, t.effects)):
            print(f"   tier {i} at {bp}: {eff}".replace("\n", " / ") + f"   -> n = {t.tier_nums(i)}")
        print()


def _keys_in(path: str | None) -> set[str] | None:
    if not path:
        return None
    with open(path, encoding="utf-8") as fh:
        return {line.split("|")[0].strip() for line in fh if line.strip() and not line.startswith("#")}


def show_augments(tier: str | None, grep: str | None, only: set[str] | None = None) -> None:
    gd = load_game_data()
    for a in gd.augments:
        if (tier and a.tier != tier) or (grep and grep not in a.name + a.desc) or (only is not None and a.key not in only):
            continue
        print(f"## {a.name} [{a.tier}] key={a.key}\n   {a.desc}".replace("\n", "\n   ") + f"\n   n = {a.desc_nums()}\n")


def coverage() -> dict:
    """Which entities have executable effects, which are declared effect-free, which are missing."""
    from jccgym.content import REGISTRY as reg

    gd = load_game_data()
    out: dict = {}
    champs = gd.roster
    done = [c.key for c in champs if c.key in reg.skills or c.key in reg.passives]
    out["skills"] = {"total": len(champs), "done": len(done), "missing": [c.key for c in champs if c.key not in done], "approximated": sorted(k for k in reg.notes["skill"] if k in done)}
    items = [i for i in gd.items if i.category != "consumable"]
    have = lambda i: i.category == "emblem" or i.name in reg.items or (i.base_item and i.base_item in reg.items) or i.name in reg.no_effect["item"] or (i.base_item and i.base_item in reg.no_effect["item"])  # noqa: E731
    out["items"] = {"total": len(items), "done": sum(1 for i in items if have(i)), "missing": [i.name for i in items if not have(i)], "approximated": sorted(reg.notes["item"])}
    have_t = lambda t: t.name in reg.traits or t.name in reg.no_effect["trait"]  # noqa: E731
    out["traits"] = {"total": len(gd.traits), "done": sum(1 for t in gd.traits if have_t(t)), "missing": [t.name for t in gd.traits if not have_t(t)], "approximated": sorted(reg.notes["trait"])}
    hooked = {name for table in reg.game_hooks.values() for name in table}
    have_a = lambda a: bool({a.key, a.name} & (reg.augments.keys() | reg.no_effect["augment"].keys() | hooked))  # noqa: E731
    out["augments"] = {"total": len(gd.augments), "done": sum(1 for a in gd.augments if have_a(a)), "missing": sorted({a.name for a in gd.augments if not have_a(a)}), "approximated": sorted(reg.notes["augment"])}
    return out


def _random_team(gd, rng, size: int, stage: int, exclude=()):
    from jccgym.sim import TeamSpec, UnitSpec

    pool = [c for c in gd.roster if c.key not in exclude]
    picks = rng.sample(pool, size)
    hexes = rng.sample(range(28), size)
    return TeamSpec(units=[UnitSpec(c.key, rng.choice((1, 2)), (), h) for c, h in zip(picks, hexes)], stage=stage, level=size)


def smoke(what: str, cost: int | None, category: str | None, grep: str | None, fights: int = 6, verbose: bool = False, only: set[str] | None = None) -> int:
    """Run every selected entity in real fights and report crashes and basic output numbers."""
    import random
    import traceback

    from jccgym.sim import Combat, TeamSpec, UnitSpec

    gd = load_game_data()
    rng = random.Random(0)
    failures = 0

    def run(label: str, build) -> None:
        nonlocal failures
        agg = {"casts": 0, "skill": 0.0, "damage": 0.0, "healed": 0.0, "shielded": 0.0, "wins": 0}
        for i in range(fights):
            try:
                team0, team1, focus = build(i)
                sim = Combat(gd, team0, team1, seed=i)
                res = sim.run()
            except Exception:
                failures += 1
                tb = traceback.format_exc().strip().splitlines()
                print(f"FAIL {label}: {tb[-1]}")
                for line in tb[-7:-1]:
                    print("      " + line)
                return
            agg["wins"] += res.winner == 0
            for s in res.unit_stats:
                if s["team"] == 0 and (focus is None or s["key"] == focus):
                    for k in ("casts", "skill", "damage", "healed", "shielded"):
                        agg[k] += s[k]
        if verbose or what == "skills":
            print(f"ok   {label}: casts {agg['casts'] / fights:.1f}  skill dmg {agg['skill'] / fights:.0f}  all dmg {agg['damage'] / fights:.0f}  heal {agg['healed'] / fights:.0f}  shield {agg['shielded'] / fights:.0f}  wins {agg['wins']}/{fights}")

    if what in ("skills", "special"):
        for c in gd.champions:
            if c.special != (what == "special") or (cost is not None and c.cost != cost) or (grep and grep not in c.key):
                continue
            for star, items in ((1, ()), (2, ("蓝霸符", "朔极之矛")), (3, ("蓝霸符", "蓝霸符", "无尽之刃"))):
                def build(i, c=c, star=star, items=items):
                    r = random.Random(i * 7919 + star)
                    allies = _random_team(gd, r, 4, 4, exclude=(c.key,))
                    hexes = {u.hex for u in allies.units}
                    spot = next(h for h in ([3, 2, 4] if c.attack_range <= 1 else [24, 23, 25, 22, 26]) + list(range(28)) if h not in hexes)
                    flags = {"本命": 1} if i % 2 else {}
                    allies.units.append(UnitSpec(c.key, star, items, spot, flags=flags))
                    return allies, _random_team(gd, r, 5, 4), c.key
                if c.special:
                    continue
                run(f"{c.key} {star}-star{' +items' if items else ''}", build)
    elif what == "items":
        for it in gd.items:
            if it.category == "consumable" or (category and it.category != category) or (grep and grep not in it.name):
                continue
            def build(i, it=it):
                r = random.Random(i * 104729)
                allies = _random_team(gd, r, 5, 4)
                carrier = allies.units[i % 5]
                carrier.items = (it.name,) if i % 2 else (it.name, "蓝霸符")
                carrier.star = 2
                return allies, _random_team(gd, r, 5, 4), carrier.champ
            run(it.name, build)
    elif what == "traits":
        for t in gd.traits:
            if grep and grep not in t.name:
                continue
            tiers = range(len(t.breakpoints)) if t.breakpoints else [0]
            for tier in tiers:
                def build(i, t=t, tier=tier):
                    r = random.Random(i * 1299709 + tier)
                    need = t.breakpoints[tier] if t.breakpoints else 1
                    members = list(t.members)
                    r.shuffle(members)
                    members = members[: max(1, min(need, len(members)))]
                    others = _random_team(gd, r, max(1, 7 - len(members)), 4, exclude=tuple(members))
                    used = {u.hex for u in others.units}
                    free = [h for h in range(28) if h not in used]
                    r.shuffle(free)
                    for k, h in zip(members, free):
                        others.units.append(UnitSpec(k, 2, (), h, flags={"本命": 1} if i % 2 else {}))
                    others.ctx = {"trait_bonus": {t.name: max(0, need - len(members))}}
                    return others, _random_team(gd, r, 7, 4), None
                run(f"{t.name} tier {tier}", build)
    elif what == "augments":
        for a in gd.augments:
            if (grep and grep not in a.name + a.desc) or (only is not None and a.key not in only):
                continue
            def build(i, a=a):
                r = random.Random(i * 15485863)
                allies = _random_team(gd, r, 6, 4)
                allies.augments = (a.key,)
                allies.stage = 2 + i % 4
                allies.level = 5 + i % 4
                if i % 2:
                    allies.units[0].items = ("蓝霸符",)
                return allies, _random_team(gd, r, 6, 4), None
            run(f"{a.name} [{a.key}]", build)
    print(f"{failures} failure(s)")
    return 1 if failures else 0


def play(keys: list[str], games: int, verbose: bool) -> int:
    """Whole random games in which every player owns one augment from the start. One line per augment."""
    import traceback

    from jccgym.game.bots import play_random_game

    gd = load_game_data()
    by_name: dict[str, list[str]] = {}
    for a in gd.augments:
        by_name.setdefault(a.name, []).append(a.key)
    wanted: list[str] = []
    for k in keys:
        wanted.extend([k] if k in gd.augment_by_key else by_name.get(k, []))
    failures = 0
    for key in wanted:
        aug = gd.augment_by_key[key]
        try:
            gold = hp = units = 0.0
            for seed in range(games):
                g = play_random_game(gd, seed=seed, augments=(key,))
                gold += sum(p.stats.get("gold_earned", 0.0) for p in g.players) / 8
                units += sum(len(p.units()) for p in g.players) / 8
                hp += max(p.hp for p in g.players)
            print(f"ok   {key} {aug.name}: gold earned {gold / games:.0f}  units held at the end {units / games:.1f}  winner hp {hp / games:.0f}")
        except Exception:  # noqa: BLE001 - a test tool reports every failure
            failures += 1
            print(f"FAIL {key} {aug.name}")
            if verbose:
                traceback.print_exc()
            else:
                print("   " + traceback.format_exc().strip().splitlines()[-1])
    base = [play_random_game(gd, seed=s) for s in range(games)]
    print(f"(no augment: gold earned {sum(sum(p.stats.get('gold_earned', 0.0) for p in g.players) / 8 for g in base) / games:.0f})")
    print(f"{failures} failure(s)")
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m jccgym.content.tools")
    p.add_argument("what", choices=["skills", "special", "items", "traits", "augments", "coverage", "smoke", "play"])
    p.add_argument("--augments", help="play: augment keys or names, comma separated")
    p.add_argument("--file", help="play / augments: a file with one augment key at the start of each line")
    p.add_argument("--games", type=int, default=2)
    p.add_argument("target", nargs="?", choices=["skills", "items", "traits", "augments"], help="what to smoke-test")
    p.add_argument("--fights", type=int, default=6)
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--cost", type=int)
    p.add_argument("--category")
    p.add_argument("--tier")
    p.add_argument("--grep")
    args = p.parse_args(argv)
    if args.what == "play":
        keys = [k.strip() for k in (args.augments or "").split(",") if k.strip()]
        return play(keys + sorted(_keys_in(args.file) or ()), args.games, args.verbose)
    if args.what == "smoke":
        return smoke(args.target or "skills", args.cost, args.category, args.grep, args.fights, args.verbose, _keys_in(args.file))
    if args.what == "skills":
        show_skills(args.cost, args.grep)
    elif args.what == "special":
        show_skills(None, args.grep, special=True)
    elif args.what == "items":
        show_items(args.category, args.grep)
    elif args.what == "traits":
        show_traits(args.grep)
    elif args.what == "augments":
        show_augments(args.tier, args.grep, _keys_in(args.file))
    else:
        for kind, info in coverage().items():
            print(f"{kind}: {info['done']}/{info['total']} done, {len(info['approximated'])} with notes")
            if info["missing"]:
                print(f"   missing ({len(info['missing'])}): {', '.join(info['missing'][:60])}{' ...' if len(info['missing']) > 60 else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
