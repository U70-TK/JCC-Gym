"""Augments, group 6 (贸易中心 ... 齿痕).

Most of this group acts outside combat: hand-outs at the pick, economy rules, dice, timers. The
combat functions come first, then the hooks of the game loop. ``n`` is always the tuple of numbers
of the augment's own text; the comment under each ``def`` says what its entries are. Names of
champions and items are read from the text as well (``【name】``), so the hand-outs follow it.

Reward contents that the JCC text does not list come from ``configs/game/tables/augments_6.yaml``
(the TFT fallback tables, each with its source file). Keys this module keeps in ``p.ctx`` /
``sim.ctx[team]`` start with the name of the augment that owns them.
"""

from __future__ import annotations

import re

from jccgym.content.common import stage, strongest
from jccgym.content.registry import augment, game_hook
from jccgym.data.gamedata import DUMMY_KEY
from jccgym.data.text import names_in
from jccgym.game.rewards import BASIC_COMPONENTS
from jccgym.game.state import BOARD, COPIES, SLOTS
from jccgym.sim import hexgrid as hg
from jccgym.sim.unit import MAGIC, TRUE

# Names the augment texts write differently from the dataset.
ALIAS = {
    "神器锻造器": "神器装备锻造器",
    "暴风大剑": "暴风之剑",
    "灭世者的死亡之帽": "班克斯的魔法帽",  # the completed item made of two 无用大棒
    "塞娜": "赛娜",
}
_LISTED = re.compile(r"(\d+)(?:个|件)(?:(\d+)星)?【([^】]+)】")
ITEM_KINDS = ("completed", "radiant", "artifact", "support", "emblem")
DUMMY_HEX = hg.COLS // 2  # own-board hex of a 训练假人: the middle of the front row (it takes no board slot)
TABLE_NOTE = "the rewards are the TFT table in configs/game/tables/augments_6.yaml"
HUGE_NOTE = '; the result "Hugeify" (the team grows and gains Health) pays nothing, because no source prints the amount'
NO_CHAIN = "the random augment is an implemented one whose text gives no further augment"


# =================================================================================== helpers
def _listed(text: str) -> list[tuple[str, int, int]]:
    """``获得1个【巴德】和1个2星【芸阿娜】`` -> ``[(name, count, star), ...]`` in reading order."""
    return [(ALIAS.get(name, name), int(count), int(star or 1)) for count, star, name in _LISTED.findall(text)]


def _gain(g, p, text: str) -> None:
    """Hand out every ``N个【name】`` of a text: champions as units, anything else as items."""
    for name, count, star in _listed(text):
        if g.key_of(name) is not None:
            g.give_unit_named(p, name, star=star, n=count)
        else:
            for _ in range(count):
                g.give_item(p, name)


def _weighted(g, rows):
    """Pick the entries of one ``[weight, entries]`` row."""
    x = g.rng.random() * sum(r[0] for r in rows)
    for weight, entries in rows:
        x -= weight
        if x <= 0:
            return entries
    return rows[-1][1]


def _pay(g, p, aug, entries) -> None:
    """``g.grant`` plus the entry kinds only this module's tables use (listed at the top of the yaml)."""
    for e in entries:
        if "champion" in e:
            g.give_unit_named(p, e["champion"], star=int(e.get("star", 1)), n=int(e.get("n", 1)))
        elif "unit" in e and ("not" in e or e.get("distinct")):
            spec = e["unit"]
            pool = [k for k in g.available(p, int(spec["cost"])) if g.gd.champion(k).name not in e.get("not", ())]
            count = int(spec.get("n", 1))
            picks = g.rng.sample(pool, min(count, len(pool))) if e.get("distinct") else [g.rng.choice(pool) for _ in range(count) if pool]
            for key in picks:
                g.give_unit(p, key, int(spec.get("star", 1)), from_pool=True)
        elif "free_rerolls" in e:
            p.free_rerolls += int(e["free_rerolls"])
        elif "same_component" in e:
            name = g.rng.choice(BASIC_COMPONENTS)
            for _ in range(int(e["same_component"])):
                g.give_item(p, name)
        elif "hugeify" in e:
            p.ctx[aug.name + "_变大"] = p.ctx.get(aug.name + "_变大", 0) + int(e["hugeify"])
        else:
            g.grant(p, [e])


def _random_augment(g, p, tier: str) -> None:
    """``获得1个随机黄金阶强化符文``: one the player does not own and that hands out no augment itself."""
    owned = {g.gd.augment_by_key[k].name for k in p.augments if k in g.gd.augment_by_key}
    pool = [a for a in g.gd.augments if a.tier == tier and a.name not in owned and "强化符文" not in a.desc]
    if g.rules.only_implemented_augments:
        pool = [a for a in pool if g.augment_implemented(a)] or pool
    if pool:
        g.add_augment(p, g.rng.choice(pool).key)


def _reached(g, n_stage: float, n_round: float) -> bool:
    return (g.stage, g.round) >= (n_stage, n_round)


def _own_free_hex(sim, team: int, want: int) -> int:
    """Combat hex of the free hex on the team's own half that is nearest to its own-board hex ``want``."""
    centre = hg.to_combat(want, team)
    spots = sorted((hg.to_combat(h, team) for h in range(hg.OWN_HEXES)), key=lambda c: (hg.DIST[centre][c], abs(c - centre)))
    return next((c for c in spots if sim.grid[c] is None), centre)


# =================================================================================== combat
@augment("集中火力", note="a unit summoned during the fight joins at the next 5-second step")
def focus_fire(sim, team, aug, n):
    # n = (物理加成 % at the start, seconds, 物理加成 % per step)
    def grow(amount):
        for u in sim.alive[team]:
            sim.add(u, "ad_pct", amount)

    grow(n[0])
    sim.every(n[1], lambda: grow(n[2]))


@augment(
    "高塔",
    note="the dummy's health is not published: the dataset's base health (SimConfig.assumed['dummy_hp']) plus, per stage, "
    "the 1150 that 假人化 prints for its dummy (assumed['tower_dummy_hp_per_stage']); it stands in the middle of the front "
    "row; a zap deals 5% of each target's own maximum health",
)
def the_tower(sim, team, aug, n):
    # n = (dummies, seconds between zaps, enemies zapped, max-health % as true damage)
    assumed = sim.cfg.assumed
    per_stage = assumed.get("tower_dummy_hp_per_stage")
    if per_stage is None:
        ref = next((a for a in sim.gd.augments if a.name == "假人化"), None)
        per_stage = ref.desc_nums()[2] if ref is not None else 0.0
    hp = assumed.get("dummy_hp", sim.gd.champion(DUMMY_KEY).hp[0]) + per_stage * stage(sim, team)
    for _ in range(int(n[0])):
        dummy = sim.spawn_dummy(team, _own_free_hex(sim, team, DUMMY_HEX), hp)

        def zap(dummy=dummy):
            for e in sim.nearest(dummy, sim.targetable(sim.enemies(dummy)), int(n[2])):
                sim.damage(dummy, e, e.max_hp * n[3] / 100.0, TRUE)

        sim.every(n[1], zap, owner=dummy)


@augment("金霖龙")
def golden_dragon(sim, team, aug, n):
    # n = (items given, team slots a carrier takes, health, damage reduction %, a year)
    armor = names_in(aug.desc)[0]
    for u in sim.alive[team]:
        if any(i.name == armor for i in u.items):
            sim.add(u, "hp", n[2])
            sim.add(u, "dr", n[3])


@augment("风暴聚集", note="members that have already fallen in the fight gain the permanent health too")
def gathering_storm(sim, team, aug, n):
    # n = (enemies per trigger, permanent health, the three champions of the pick, the counter printed in the text)
    band = names_in(aug.desc)[0]

    def reaped(sim, dead, killer):
        if not dead.state.get("五杀终结"):  # set by the trait on the enemies it executes
            return
        for u in sim.units:
            if u.team == team and not u.summoned and band in u.traits:
                sim.grant_perm(u, "hp", n[1])
                if not u.alive:
                    u.hp = 0.0

    sim.team_death[1 - team].append(reaped)


@augment(
    "齿痕",
    note="the bite has no published numbers: it deals her skill's 伤害 value as magic damage, to her target on her first "
    "attack and to the enemy with the least health after each of her kills; as an assassin she takes the role's mana, "
    "target priority and off-target damage reduction (the engine has no assassin leap)",
)
def bite_marks(sim, team, aug, n):
    # n = (champions given at the pick, bites before a kill is needed)
    name = names_in(aug.desc)[0]
    elise = next((u for u in sim.alive[team] if u.name == name and not u.summoned and strongest(sim, u)), None)
    if elise is None:
        return
    elise.role = "assassin"
    elise.mana_on_attack = sim.cfg.mana_on_attack.get("assassin", elise.mana_on_attack)
    left = [int(n[1])]

    def bite(target):
        if left[0] > 0 and target is not None and target.alive:
            left[0] -= 1
            sim.damage(elise, target, sim.skill_value(elise, "伤害"), MAGIC)

    def first(sim, u, target):
        bite(target)

    def again(sim, u, victim):
        left[0] += 1
        foes = sim.targetable(sim.enemies(u))
        if foes:
            bite(min(foes, key=lambda e: (e.hp / e.max_hp, e.uid)))

    elise.h_attack.append(first)
    elise.h_kill.append(again)


DIG = "赶海_弈子"  # combat event: distinct 海之歌 champions next to an instrument in this fight


def _empowered(sim, team, trait: str) -> set[str]:
    """Names of the trait's champions that its instruments empower (the placement rule of the 海之歌 trait)."""
    tier = sim.trait_tier[team].get(trait, -1)
    if tier < 0:
        return set()
    units = list(sim.alive[team])
    members = [u for u in units if trait in u.traits]
    count = int(sim.gd.trait(trait).tier_nums(min(tier, 1))[0])
    spots = sim.ctx[team].get("海之歌乐器")
    if spots is None:
        own = {u.spec.hex: u for u in units if u.spec is not None}
        score = lambda h: sum((10 if own[o] in members else 1) for o in own if hg.DIST[h][o] == 1)  # noqa: E731
        spots = sorted((h for h in range(hg.OWN_HEXES) if h not in own), key=lambda h: (-score(h), h))[:count]
    hexes = [hg.to_combat(h, team) for h in list(spots)[:count]]
    return {u.name for u in members if not u.summoned and any(hg.DIST[u.hex][h] <= 1 for h in hexes)}


@augment("赶海")
def unearthed_treasure(sim, team, aug, n):
    diggers = _empowered(sim, team, names_in(aug.desc)[0])
    if diggers:
        sim.count(team, DIG, len(diggers))  # the loot is rolled after the fight, by the combat_end hook


@augment("轻量魔法投掷", "魔法投掷")
def hugeify(sim, team, aug, n):
    """The "Hugeify" result of the dice. Inactive while the table holds no health amount."""
    hp = sim.gd.tables.get("魔法投掷", {}).get("hugeify_hp") or 0.0
    times = sim.ctx[team].get(aug.name + "_变大", 0)
    if hp and times:
        for u in sim.alive[team]:
            sim.add(u, "hp", hp * times)


# =================================================================================== hand-outs at the pick
@game_hook("pick", "迅击鼓手之冕", note="【灭世者的死亡之帽】 is given as the dataset's 班克斯的魔法帽 (the item made of two 无用大棒)")
@game_hook("pick", "迅击鼓手之环", "非主流之冕", "非主流之环", "音乐制作人之冕", "音乐制作人之环")
def crown(g, p, aug, n, **info):
    _gain(g, p, aug.desc)


@game_hook("pick", "贸易中心")
def trade_sector(g, p, aug, n, **info):
    # n = (free refreshes now, free refreshes per round)
    p.free_rerolls += int(n[0])
    p.add_mod("free_rerolls_per_round", n[1])


@game_hook("pick", "银汤匙")
def silver_spoon(g, p, aug, n, **info):
    g.give_xp(p, n[0])


@game_hook("pick", "进攻宣告")
def on_the_offensive(g, p, aug, n, **info):
    # n = (win streak, gold)
    p.streak = int(n[0])
    g.give_gold(p, n[1])


@game_hook("pick", "阿福的百宝袋")
def big_grab_bag(g, p, aug, n, **info):
    # n = (金铲铲, random components, gold)
    _gain(g, p, aug.desc)
    g.give_random_item(p, "component", int(n[1]))
    g.give_gold(p, n[2])


@game_hook("pick", "黑铁资产")
def iron_assets(g, p, aug, n, **info):
    # n = (anvils, gold, options of the anvil: GameRules.armory_choices)
    _gain(g, p, aug.desc)
    g.give_gold(p, n[1])


@game_hook("pick", "高级贷款", "高级贷款+")
def premium_loan(g, p, aug, n, **info):
    # n = (gold,); "降低一级" is one tier down
    g.give_gold(p, n[0])
    p.add_mod("augment_tier_shift", -1)


@game_hook("pick", "高瞻远瞩", note="the health loss cannot take the player below 1")
def long_view(g, p, aug, n, **info):
    # n = (player health lost, player combats to wait, champions, their cost, gold)
    p.hp = max(1.0, p.hp - n[0])
    g.after_rounds(p, int(n[1]), [{"unit": {"cost": int(n[3]), "n": int(n[2])}}, {"gold": n[4]}], pvp=True)


@game_hook("pick", "黄金命运", "黄金命运+", note=NO_CHAIN)
def golden_destiny(g, p, aug, n, **info):
    # n = (gold-tier augments, gold)
    for _ in range(int(n[0])):
        _random_augment(g, p, "gold")
    g.give_gold(p, n[1])


@game_hook(
    "pick", "黄金赌约", "黄金赌约+", "黄金赌约++",
    note="光明版幸运装备宝箱 is not in the dataset: heads opens an armory of random radiant items (no recommended-item lists exist)",
)  # fmt: skip
def golden_gamble(g, p, aug, n, **info):
    # n = (gold, radiant chests on heads, completed-item anvils on tails)
    g.give_gold(p, n[0])
    if g.rng.choice((True, False)):
        for _ in range(int(n[1])):
            g.offer_items(p, "radiant")
    else:
        for _ in range(int(n[2])):
            g.give_item(p, "成装锻造器")


@game_hook("pick", "闪若金鳞", "闪若金鳞+", note="the gold-generating artifacts are the artifacts whose text mentions 金币")
def glitter_of_gold(g, p, aug, n, **info):
    # n = (item removers, gold of the + version)
    g.offer_items(p, "artifact", [i.name for i in g.gd.items_of("artifact") if "金币" in i.desc])
    _gain(g, p, aug.desc)
    if len(n) > 1:
        g.give_gold(p, n[1])


@game_hook("pick", "锅铲厨房")
def spatula_kitchen(g, p, aug, n, **info):
    # n = (random emblems, rounds to wait, crowns)
    g.give_random_item(p, "emblem", int(n[0]))
    name, count, _star = _listed(aug.desc)[0]
    g.after_rounds(p, int(n[1]), [{"item": name, "n": count}])


@game_hook("pick", "金鳞精粹")
def golden_essence(g, p, aug, n, **info):
    # n = (blades now, player combats to wait, armors then)
    now, later = _listed(aug.desc)
    for _ in range(now[1]):
        g.give_item(p, now[0])
    g.after_rounds(p, int(n[1]), [{"item": later[0], "n": later[1]}], pvp=True)


@game_hook("pick", "风暴聚集", "齿痕", "赶海")
def with_champions(g, p, aug, n, **info):
    _gain(g, p, aug.desc)  # the effect itself is the combat function


# =================================================================================== dice
@game_hook("pick", "轻量魔法投掷", note=TABLE_NOTE + HUGE_NOTE)
def slightly_magic_roll(g, p, aug, n, **info):
    _pay(g, p, aug, g.rng.choice(g.gd.tables["轻量魔法投掷"]["faces"]))


@game_hook("pick", "魔法投掷", note=TABLE_NOTE + HUGE_NOTE + "; the egg of the 6-2-6 roll pays its listed contents at once")
def magic_roll(g, p, aug, n, **info):
    # n = (dice,)
    table = g.gd.tables["魔法投掷"]
    dice = [g.rng.randint(1, int(table["faces"])) for _ in range(int(n[0]))]
    row = next((r for r in table["exact"] if dice in r["rolls"]), None)
    if row is None:
        row = next((r for r in table["totals"] if r["from"] <= sum(dice) <= r["to"]), None)
    if row is not None:
        _pay(g, p, aug, row["grant"])


# =================================================================================== economy
@game_hook("pick", "资本利得 I", "资本利得 II", note="a fraction of a gold in the payout is dropped")
def capital_gains(g, p, aug, n, **info):
    # n = (stage, round of the payout, % of the stored gold paid, gold now, the counter printed in the text)
    g.give_gold(p, n[3])


@game_hook("income", "资本利得 I", "资本利得 II")
def capital_gains_store(g, p, aug, n, **info):
    if not p.ctx.get(aug.name + "_已发"):
        p.ctx[aug.name + "_储存"] = p.ctx.get(aug.name + "_储存", 0) + info["income"].get("interest", 0)


@game_hook("round_start", "资本利得 I", "资本利得 II")
def capital_gains_pay(g, p, aug, n, **info):
    if not p.ctx.get(aug.name + "_已发") and _reached(g, n[0], n[1]):
        p.ctx[aug.name + "_已发"] = 1
        g.give_gold(p, int(p.ctx.get(aug.name + "_储存", 0) * n[2] / 100.0))


@game_hook("combat_end", "跟上节奏")
def keep_the_beat(g, p, aug, n, **info):
    if info.get("pvp") and info.get("won"):
        p.free_rerolls += int(n[0])


@game_hook("pick", "连败连胜才能连鸡")
def streaky(g, p, aug, n, **info):
    g.give_gold(p, n[0])


@game_hook("combat_end", "连败连胜才能连鸡")
def streaky_double(g, p, aug, n, **info):
    # the game has already moved the streak by one; "翻倍" moves it by one more
    if not info.get("pvp"):
        return
    if info.get("won"):
        p.streak += 1
    elif info.get("lost"):
        p.streak -= 1


@game_hook("pick", "顶尖构筑")
def top_build(g, p, aug, n, **info):
    # n = (free refreshes now, level, free refreshes at that level, duplicators at that level, a year)
    p.free_rerolls += int(n[0])
    top_build_level(g, p, aug, n, level=p.level)


@game_hook("level_up", "顶尖构筑")
def top_build_level(g, p, aug, n, **info):
    if info.get("level", p.level) >= n[1] and not p.ctx.get("顶尖构筑_已发"):
        p.ctx["顶尖构筑_已发"] = 1
        p.free_rerolls += int(n[2])
        _gain(g, p, aug.desc)


@game_hook("pick", "锻造挚友")
def construct_a_companion(g, p, aug, n, **info):
    # n = (cost of the champion, the star it becomes, gold)
    p.ctx["锻造挚友_待购"] = 1
    g.give_gold(p, n[2])


@game_hook("buy", "锻造挚友")
def construct_a_companion_buy(g, p, aug, n, **info):
    unit = info.get("unit")
    if unit is None or not p.ctx.get("锻造挚友_待购") or g.cost.get(unit.key) != n[0]:
        return
    p.ctx["锻造挚友_待购"] = 0
    # the bought copy, or the unit it merged into
    owned = [u for _i, u in p.units() if u.key == unit.key]
    target = next((u for u in owned if u is unit), None) or max(owned, key=lambda u: u.star, default=None)
    want = min(int(n[1]), g.rules.star_cap)
    if target is not None and target.star < want:
        g.pool.take(unit.key, COPIES[want - 1] - COPIES[target.star - 1])
        target.star = want


# --------------------------------------------------------------------------------- 锻造器套娃
def _doll_keys(aug):
    return aug.name + "_步", aug.name + "_数"


@game_hook("pick", "锻造器套娃", "锻造器套娃+", note="an opened anvil is noticed at the next round start, fight or shop action (the game has no item-use event)")
def anvil_doll(g, p, aug, n, **info):
    # n = (artifact anvils, component anvils, gold)
    step, seen = _doll_keys(aug)
    first = _listed(aug.desc)[0]
    for _ in range(first[1]):
        g.give_item(p, first[0])
    p.ctx[step] = 0
    p.ctx[seen] = p.items.count(first[0])


def anvil_doll_watch(g, p, aug, n, **info):
    step, seen = _doll_keys(aug)
    at = p.ctx.get(step)
    if at is None:  # not chosen through its pick, or all opened
        return
    anvils = _listed(aug.desc)  # the artifact anvil, then the component anvil
    have = p.items.count(anvils[at][0])
    if have >= p.ctx.get(seen, 0):
        p.ctx[seen] = have
        return
    if at + 1 < len(anvils):  # one was opened: the next one
        name, count, _star = anvils[at + 1]
        for _ in range(count):
            g.give_item(p, name)
        p.ctx[step], p.ctx[seen] = at + 1, p.items.count(name)
    else:
        del p.ctx[step]
        g.give_gold(p, n[2])


for _event in ("round_start", "combat_start", "combat_end", "buy", "sell", "reroll", "level_up"):
    game_hook(_event, "锻造器套娃", "锻造器套娃+")(anvil_doll_watch)


# =================================================================================== timers and counters
EGG = "金蛋_倒计时"


@game_hook("pick", "金蛋", note="its contents are the TFT table in configs/game/tables/augments_6.yaml; it hatches at the start of a round")
def golden_egg(g, p, aug, n, **info):
    # n = (eggs, rounds to hatch, extra rounds a won player combat takes off)
    p.ctx[EGG] = int(n[1])


@game_hook("round_start", "金蛋")
def golden_egg_round(g, p, aug, n, **info):
    if EGG not in p.ctx:
        return
    p.ctx[EGG] -= 1
    if p.ctx[EGG] <= 0:
        del p.ctx[EGG]
        for _ in range(int(n[0])):
            _pay(g, p, aug, _weighted(g, g.gd.tables["金蛋"]))


@game_hook("combat_end", "金蛋")
def golden_egg_win(g, p, aug, n, **info):
    if EGG in p.ctx and info.get("pvp") and info.get("won"):
        p.ctx[EGG] -= int(n[2])


@game_hook("pick", "远征")
def expedition(g, p, aug, n, **info):
    # n = (gold of champions to lose, champions now, their cost, the counter printed in the text)
    g.give_random_unit(p, int(n[2]), int(n[1]))


@game_hook(
    "round_start", "远征",
    note="a lost champion counts at its sell value and its items return to the item bench; the reward (TFT table, "
    "augments_6.yaml) is paid once and the losses stop then",
)  # fmt: skip
def expedition_round(g, p, aug, n, **info):
    if p.ctx.get("远征_完成"):
        return
    slot = SLOTS - 1  # the rightmost bench slot
    u = p.slots[slot]
    if u is None:
        return
    p.slots[slot] = None
    g.pool.give(u.key, COPIES[u.star - 1])
    p.items.extend(u.items)
    p.ctx["远征_价值"] = p.ctx.get("远征_价值", 0) + g.sell_value(u)
    if p.ctx["远征_价值"] >= n[0]:
        p.ctx["远征_完成"] = 1
        _pay(g, p, aug, g.gd.tables["远征"])


@game_hook("pick", "重聚演出", "重聚演出 II", note="a row of the TFT table (augments_6.yaml) is filled from one random trait that has a champion of every cost in it")
def reunion_show(g, p, aug, n, **info):
    # n = (gold worth of the champions,): every row of the table adds up to it in sell value
    gd = g.gd
    traits = [t.name for t in gd.traits if not t.unique]
    rows = list(gd.tables[aug.name])

    def members(trait, cost):
        return [k for k in g.available(p, cost) if trait in gd.champion(k).traits]

    while rows:
        total = sum(r[0] for r in rows)
        x = g.rng.random() * total
        row = rows[-1]
        for r in rows:
            x -= r[0]
            if x <= 0:
                row = r
                break
        need = [(int(e["unit"]["cost"]), int(e["unit"].get("n", 1)), int(e["unit"].get("star", 1))) for e in row[1]]
        fits = [t for t in traits if all(members(t, cost) for cost, _k, _s in need)]
        if not fits:
            rows.remove(row)  # no trait can fill this row for this player: draw another one
            continue
        trait = g.rng.choice(fits)
        for cost, count, star in need:
            pool = members(trait, cost)
            picks = g.rng.sample(pool, count) if count <= len(pool) else [g.rng.choice(pool) for _ in range(count)]
            for key in picks:
                g.give_unit(p, key, star, from_pool=True)
        return


STAR = "金色星光秀_弈子"


def _star_copies(g, p, n) -> None:
    key = p.ctx.get(STAR)
    if key:
        p.ctx[STAR] = ""
        for _ in range(int(n[6])):
            g.give_unit(p, key, int(n[7]), from_pool=True)


@game_hook("pick", "金色星光秀", note="chosen after 3-1, the six copies arrive at once")
def star_of_the_show(g, p, aug, n, **info):
    # n = (champions, their star, their cost, emblems, stage, round of the copies, copies, their star)
    gd = g.gd
    pool = [k for k in g.available(p, int(n[2])) if gd.champion(k).role != "tank"]
    if not pool:
        return
    key = g.rng.choice(pool)
    for _ in range(int(n[0])):
        g.give_unit(p, key, int(n[1]), from_pool=True)
    emblems = [i.name for i in gd.items_of("emblem") if i.grants_trait in gd.champion(key).traits]
    for _ in range(int(n[3]) if emblems else 0):
        g.give_item(p, g.rng.choice(emblems))
    p.ctx[STAR] = key
    if _reached(g, n[4], n[5]):
        _star_copies(g, p, n)


@game_hook("round_start", "金色星光秀")
def star_of_the_show_round(g, p, aug, n, **info):
    if _reached(g, n[4], n[5]):
        _star_copies(g, p, n)


@game_hook("pick", "金色炊具")
def golden_cookware(g, p, aug, n, **info):
    _gain(g, p, aug.desc)


@game_hook(
    "round_start", "金色炊具",
    note='"【金锅锅】或【金铲铲】装备" is read as the two components, every emblem and the items made from one of the two (the crowns); '
    "the receiver is the nearest other unit on the board",
)  # fmt: skip
def golden_cookware_round(g, p, aug, n, **info):
    # n = (permanent health, pans given at the pick)
    tools = set(names_in(aug.desc))  # 金锅锅, 金铲铲

    def cookware(name):
        it = g.gd.item(name)
        return name in tools or it.category == "emblem" or bool(tools.intersection(it.recipe or ()))

    board = p.board()
    for slot, u in board:
        if not any(cookware(name) for name in u.items):
            continue
        here = hg.DIST[hg.to_combat(slot, 0)]
        others = [(here[hg.to_combat(s, 0)], s, x) for s, x in board if x is not u]
        if others:
            near = min(others, key=lambda o: o[:2])[2]
            near.perm["hp"] = near.perm.get("hp", 0.0) + n[0]


@game_hook("pick", "金霖龙")
def golden_dragon_pick(g, p, aug, n, **info):
    _gain(g, p, aug.desc.split("。")[0])


@game_hook(
    "combat_start", "金霖龙",
    note="the carrier's second team slot is enforced when a fight is built: if the board is then over its cap, the cheapest other units sit that fight out",
)  # fmt: skip
def golden_dragon_slots(g, p, aug, n, **info):
    team = info["team"]
    armor = names_in(aug.desc)[0]
    carriers = sum(1 for us in team.units if armor in us.items)
    over = g.board_size(p) + (int(n[1]) - 1) * carriers - g.board_cap(p)
    rest = sorted((us for us in team.units if armor not in us.items), key=lambda us: (g.cost.get(us.champ, 0), us.star, len(us.items)))
    while over > 0 and rest:
        out = rest.pop(0)
        team.units = [us for us in team.units if us is not out]
        over -= 2 if g.gd.champion(out.champ).name == "纳什男爵" else 1


# --------------------------------------------------------------------------------- 赶海
@game_hook(
    "combat_end", "赶海",
    note="the orbs and their contents are the TFT table (augments_6.yaml): the blue-orb limit is read as per combat, "
    '"Tiny Champion Duplicator" is paid as 次级英雄复制器',
)  # fmt: skip
def unearthed_treasure_dig(g, p, aug, n, **info):
    if not info.get("pvp"):
        return
    diggers = int(info["result"].events[info["side"]].get(DIG, 0))
    table = g.gd.tables["赶海"]
    col = max(0, sum(1 for s in table["stages"] if s <= g.stage) - 1)
    blue_left = table["blue_limit"][col]
    for _ in range(diggers):
        x = g.rng.random() * 100.0
        if x < table["blue_pct"][col] and blue_left > 0:
            blue_left -= 1
            rows = table["blue"][col]
        elif x < table["blue_pct"][col] + table["silver_pct"][col]:
            rows = table["silver"][col]
        else:
            continue
        if rows:
            _pay(g, p, aug, _weighted(g, rows))


# --------------------------------------------------------------------------------- 金字塔骗局
PYRAMID = "金字塔骗局"
PYRAMID_LEVELS = tuple(f"{PYRAMID}，等级{k}" for k in range(2, 9))  # the weakened versions, as the dataset names them


def _in_pyramid(g, q) -> bool:
    return any(k in g.gd.augment_by_key and g.gd.augment_by_key[k].name.startswith(PYRAMID) for k in q.augments)


@game_hook("combat_end", PYRAMID, note="the owner counts among the players who have joined, and only living players are counted")
@game_hook("combat_end", *PYRAMID_LEVELS, note="the steal happens after the fight instead of at its start (the combat_start hook is not told the opponent)")
def pyramid_recruit(g, p, aug, n, **info):
    # n[0] = gold stolen
    other = info.get("opponent")
    if not info.get("pvp") or other is None or other is p or _in_pyramid(g, other):
        return
    stolen = min(n[0], other.gold)
    g.give_gold(other, -stolen)
    g.give_gold(p, stolen)
    m = re.search(r"等级(\d+)", aug.name)
    weaker = f"{PYRAMID}，等级{(int(m.group(1)) if m else 1) + 1}"
    key = next((a.key for a in g.gd.augments if a.name == weaker), None)
    if key is not None:
        g.add_augment(other, key)


@game_hook("round_start", PYRAMID)
def pyramid_income(g, p, aug, n, **info):
    # n = (gold stolen, players per payment, gold per payment, gold when every player has joined)
    alive = g.alive
    joined = sum(1 for q in alive if _in_pyramid(g, q))
    g.give_gold(p, n[3] if joined == len(alive) else n[2] * (joined // n[1]))


# --------------------------------------------------------------------------------- 超级变形重组器
def _reforged(g, name: str, held=(), traits=(), alone: bool = True) -> str:
    """Another item "of similar type and quality" (the rule of 装备重铸器) that the carrier may hold."""
    gd = g.gd
    cat = gd.item(name).category
    if cat == "component":
        basic = name in BASIC_COMPONENTS  # 金铲铲 and 金锅锅 turn into each other
        pool = [i.name for i in gd.items_of("component") if (i.name in BASIC_COMPONENTS) == basic]
    elif cat in ITEM_KINDS and "冠冕" not in name:
        pool = g.item_pool(cat)
    else:
        return name

    def fits(x):
        d = gd.item(x)
        if x == name or (d.unique and x in held) or ("3个装备格" in d.desc and not alone):
            return False
        return not (d.grants_trait and (d.grants_trait in traits or any(gd.item(h).grants_trait == d.grants_trait for h in held)))

    pool = [x for x in pool if fits(x)]
    return g.rng.choice(pool) if pool else name


@game_hook(
    "pick", "超级变形重组器",
    note="champions of cost 5 and above stay as they are; reforged items stay on their carriers, crowns and special items "
    "are not reforged; " + NO_CHAIN,
)  # fmt: skip
def super_recombobulator(g, p, aug, n, **info):
    # n = (champions each one becomes, costs gained, highest cost, gold-tier augments, completed items)
    gd = g.gd
    for slot, u in list(p.board()):
        cost = g.cost[u.key]
        pool = g.available(p, cost + int(n[1])) if cost < n[2] else []
        if not pool or p.slots[slot] is not u:  # (a unit that an earlier step merged away is gone)
            continue
        p.slots[slot] = None
        g.pool.give(u.key, COPIES[u.star - 1])
        special = [x for x in u.items if gd.item(x).category == "special"]  # tied to the old champion
        p.items.extend(special)
        new = g.give_unit(p, g.rng.choice(pool), u.star, from_pool=True, items=tuple(x for x in u.items if gd.item(x).category != "special"))
        if new is None:
            continue
        for k, v in u.perm.items():
            new.perm[k] = max(new.perm.get(k, 0.0), v)
        for k, v in u.flags.items():
            new.flags[k] = max(new.flags.get(k, 0.0), v)
        at = next(i for i, x in enumerate(p.slots) if x is new)
        if at >= BOARD and p.slots[slot] is None:  # back to the hex of the champion it replaces
            p.slots[slot], p.slots[at] = new, None
    for _slot, u in p.units():
        traits = set(gd.champion(u.key).traits) | set(g.extra_traits(u, p))
        old, u.items = list(u.items), []
        for j, name in enumerate(old):
            u.items.append(_reforged(g, name, u.items + old[j + 1 :], traits, len(old) == 1))
    p.items[:] = [_reforged(g, name) for name in p.items]
    for _ in range(int(n[3])):
        _random_augment(g, p, "gold")
    g.give_random_item(p, "completed", int(n[4]))
