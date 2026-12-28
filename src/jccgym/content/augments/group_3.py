"""Augments, group 3: 志存高远 ... 棱彩巡演：心之钢.

Each augment has a combat function (``@augment``), game hooks (``@game_hook``) or both; an effect is
written in exactly one of the two. Numbers come from ``n``, the numbers of the augment's own text,
from the items and champions the text names, and, where the text leaves a reward open, from
``configs/game/tables/augments_3.yaml`` (TFT Set 19 fallback, labelled there).

State kept between rounds lives in ``p.ctx`` under keys that start with the augment's name.
"""

from __future__ import annotations

import json
import re
from functools import cache

from jccgym.content.common import flag, front_two_rows, strongest
from jccgym.content.registry import augment, game_hook
from jccgym.data.text import names_in, nums
from jccgym.runtime import repo_root
from jccgym.sim import hexgrid as hg
from jccgym.sim.unit import MAGIC, PHYS

DIST = hg.DIST
REST_OF_FIGHT = 9999.0
SHOP_OFF = 1e6  # added to the buy and refresh prices while 时间跳跃 keeps the shop shut
ALIAS = {"暴风大剑": "暴风之剑"}  # the augment text's name for the component the dataset calls 暴风之剑
CENTRE_FRONT = hg.COLS // 2  # own hex in the middle of the front row
BACK_RIGHT = hg.OWN_HEXES - 1  # own hex in the right corner of the back row
ROLES_SQUADRON = ("fighter", "assassin")  # 战士 and 刺客
RECOMMENDED = "推荐装备 lists are not in the data: a random completed item is given"

_THING = re.compile(r"(\d+|一)个【([^】]+)】")
_GOLD = re.compile(r"(\d+)金币")
_COMPONENTS = re.compile(r"(\d+)件基础装备")
_REROLLS = re.compile(r"(\d+)次免费刷新")


# ---------------------------------------------------------------------------------- helpers
def _first_sentence(aug) -> str:
    return aug.desc.split("。")[0]


def _named(aug, i: int = 0) -> str:
    """The i-th 【name】 of the augment's text, spelled as the dataset spells it."""
    name = names_in(aug.desc)[i]
    return ALIAS.get(name, name)


def _give(g, p, name: str, count: int = 1) -> None:
    """Hand out ``count`` copies of an item or of a champion, whichever the name is."""
    name = ALIAS.get(name, name)
    if name in g.gd.item_by_name:
        for _ in range(count):
            g.give_item(p, name)
    else:
        g.give_unit_named(p, name, n=count)


def _gain_listed(g, p, aug, n, **info):
    """``获得1个【X】、1个【Y】和10金币。``: hand out what the first sentence of the text lists."""
    first = _first_sentence(aug)
    for count, name in _THING.findall(first):
        _give(g, p, name, 1 if count == "一" else int(count))
    gold = _GOLD.search(first)
    if gold:
        g.give_gold(p, float(gold.group(1)))


def _copies(u, name: str) -> int:
    """How many copies of an item (or of its radiant version) the unit carries."""
    return sum(1 for it in u.items if name in (it.name, it.base_item))


def _new_stage(g, p, aug) -> bool:
    """Whether a stage has begun that the augment has not acted in yet; remembers the stage."""
    key = aug.name + "_阶段"
    if g.stage <= p.ctx.get(key, g.stage):
        return False
    p.ctx[key] = g.stage
    return True


def _double_below(sim, u, stat: str, amount: float, health_pct: float) -> None:
    """Give a bonus that is twice as large while the unit is under ``health_pct`` percent health."""
    sim.add(u, stat, amount)
    low = [False]

    def refresh():
        now_low = u.hp < u.max_hp * health_pct / 100.0
        if now_low != low[0]:
            low[0] = now_low
            sim.add(u, stat, amount if now_low else -amount)

    u.h_hurt.append(lambda sim, u, src, dealt, kind, attack, skill: refresh())
    u.h_heal.append(lambda sim, u, src, healed, overheal: refresh())


def _dash_into_range(sim, u, t) -> None:
    """Jump to the nearest free hex from which ``u`` can attack ``t``."""
    if DIST[u.hex][t.hex] <= u.range:
        return
    reach = hg.WITHIN[t.hex][min(int(u.range), len(hg.WITHIN[t.hex]) - 1)]
    spots = [h for h in reach if sim.grid[h] is None]
    if spots:
        sim.move_unit(u, min(spots, key=lambda h: (DIST[u.hex][h], h)))


# ---------------------------------------------------------------------------------- named things at pick time
game_hook(
    "pick", "我欲成仙", "摇滚恶魔之冕", "摇滚恶魔之环", "悬枪济世", "承诺之护", "救赎盔甲", "更要命的帽子", "更要命的战刃",
    "我又蹦又唱", "救生员值班中",
)(_gain_listed)  # fmt: skip


@game_hook("pick", "战士学徒")
def apprentice(g, p, aug, n, **info):
    # n = (player combats until the second component,)
    _gain_listed(g, p, aug, n)
    g.after_rounds(p, int(n[0]), [{"item": _named(aug, 1)}], pvp=True)


@game_hook("pick", "来个好伙计！")
def good_buddy(g, p, aug, n, **info):
    # n = (champions, star, cost, gold)
    g.give_random_unit(p, int(n[2]), int(n[0]), int(n[1]))
    g.give_gold(p, n[3])


@game_hook("pick", "挑个好伙计！")
def pick_a_buddy(g, p, aug, n, **info):
    # n = (cost, star, gold)
    g.give_gold(p, n[2])
    p.ctx[aug.name] = 1  # purchases still to be upgraded


@game_hook("buy", "挑个好伙计！", note="if the bought copy completes a merge, the merged champion is the one raised")
def buddy_bought(g, p, aug, n, unit=None, **info):
    if p.ctx.get(aug.name, 0) <= 0 or unit is None or g.cost[unit.key] != n[0]:
        return
    p.ctx[aug.name] = 0
    owned = [u for _i, u in p.units()]
    target = unit if any(u is unit for u in owned) else max((u for u in owned if u.key == unit.key), key=lambda u: u.star, default=None)
    if target is not None:
        target.star = max(target.star, int(n[1]))


def _crafted_from(g, component: str) -> list[str]:
    return [i.name for i in g.gd.items_of("completed") if i.recipe and component in i.recipe]


@game_hook("pick", "10629")  # 杖之工匠, silver
def rod_smith(g, p, aug, n, **info):
    # n = (items,)
    pool = _crafted_from(g, _named(aug))
    for _ in range(int(n[0]) if pool else 0):
        g.give_item(p, g.rng.choice(pool))


@game_hook("pick", "20629")  # 杖之工匠, gold
def rod_smith_twice(g, p, aug, n, **info):
    # n = (items, rounds, items after those rounds)
    rod_smith(g, p, aug, n)
    pool = _crafted_from(g, _named(aug))
    if pool:
        any_of_them = {"any": [[1, [{"item": name}]] for name in pool]}  # rolled when it is paid
        g.after_rounds(p, int(n[1]), [any_of_them] * int(n[2]))


@game_hook("pick", "打捞桶", "打捞桶+")
def salvage_bin(g, p, aug, n, **info):
    # n = (completed items, player combats, components)
    g.give_random_item(p, "completed", int(n[0]))
    g.after_rounds(p, int(n[1]), [{"component": int(n[2])}], pvp=True)


@game_hook("sell", "打捞桶", "打捞桶+")
def salvage_sold(g, p, aug, n, items=None, **info):
    if not items:
        return
    parts = []
    for name in items:
        it = g.gd.item_by_name.get(name)
        if it is not None and it.category == "completed" and it.recipe and "冠冕" not in name:
            parts.extend(it.recipe)
        else:
            parts.append(name)
    items[:] = parts  # the game returns this list to the item bench


@game_hook("pick", "扩展包", "扩展包+", "扩展包++", note="which champions make up the gold value is the TFT Set 19 table; the 全息 look changes nothing")
def booster_pack(g, p, aug, n, **info):
    table = g.gd.tables.get(aug.name)
    if table:
        g.grant(p, [{"any": table}])


@game_hook("pick", "棱彩命运", "棱彩命运+")
def prismatic_ticket(g, p, aug, n, **info):
    # n = (augments, gold)
    for _ in range(int(n[0])):
        owned = {g.gd.augment_by_key[k].name for k in p.augments if k in g.gd.augment_by_key}
        pool = [a for a in g.gd.augments if a.tier == "prismatic" and a.name not in owned and not a.name.startswith("棱彩命运")]
        if g.rules.only_implemented_augments:
            pool = [a for a in pool if g.augment_implemented(a)] or pool
        if pool:
            g.add_augment(p, g.rng.choice(pool).key)
    g.give_gold(p, n[1])


# ---------------------------------------------------------------------------------- gold, experience, refreshes
@game_hook("pick", "手气不错", "手气不错+")
def lucky_coin(g, p, aug, n, **info):
    # n = (gold, gold on heads)
    g.give_gold(p, n[0])
    if g.rng.random() < 0.5:  # the coin
        g.give_gold(p, n[1])


@game_hook("pick", "摇钱树")
def money_tree(g, p, aug, n, **info):
    g.give_gold(p, n[0])
    p.add_mod("income", n[0])


@game_hook("pick", "投资+", "投资++")
def invest(g, p, aug, n, **info):
    g.give_gold(p, n[0])


@game_hook("round_start", "投资+", "投资++", note="the gold is counted after the round's income; the refreshes are free refreshes that do not expire")
def invest_round(g, p, aug, n, **info):
    # n = (gold, gold floor, gold per refresh, refreshes, gold cap)
    steps = int((min(p.gold, n[4]) - n[1]) // n[2])
    if steps > 0:
        p.free_rerolls += steps * int(n[3])


@game_hook("pick", "投资策略 I", "投资策略 II")
def strategy(g, p, aug, n, **info):
    # n = (gold, interest per step, health per step[, extra interest cap])
    g.give_gold(p, n[0])
    if len(n) > 3:
        p.add_mod("interest_cap", n[3])


@game_hook("income", "投资策略 I", "投资策略 II")
def strategy_interest(g, p, aug, n, income=None, **info):
    key = aug.name + "_生命值"
    p.ctx[key] = p.ctx.get(key, 0.0) + income["interest"] / n[1] * n[2]


@augment("投资策略 I", "投资策略 II")
def strategy_health(sim, team, aug, n):
    hp = sim.ctx[team].get(aug.name + "_生命值", 0.0)
    if hp:
        for u in sim.alive[team]:
            sim.add(u, "hp", hp)


def _new_era(g, p, aug, n) -> None:
    # n = (experience, free refreshes)
    g.give_xp(p, n[0])
    p.free_rerolls += int(n[1])


@game_hook("pick", "新纪元", "新纪元+")
def new_era(g, p, aug, n, **info):
    p.ctx[aug.name + "_阶段"] = g.stage
    _new_era(g, p, aug, n)


@game_hook("round_start", "新纪元", "新纪元+")
def new_era_stage(g, p, aug, n, **info):
    if _new_stage(g, p, aug):
        _new_era(g, p, aug, n)


@game_hook(
    "pick",
    "时间跳跃",
    note="the three rounds are the ones after the round of the pick; a disabled shop sells nothing and cannot be refreshed (experience can still be bought)",
)
def time_skip(g, p, aug, n, **info):
    # n = (rounds, experience)
    p.ctx[aug.name + "_回合"] = int(n[0])


@game_hook("round_start", "时间跳跃")
def time_skip_round(g, p, aug, n, **info):
    left, shut, held = aug.name + "_回合", aug.name + "_停业", aug.name + "_刷新"
    if left not in p.ctx:
        return  # over
    change = 0.0
    if p.ctx[left] > 0:
        p.ctx[left] -= 1
        if not p.ctx.get(shut):
            p.ctx[shut], change = 1, SHOP_OFF
        p.ctx[held] = p.ctx.get(held, 0) + p.free_rerolls  # free refreshes wait until the shop reopens
        p.free_rerolls = 0
    else:
        del p.ctx[left]
        if p.ctx.pop(shut, 0):
            change = -SHOP_OFF
        p.free_rerolls += int(p.ctx.pop(held, 0))
        g.give_xp(p, n[1])
    if change:
        p.add_mod("buy_cost", change)
        p.add_mod("reroll_cost", change)


@game_hook("buy", "志存高远", note=RECOMMENDED)
def aim_high(g, p, aug, n, unit=None, **info):
    # n = (purchases, champions per purchase, cost, items, gold)
    seen = p.ctx.setdefault(aug.name, [])  # the unlockable champions already rewarded
    if unit is None or len(seen) >= n[0] or unit.key in seen or unit.key not in g.unlockable or g.cost[unit.key] != n[2]:
        return
    seen.append(unit.key)
    g.give_random_item(p, "completed", int(n[3]))
    g.give_gold(p, n[4])


# ---------------------------------------------------------------------------------- reward tables
def _roll_dice(g, p, aug, n) -> None:
    table = g.gd.tables.get(aug.name)
    if not table:
        return
    dice = [g.rng.randint(1, 6) for _ in range(int(n[1]))]
    stages = table["by_stage"]
    column = stages[max(min(stages), min(max(stages), g.stage))]
    if len(set(dice)) == 1:
        row = len(table["totals"])  # three of a kind: the last row
    else:
        row = next((i for i, (low, high) in enumerate(table["totals"]) if low <= sum(dice) <= high), None)
    if row is not None:
        g.grant(p, column[row])


@game_hook(
    "pick",
    "意料之中的意外",
    note="rewards are the TFT Set 19 table, read in the column of the stage the dice are rolled in (stage 2 column before it, stage 4 column after it)",
)
def dice(g, p, aug, n, **info):
    # n = (further stages, dice)
    p.ctx[aug.name] = int(n[0])
    p.ctx[aug.name + "_阶段"] = g.stage
    _roll_dice(g, p, aug, n)


@game_hook("round_start", "意料之中的意外")
def dice_stage(g, p, aug, n, **info):
    if p.ctx.get(aug.name, 0) > 0 and _new_stage(g, p, aug):
        p.ctx[aug.name] -= 1
        _roll_dice(g, p, aug, n)


@game_hook(
    "pick",
    "拼盘天梯",
    note="steps and rewards are the TFT Set 19 table; active non-unique traits are counted after each player combat and one step is paid per combat",
)
def trait_ladder(g, p, aug, n, **info):
    # n = (emblems, player combats, traits for the first reward, rewards)
    g.give_random_item(p, "emblem", int(n[0]))


@game_hook("combat_end", "拼盘天梯")
def trait_ladder_step(g, p, aug, n, pvp=False, **info):
    table = g.gd.tables.get(aug.name) or []
    step = int(p.ctx.get(aug.name, 0))
    if not pvp or step >= len(table):
        return
    need = n[2] if step == 0 else table[step][0]
    active = sum(1 for name, tier in g.trait_tiers(p).items() if tier >= 0 and not g.gd.trait(name).unique)
    if active >= need:
        p.ctx[aug.name] = step + 1
        g.grant(p, table[step][1])


# ---------------------------------------------------------------------------------- 战时补给
SUPPLY_COUNTS = {"战时补给：反曲之弓": "attacks", "战时补给：巨人腰带": "taken", "战时补给：暴风大剑": "physical"}  # unit_stats column
SUPPLIES = (*SUPPLY_COUNTS, "战时补给：女神之泪")

game_hook("pick", *SUPPLIES)(_gain_listed)


@augment("战时补给：女神之泪")
def supply_mana(sim, team, aug, n):
    # a cast spends the caster's maximum mana; the game hook below reads the total
    sim.team_cast[team].append(lambda sim, caster: sim.bump_ctx(team, aug.name, caster.max_mana))


@game_hook("combat_end", *SUPPLIES)
def supply_progress(g, p, aug, n, result=None, side=0, **info):
    # n = (components now, amount needed, components then, the counter printed in the text)
    key, paid = aug.name, aug.name + "_已领"
    column = SUPPLY_COUNTS.get(aug.name)
    if column and result is not None:
        p.ctx[key] = p.ctx.get(key, 0) + sum(s[column] for s in result.unit_stats if s["team"] == side)
    if p.ctx.get(key, 0) >= n[1] and not p.ctx.get(paid):
        p.ctx[paid] = 1
        _give(g, p, _named(aug), int(n[2]))


# ---------------------------------------------------------------------------------- 挖角
POACHED = "挖角_首杀"


@augment("挖角")
def poach_mark(sim, team, aug, n):
    def first(sim, dead, killer):
        if POACHED not in sim.events[team] and not dead.summoned and not dead.cdef.special:
            sim.events[team][POACHED] = dead.key  # read by the game hook below

    sim.team_death[1 - team].append(first)


@game_hook("combat_end", "挖角")
def poach_fight(g, p, aug, n, result=None, side=0, **info):
    key = result.events[side].get(POACHED) if result is not None else None
    if key:
        p.ctx[aug.name + "_待领"] = key


@game_hook(
    "round_start",
    "挖角",
    note="one copy per fight, handed over at the start of the next round; a champion the player has not unlocked becomes gold equal to its cost and counts toward the total too",
)
def poach_round(g, p, aug, n, **info):
    # n = (star, gold value needed, gloves, the tracker printed in the text ...)
    key = p.ctx.pop(aug.name + "_待领", None)
    if not key or key not in g.cost:
        return
    if key in g.unlockable and key not in p.unlocked:
        g.give_gold(p, g.cost[key])
    else:
        g.give_unit(p, key, int(n[0]), from_pool=True)
    total = aug.name + "_价值"
    p.ctx[total] = p.ctx.get(total, 0) + g.cost[key]
    if p.ctx[total] >= n[1] and not p.ctx.get(aug.name + "_已领"):
        p.ctx[aug.name + "_已领"] = 1
        _give(g, p, _named(aug), int(n[2]))


# ---------------------------------------------------------------------------------- 棱彩巡演
TOURS = ("棱彩巡演：K/DA", "棱彩巡演：K/DA+", "棱彩巡演：五杀乐队", "棱彩巡演：五杀乐队+", "棱彩巡演：心之钢", "棱彩巡演：心之钢+")
TINY_DUPLICATOR = "微型英雄复制器"
TOUR_NOTE = "the three champions and the components are the TFT Set 19 lists"
NO_UNLOCK = TOUR_NOTE + "; the quest is not tracked: no source says what its unlocked effect does"


def _cheapest_members(g, trait: str, count: int) -> list[str]:
    members = [c for c in g.gd.roster if trait in c.traits and not c.unlockable]
    return [c.name for c in sorted(members, key=lambda c: (c.cost, c.idx))[:count]]


def _tiny_duplicator(g, p) -> None:
    """A 微型英雄复制器, which the dataset does not have: a 1-star copy of an owned 1-cost champion."""
    cheapest = min(g.by_cost)
    g.offer(p, "unit", sorted({u.key for _i, u in p.units() if g.cost[u.key] == cheapest}), star=1)


def _tour_pick(g, p, aug, n, **info):
    table = g.gd.tables.get(aug.name) or {}
    first = _first_sentence(aug)
    trait = names_in(first)[0]
    for count, name in _THING.findall(first):
        k = int(count) if count != "一" else 1
        if name == trait:  # "3个【乐队】弈子"
            for unit in table.get("units") or _cheapest_members(g, trait, k):
                g.give_unit_named(p, unit)
        elif name == TINY_DUPLICATOR:
            for _ in range(k):
                _tiny_duplicator(g, p)
        else:
            _give(g, p, name, k)
    parts = _COMPONENTS.search(first)
    if parts:
        named = table.get("components")
        if named:
            for name in named:
                g.give_item(p, name)
        else:
            g.give_random_item(p, "component", int(parts.group(1)))
    gold, rerolls = _GOLD.search(first), _REROLLS.search(first)
    if gold:
        g.give_gold(p, float(gold.group(1)))
    if rerolls:
        p.free_rerolls += int(rerolls.group(1))


game_hook("pick", *TOURS[2:], note=NO_UNLOCK)(_tour_pick)
game_hook("pick", *TOURS[:2])(_tour_pick)


FORM = "变身形态"  # u.state key: the per-star rows of the form a hero augment has given the unit


def _star_stats(sim, u) -> None:
    """Give the unit the base stats of its star level, as the engine does when it builds a unit.

    A champion a hero augment has changed takes them from its form.
    """
    form = u.state.get(FORM)
    if form:
        f = form.get(u.star) or form[max(form)]
        u.base_hp, u.base_ad, u.base_as = f["hp"], f["ad"], f["as"]
    else:
        cdef, i = u.cdef, u.star - 1
        u.base_hp, u.base_ad, u.base_as = cdef.hp[i], cdef.ad[i], cdef.as_by_star[i] or cdef.attack_speed
    sim.add(u, "hp", 0.0)  # recomputes maximum health; current health moves by the difference


def _ascend(sim, u) -> None:
    """Raise a unit to four stars in the middle of a fight; its bonuses and lost health stay."""
    u.star = 4
    _star_stats(sim, u)


@augment(
    *TOURS[:2],
    note=TOUR_NOTE + ", and so is the quest's unlock: with the star levels the text asks for in the fight, one K/DA champion (cheapest first) rises to 4 stars every 2.5 s; "
    "微型英雄复制器 is not in the dataset and is given as a 1-star copy of an owned 1-cost champion of the player's choice",
)
def kda_tour(sim, team, aug, n):
    # n[-1] = total star levels of K/DA champions the quest asks for
    trait = names_in(aug.desc)[0]
    period = (sim.gd.tables.get(aug.name) or {}).get("ascend_seconds")
    if not period or sim.trait_count[team].get(trait, 0) < n[-1] or sim.scratch[team].get("棱彩巡演"):
        return
    sim.scratch[team]["棱彩巡演"] = True  # both versions owned: one effect

    def ascend():
        pool = [u for u in sim.alive[team] if trait in u.traits and not u.summoned and u.star < 4]
        if pool:
            _ascend(sim, min(pool, key=lambda u: (u.cost, u.uid)))

    sim.every(period, ascend)


# ---------------------------------------------------------------------------------- team-wide stats
@augment("成吨的属性！")
def tons_of_stats(sim, team, aug, n):
    # n = (health, 物理加成 %, 法术加成 %, armor, magic resist, attack speed %, mana)
    units = list(sim.alive[team])
    for u in units:
        for stat, amount in zip(("hp", "ad_pct", "ap", "armor", "mr", "as_pct"), n, strict=False):
            sim.add(u, stat, amount)
    sim.after(0.0, lambda: [sim.gain_mana(u, n[6]) for u in units])  # once items have set their mana rules


@game_hook("pick", "暴击符文", "暴击符文+")
def crit_rune_gold(g, p, aug, n, **info):
    g.give_gold(p, n[0])


@augment("暴击符文", "暴击符文+")
def crit_rune(sim, team, aug, n):
    # n = (gold, crit chance %)
    for u in sim.alive[team]:
        sim.add(u, "crit", n[1])


@augment("星界赐福 I", "星界赐福 II", "星界赐福 III", note="every heal that overflows becomes shield, whatever its source; the shield has no duration")
def celestial_blessing(sim, team, aug, n):
    # n = (omnivamp %, shield cap)
    def mine(sim, u):  # no effect on breaking; marks this augment's shield among the unit's shields
        pass

    def soak(sim, u, source, healed, overheal):
        if overheal <= 0:
            return
        entry = next((s for s in u.shields if s[2] is mine and s[1] > sim.now and s[0] > 0), None)
        boost = 1.0 + u.shield_amp / 100.0
        room = n[1] - (entry[0] if entry else 0.0)
        gain = min(overheal * boost, room)
        if gain <= 0:
            return
        if entry is None:
            sim.shield(source, u, gain / boost, REST_OF_FIGHT, on_break=mine)
        else:
            entry[0] += gain
            u.shielded += gain

    for u in sim.alive[team]:
        sim.add(u, "omnivamp", n[0])
        u.h_heal.append(soak)


@augment("有用之材 I")
def scrap_gold(sim, team, aug, n):
    # n = (chance %, gold, the counter printed in the text)
    def fell(sim, dead, killer):
        if not dead.summoned and not dead.items and sim.rng.random() * 100.0 < n[0]:
            sim.give_gold(team, n[1])

    sim.team_death[team].append(fell)


# ---------------------------------------------------------------------------------- positions
@augment("拥抱 I", "拥抱 II")
def hugs(sim, team, aug, n):
    # n = (armor and magic resist per neighbour,)
    units = [u for u in sim.alive[team] if not u.summoned]
    for u in units:
        neighbours = sum(1 for a in units if DIST[u.hex][a.hex] == 1)
        sim.add(u, "armor", n[0] * neighbours)
        sim.add(u, "mr", n[0] * neighbours)


@augment("拳击课程", note="前排 is the front two rows, as the 编舞师 emblem's text uses the word")
def boxing_lessons(sim, team, aug, n):
    # n = (units per step, health per step)
    front = sum(1 for u in sim.alive[team] if not u.summoned and front_two_rows(sim, u))
    for u in sim.alive[team]:
        sim.add(u, "hp", n[1] * front / n[0])


@augment("核心位的觉悟", note="only a unit standing on the middle hex of the front row gets the bonus")
def centre_stage(sim, team, aug, n):
    # n = (damage amp %, max health %)
    for u in sim.alive[team]:
        if u.spec is not None and u.spec.hex == CENTRE_FRONT:
            sim.add(u, "amp", n[0])
            sim.add(u, "hp_pct", n[1])


@augment("是我，宝贝！", note="the 冠军格 is the right corner hex of the back row; its takedown count carries over from fight to fight")
def champion_hex(sim, team, aug, n):
    # n = (hexes, damage amp %, attack speed %, takedowns per drop, gold, ...)
    key = aug.name + "_击杀"

    def takedown(sim, u, victim):
        sim.bump_ctx(team, key, 1)
        if sim.ctx[team][key] % n[3] == 0:
            sim.give_gold(team, n[4])

    for u in sim.alive[team]:
        if u.spec is not None and u.spec.hex == BACK_RIGHT:
            sim.add(u, "amp", n[1])
            sim.add(u, "as_pct", n[2])
            u.h_takedown.append(takedown)


# ---------------------------------------------------------------------------------- attack speed
@augment("战斗机编队", "战斗机编队 II", note="the movement speed bonus has no number in the text and is not applied")
def fighter_squadron(sim, team, aug, n):
    # n = (attack speed %, health % under which it doubles)
    def scramble():  # at the start of the fight, so that a role changed by another augment counts
        for u in sim.alive[team]:
            if u.role in ROLES_SQUADRON:
                _double_below(sim, u, "as_pct", n[0], n[1])

    sim.after(0.0, scramble)


@augment("挑战者的优雅", note="a takedown while the bonus runs restarts its timer; the dash ends on the nearest free hex in attack range of the next target")
def challengers_grace(sim, team, aug, n):
    # n = (attack speed %, seconds)
    key = aug.name

    def expire(u):
        if u.state.get(key, -1.0) >= 0.0 and u.state[key] <= sim.now + 1e-9:
            u.state[key] = -1.0
            if u.alive:
                sim.add(u, "as_pct", -n[0])

    def grant(u):
        if u.state.get(key, -1.0) < 0.0:
            sim.add(u, "as_pct", n[0])
        u.state[key] = sim.now + n[1]
        sim.after(n[1], expire, u)

    def takedown(sim, u, victim):
        t = sim.acquire(u)
        if t is not None:
            _dash_into_range(sim, u, t)
        grant(u)

    for u in sim.alive[team]:
        grant(u)
        u.h_takedown.append(takedown)


# ---------------------------------------------------------------------------------- upgraded items
@augment("悬枪济世", note="the second target is the ally with the second lowest health share")
def gunblade_second(sim, team, aug, n):
    # n = (items, % of the heal given to a second ally); the heal itself is the item's own number
    name = _named(aug)

    def second(sim, u, dealt, pct):
        pool = sorted(sim.allies(u, include_self=False), key=lambda a: (a.hp / a.max_hp, a.uid))
        if len(pool) > 1:
            sim.heal(u, pool[1], dealt * pct / 100.0)

    for u in sim.alive[team]:
        for it in u.items:
            if name in (it.name, it.base_item):
                pct = it.desc_nums()[0] * n[1] / 100.0
                u.h_deal.append(lambda sim, u, t, dealt, kind, attack, skill, crit, pct=pct: second(sim, u, dealt, pct))


@augment("承诺之护")
def vow_of_promise(sim, team, aug, n):
    # n = (items, extra mana %, max health)
    name = _named(aug)
    for u in sim.alive[team]:
        for _ in range(_copies(u, name)):
            sim.add(u, "mana_mult", n[1] / 100.0)
            sim.add(u, "hp", n[2])


@augment("救赎盔甲", note="the carrier is healed too")
def redeeming_armor(sim, team, aug, n):
    # n = (items, seconds, hexes, % of missing health)
    name = _named(aug)

    def pulse(u):
        for a in sim.allies_within(u, int(n[2])):
            sim.heal(u, a, a.missing_hp * n[3] / 100.0)

    for u in sim.alive[team]:
        for _ in range(_copies(u, name)):
            sim.every(n[1], lambda u=u: pulse(u), owner=u)


def _growing_item(sim, team, aug, stat: str, gain: float, regen: float = 0.0) -> None:
    """An item that gains a stat for good with each takedown of its carrier.

    Items have no identity in the game state, so what the item has gained is a counter on the unit
    carrying it, and it only counts while that unit carries the item.
    """
    name, key = _named(aug), aug.name
    for u in sim.alive[team]:
        copies = _copies(u, name)
        if not copies:
            continue
        sim.add(u, stat, flag(u, key))
        if regen:
            sim.add(u, "mana_regen", regen * copies)

        def grow(sim, u, victim, amount=gain * copies):
            sim.bump_flag(u, key, amount)
            sim.add(u, stat, amount)

        u.h_takedown.append(grow)


GROWTH_NOTE = "what the item has gained is stored on its carrier and is lost to the item when it moves to another unit"


@augment("更要命的帽子", note=GROWTH_NOTE)
def deadlier_cap(sim, team, aug, n):
    # n = (items, mana regen, 法术加成 % per takedown)
    _growing_item(sim, team, aug, "ap", n[2], regen=n[1])


@augment("更要命的战刃", note=GROWTH_NOTE)
def deadlier_blade(sim, team, aug, n):
    # n = (items, takedowns per gain, 物理加成 % per gain)
    _growing_item(sim, team, aug, "ad_pct", n[2] / n[1])


# ---------------------------------------------------------------------------------- champions that change form
@cache
def _hero_form(skill_name: str) -> dict | None:
    """Per-star stats and skill numbers of a champion's hidden official form, found by its skill name.

    The form a hero augment turns its champion into is a row of the official champion file, hidden
    from the unit list; its skill carries the augment's name. ``GameData`` does not load these rows,
    so they are read from ``related/sources/official_*/chess.json``. Returns ``{star: {...}}`` or
    ``None`` when no file has such a form (the augment then only hands out the champion).
    """
    folder = repo_root() / "related" / "sources"
    for path in sorted(folder.glob("official_*/chess.json"), reverse=True):
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh).get("data", [])
        form = {}
        for row in data if isinstance(data, list) else data.values():
            rid = str(row.get("id") or "")
            if row.get("skillName") == skill_name and rid[:1] in ("1", "2", "3", "4"):
                form[int(rid[0])] = {
                    "hp": float(row["initHP"]), "ad": float(row["initAttackDamage"]), "as": float(row["attackSpeed"]),
                    "mana": float(row["initMP"]), "max_mana": float(row["maxMP"]),
                    "nums": nums(re.sub(r"<[^>]+>", " ", row["skillDesc"])),
                }  # fmt: skip
        if form:
            return form
    return None


def _form_nums(form: dict, u) -> tuple[float, ...]:
    """The numbers of the form's skill text at the unit's current star level."""
    return (form.get(u.star) or form[max(form)])["nums"]


def _take_form(sim, team, aug):
    """Turn the team's strongest champion named in the text into the form named like the augment.

    Returns ``(unit, form)``, or ``(None, None)`` when the champion is not fielded.
    """
    form = _hero_form(aug.name)
    name = _named(aug)
    u = next((x for x in sim.alive[team] if x.name == name and not x.summoned and strongest(sim, x)), None)
    if form is None or u is None:
        return None, None
    f = form.get(u.star) or form[max(form)]
    u.state[FORM] = form
    _star_stats(sim, u)
    u.max_mana, u.mana = f["max_mana"], f["mana"]
    if u.role != "fighter":  # what the engine gives a 战士 when it builds the unit
        cfg = sim.cfg
        u.role = "fighter"
        u.mana_on_attack = cfg.mana_on_attack.get("fighter", 0.0)
        stage = max(1, min(len(cfg.fighter_as_by_stage), sim.specs[team].stage))
        sim.add(u, "as_pct", cfg.fighter_as_by_stage[stage - 1])
    return u, form


DUST = "梦尘"


@augment(
    "我又蹦又唱",
    note="she lands on the free hex in reach next to the enemies with the fewest 梦尘 (her own hex counts); each 梦尘 deals its damage in equal parts, one a second",
)
def dancing_lillia(sim, team, aug, n):
    u, form = _take_form(sim, team, aug)
    if u is None:
        return
    # form numbers = (omnivamp %, hexes of the leap, damage, seconds of a 梦尘, damage of a 梦尘)
    sim.add(u, "omnivamp", _form_nums(form, u)[0])

    def dust(e, total, seconds):
        ticks = max(1, int(seconds))
        e.state[DUST] = e.state.get(DUST, 0) + 1
        sim.every(1.0, lambda: sim.damage(u, e, total / ticks, MAGIC, skill=True), owner=e, times=ticks)
        sim.after(seconds, lambda: e.state.__setitem__(DUST, e.state[DUST] - 1))

    def hop(c):
        v = _form_nums(form, u)
        foes = sim.targetable(sim.enemies(u))
        best = None
        for h in hg.WITHIN[u.hex][int(v[1])]:
            if h != u.hex and sim.grid[h] is not None:
                continue
            near = [e for e in foes if DIST[h][e.hex] <= 1]
            if near:
                rank = (min(e.state.get(DUST, 0) for e in near), -len(near), DIST[u.hex][h], h)
                if best is None or rank < best[0]:
                    best = (rank, h)
        if best is not None:
            sim.move_unit(u, best[1])
        ap = u.ap / 100.0
        for e in sim.enemies_within(u, 1):
            c.magic(e, v[2] * ap)
            if e.alive:
                dust(e, v[4] * ap, v[3])

    u.state["skill_override"] = hop


@augment(
    "救生员值班中",
    note="while sunbathing he is out of the fight (not targeted, not damaged, does not act); he dives next to the first ally under the stated health "
    "(or when an ally falls, or at once if he has no ally), and the 物理加成 he gains each second stops there",
)
def lifeguard_renekton(sim, team, aug, n):
    u, form = _take_form(sim, team, aug)
    if u is None:
        return

    def v():  # (物理加成 % a second, ally health %, shield seconds, shield, hexes, splash damage, slaps, damage per slap)
        return _form_nums(form, u)

    u.state["inert"] = True  # the engine's key for a unit that does not act
    sim.untargetable(u, REST_OF_FIGHT)
    u.invuln_until = sim.now + REST_OF_FIGHT  # area damage does not reach the beach either
    tan = sim.every(1.0, lambda: sim.add(u, "ad_pct", v()[0]), owner=u)

    def dive(ally=None):
        if not u.alive or not u.state.get("inert"):
            return
        x = v()
        tan[0] = False
        u.state["inert"] = False
        u.untargetable_until = u.invuln_until = sim.now
        if ally is not None and ally.alive:
            sim.shield(u, ally, x[3] * u.ap / 100.0, x[2])
            if DIST[u.hex][ally.hex] > 1:
                sim.move_unit(u, sim.free_hex_near(ally.hex))
        for e in sim.enemies_within(u, int(x[4])):
            sim.damage(u, e, x[5] * u.ad_mult, PHYS, skill=True)
        sim.after(0.0, sim._act, u)  # he joins the fight

    def slap(c):
        x = v()
        t = c.t
        for _ in range(int(x[6])):
            if t is None or not t.alive:
                t = sim.acquire(u)
                if t is None or DIST[u.hex][t.hex] > u.range:
                    break
            c.phys(t, x[7] * u.ad_mult)

    def watch():
        allies = [a for a in sim.alive[team] if a is not u]
        if not allies:
            dive()
        for a in allies:
            sim.at_hp_below(a, v()[1] / 100.0, lambda sim, a: dive(a))

    u.state["skill_override"] = slap
    sim.team_death[team].append(lambda sim, dead, killer: dive() if dead is not u else None)
    sim.after(0.0, watch)  # once every unit's health is set
