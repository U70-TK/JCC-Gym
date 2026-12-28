"""Augments, group 2 (后期收益 ... 心之钢之环).

Combat functions come first, then the hooks of the game loop. ``n`` is always the tuple of numbers
of the augment's own text; the comment under each ``def`` says what its entries are. Names of
items, champions and traits are read from the text too (``names_in`` / ``_named``). Keys this
module keeps in ``p.ctx`` / ``sim.ctx[team]`` start with the name of the augment that owns them.
"""

from __future__ import annotations

import re

from jccgym.content.common import own_row
from jccgym.content.registry import augment, game_hook
from jccgym.content.traits.origins import _HEARTSTEEL, _distinct
from jccgym.data.text import names_in
from jccgym.game.rewards import BASIC_COMPONENTS
from jccgym.game.state import COPIES, SHOP_SLOTS
from jccgym.sim.unit import MAGIC

ALIAS = {"暴风大剑": "暴风之剑"}  # the augment texts call the component 暴风大剑, the item data 暴风之剑
IDOL = "召唤:地狱偶像"
CONTRACT = "蒙多医生的唱片合约"  # the game lists it among a signed unit's items; it is a mark, not a carried item
ANVIL = "基础装备锻造器"
SKIP = "skip"
# Events between which a player can gain or merge things; effects that the game has no event for
# (a champion reaching a star level, a component arriving) are noticed at the next one of these.
WATCH = ("round_start", "buy", "reroll", "combat_end")
WATCH_NOTE = "noticed at the next round start, purchase, shop refresh or end of a fight, because the game has no event for it"
_COUNTED = re.compile(r"(\d+)个【([^】]*)】(?!弈子)")  # "1个【离子火花】弈子" is a unit of the trait, not the item of that name


def _named(aug) -> list[tuple[int, str]]:
    """``(count, name)`` for every "N个【name】" of the augment's text, in reading order."""
    return [(int(k), ALIAS.get(name, name)) for k, name in _COUNTED.findall(aug.desc)]


def _names(aug) -> list[str]:
    return [ALIAS.get(name, name) for name in names_in(aug.desc)]


def _give_named(g, p, aug) -> None:
    """Hand out what the text lists as "N个【name】": items and champions."""
    for count, name in _named(aug):
        if name in g.gd.item_by_name:
            for _ in range(count):
                g.give_item(p, name)
        elif g.key_of(name):
            g.give_unit_named(p, name, n=count)


def _one_of(names) -> dict:
    """Reward entry: one of these items, equally likely."""
    return {"any": [[1, [{"item": name}]] for name in names]}


def _with_trait(sim, team, name):
    """Fielded units of the team that have the trait."""
    return [u for u in sim.alive[team] if name in u.traits and not u.summoned]


# =================================================================================== combat
@augment("后期收益")
def late_game(sim, team, aug, n):
    # n = (xp per player-combat round, cost, % health, % attack speed, year in the augment's caption)
    for u in sim.alive[team]:
        if u.cost == n[1]:
            sim.add(u, "hp_pct", n[2])
            sim.add(u, "as_pct", n[3])


FOUR = "四之力"


@augment("四之力", note="counts the items of the fielded copy with the most items of the champion that was given")
def force_of_four(sim, team, aug, n):
    # n = (champions given, cost, items, health per that many items)
    key = sim.ctx[team].get(FOUR)
    held = [sum(1 for i in u.items if i.name != CONTRACT) for u in sim.alive[team] if u.key == key and not u.summoned]
    if not held or not max(held):
        return
    hp = n[3] * max(held) / n[2]
    for u in sim.alive[team]:
        sim.add(u, "hp", hp)


@augment("在剧院中永生", note="a statue is an inert body with the fallen unit's maximum health (times SimConfig.assumed['statue_hp_share'], default 1) and no resistances, because the text gives no statue stats; training dummies do not become statues")
def immortal_theatre(sim, team, aug, n):
    # n = (allies that become statues, seconds of 沉醉, champions given ...)
    mark = names_in(aug.desc)[0]
    share = sim.cfg.assumed.get("statue_hp_share", 1.0)
    left = [int(n[0])]

    def fallen(sim, dead, killer):
        if dead.state.get("雕像"):
            for e in sim.within(dead.hex, 1, 1 - team):
                sim.mark(e, mark, n[1], dead)
        elif left[0] > 0 and not dead.state.get("inert"):
            left[0] -= 1
            statue = sim.spawn_dummy(team, dead.hex, dead.max_hp * share)
            statue.state["雕像"] = True

    sim.team_death[team].append(fallen)


@augment("坚守防线")
def hold_the_line(sim, team, aug, n):
    # n = (法术加成 %, 物理加成 %) per unit in the front row, for the units of the two back rows
    fielded = [u for u in sim.alive[team] if u.spec is not None]
    front = sum(1 for u in fielded if own_row(u) == 0)
    for u in fielded:
        if own_row(u) >= 2:
            sim.add(u, "ap", n[0] * front)
            sim.add(u, "ad_pct", n[1] * front)


@augment("声浪高涨，心跳合拍！")
def sound_wave(sim, team, aug, n):
    # n = (mana spent in total, shield seconds, shield % of max health, champions given ...)
    band = _with_trait(sim, team, names_in(aug.desc)[0])
    spent = [0.0]

    def cast(sim, u):
        spent[0] += u.max_mana  # what the cast that just started took
        while spent[0] >= n[0]:
            spent[0] -= n[0]
            for m in band:
                if m.alive:
                    sim.shield(None, m, m.max_hp * n[2] / 100.0, n[1])

    for u in band:
        u.h_cast.append(cast)


@augment("夜空正被点亮", note="the three enemies with the most current health; each takes the share of its own maximum health")
def night_sky(sim, team, aug, n):
    # n = (seconds, enemies, % max health, per this many fielded 离子火花 units, % more, champions given ..., displayed %)
    fans = len(_with_trait(sim, team, names_in(aug.desc)[0]))
    pct = n[2] + n[4] * fans / n[3]

    def flash():
        for e in sorted(sim.alive[1 - team], key=lambda e: (-e.hp, e.uid))[: int(n[1])]:
            sim.damage(None, e, e.max_hp * pct / 100.0, MAGIC)

    sim.every(n[0], flash)


@augment("大剑溢流", note="a 暴风之剑 counts while it is carried as a component, not once it is built into an item")
def sword_overflow(sim, team, aug, n):
    # n = (swords given, % attack speed per sword)
    sword = _names(aug)[0]
    for u in sim.alive[team]:
        swords = sum(1 for i in u.items if i.name == sword)
        if swords:
            sim.add(u, "as_pct", n[1] * swords)


@augment("大而有力")
def big_and_strong(sim, team, aug, n):
    # n = (health, % max health)
    for u in sim.alive[team]:
        sim.add(u, "hp", n[0])
        sim.add(u, "hp_pct", n[1])


@augment("奇异二重奏", "奇异二重奏 II", "奇异二重奏 III", note="a pair is two adjacent allies with no other ally next to either of them")
def odd_duet(sim, team, aug, n):
    # n = (% damage reduction, % damage amp)
    near = {u.uid: sim.allies_within(u, 1, include_self=False) for u in sim.alive[team]}
    for u in sim.alive[team]:
        mates = near[u.uid]
        if len(mates) == 1 and len(near[mates[0].uid]) == 1:
            sim.add(u, "dr", n[0])
            sim.add(u, "amp", n[1])


@augment("好事成双 II")
def twins(sim, team, aug, n):
    # n = (copies, % 物理加成 and 法术加成, armor and magic resist, star level, champions given, their star level)
    by_name: dict[str, list] = {}
    for u in sim.alive[team]:
        if not u.summoned:
            by_name.setdefault(u.name, []).append(u)
    for same in by_name.values():
        if len(same) == n[0]:
            for u in same:
                sim.add(u, "ad_pct", n[1])
                sim.add(u, "ap", n[1])
                sim.add(u, "armor", n[2])
                sim.add(u, "mr", n[2])


ACADEMY = "宝宝学院_成长"


@augment("宝宝学院")
def baby_academy(sim, team, aug, n):
    # n = (% 物理加成 and 法术加成, % more per player combat, cost that gets it twice, displayed %, year in the caption)
    bonus = n[0] + sim.ctx[team].get(ACADEMY, 0.0)
    for u in sim.alive[team]:
        mine = bonus * 2 if u.cost == n[2] else bonus
        sim.add(u, "ad_pct", mine)
        sim.add(u, "ap", mine)

    def grow(sim):
        if sim.pvp:
            sim.bump_ctx(team, ACADEMY, n[1])

    sim.on_end.append(grow)


FEAST = "寄灭绝于偶像_击杀"


@augment("寄灭绝于偶像", note="an enemy death counts once however many 摇滚恶魔 units took part; the count is kept per player and 地狱偶像 gets the stats in every fight")
def idol_feast(sim, team, aug, n):
    # n = (takedowns per gain, health, % 物理加成 and 法术加成, champions given ..., displayed values)
    idols = [u for u in sim.alive[team] if u.key == IDOL]
    band = {u.uid for u in _with_trait(sim, team, names_in(aug.desc)[0])} | {u.uid for u in idols}

    def feed(times):
        for idol in idols:
            if idol.alive:
                sim.add(idol, "hp", n[1] * times)
                sim.add(idol, "ad_pct", n[2] * times)
                sim.add(idol, "ap", n[2] * times)

    earned = int(sim.ctx[team].get(FEAST, 0) // n[0])
    if earned:
        feed(earned)

    def fallen(sim, dead, killer):
        if (killer is not None and killer.uid in band) or band & dead.damagers:
            sim.bump_ctx(team, FEAST, 1)
            if sim.ctx[team][FEAST] % n[0] == 0:
                feed(1)

    sim.team_death[1 - team].append(fallen)


@augment("小分队", note="counts fielded units that have the trait; every unit that receives a member's 心之钢 bonus receives 140% of it again")
def small_squad(sim, team, aug, n):
    # n = (most 心之钢 units fielded, % by which their bonuses grow, champions given ...)
    name = names_in(aug.desc)[0]
    members = _with_trait(sim, team, name)
    if not members or len(members) > n[0] or sim.trait_tier[team].get(name, -1) < 0:
        return
    # the trait text lists each member's bonus as "name：value" (same reading as the trait itself)
    amounts = {who: float(v) for who, v in re.findall(r"([^\s：|]+)：(\d+(?:\.\d+)?)", sim.gd.trait(name).desc) if who in _HEARTSTEEL}
    for m in _distinct(members):
        key = m.name if m.name in amounts else "纹章"
        for u in sim.alive[team]:
            for stat in _HEARTSTEEL[key]:
                sim.add(u, stat, amounts[key] * n[1] / 100.0)


@augment("应急护盾")
def emergency_shield(sim, team, aug, n):
    # n = (armor and magic resist, health % threshold, armor and magic resist below it)
    def brace(sim, u):
        sim.add(u, "armor", n[2] - n[0])
        sim.add(u, "mr", n[2] - n[0])

    for u in sim.alive[team]:
        sim.add(u, "armor", n[0])
        sim.add(u, "mr", n[0])
        sim.at_hp_below(u, n[1] / 100.0, brace)


@augment("弈子套娃", note="the copy carries the fallen unit's items; a copy that falls leaves a copy too, down to 1 star; bonuses handed out when the fight started are not given again")
def nesting_dolls(sim, team, aug, n):
    # n = (units, copies, star levels lower, % health, free refreshes)
    def fallen(sim, dead, killer):
        star = dead.star - int(n[2])
        if star < 1 or dead.cdef.special or (dead.summoned and not dead.state.get("套娃")):
            return
        root = dead.owner if (dead.summoned and dead.owner is not None) else dead
        for _ in range(int(n[1])):
            doll = sim.spawn(team, dead.key, star, dead.hex, owner=root, hp_pct=n[3] - 100.0)
            doll.state["套娃"] = True
            doll.traits |= dead.traits
            if doll.role == "caster":
                doll.mana_regen += sim.cfg.caster_mana_regen
            for it in dead.items:  # what Combat.spawn_copy does, which cannot change the star level
                sim._give_item_stats(doll, it)
            sim._run_item_effects(doll)
            doll.hp = doll.max_hp

    sim.team_death[team].append(fallen)


@augment("彻夜摇滚")
def rock_all_night(sim, team, aug, n):
    # n = (% 物理加成 and 法术加成, seconds 地狱偶像 survives, % more, champions given ...)
    band = _with_trait(sim, team, names_in(aug.desc)[0])
    for u in band:
        sim.add(u, "ad_pct", n[0])
        sim.add(u, "ap", n[0])
    idol = next((u for u in sim.alive[team] if u.key == IDOL), None)
    if idol is None:
        return

    def louder():
        for u in band:
            if u.alive:
                sim.add(u, "ad_pct", n[2])
                sim.add(u, "ap", n[2])

    sim.every(n[1], louder, owner=idol)


STEEL = "心之钢_永久生命"


@augment("心之钢", note="an item cannot store stats here: the health is kept per player and goes to one carrier of 坚定之心 (the first on the board), who is also the one that earns it")
def steadfast_growth(sim, team, aug, n):
    # n = (items given, seconds, permanent max health, displayed total)
    name = names_in(aug.desc)[0]
    u = next((u for u in sim.alive[team] if not u.summoned and any(name in (i.name, i.base_item) for i in u.items)), None)
    if u is None:
        return
    sim.add(u, "hp", sim.ctx[team].get(STEEL, 0.0))

    def grow():
        sim.add(u, "hp", n[2])
        sim.bump_ctx(team, STEEL, n[2])

    sim.every(n[1], grow, owner=u)


# =================================================================================== game: gifts at pick time
@game_hook(
    "pick", "在剧院中永生", "基克的先驱", "声浪高涨，心跳合拍！", "夜空正被点亮", "大剑溢流", "大触打击乐之冕", "大触打击乐之环",
    "寄灭绝于偶像", "小分队", "彻夜摇滚", "心之钢", "心之钢之冕", "心之钢之环",
)  # fmt: skip
def named_gifts(g, p, aug, n, **info):
    _give_named(g, p, aug)


@game_hook("pick", "嘀个痛快！ I")
def rolling_for_days(g, p, aug, n, **info):
    # n = (free refreshes,)
    p.free_rerolls += int(n[0])


@game_hook("pick", "嘀嘀街区", "嘀嘀街区加强版")
def trade_sector(g, p, aug, n, **info):
    # n = (free refreshes per round, gold)
    p.add_mod("free_rerolls_per_round", n[0])
    p.free_rerolls += int(n[0])  # this round's one as well
    g.give_gold(p, n[1])


@game_hook("pick", "四之力")
def force_of_four_pick(g, p, aug, n, **info):
    keys = g.available(p, int(n[1]))
    if keys:
        key = g.rng.choice(keys)
        p.ctx[FOUR] = key
        for _ in range(int(n[0])):
            g.give_unit(p, key, 1, from_pool=True)


@game_hook("pick", "四分之三拍", "四分之四拍")
def time_signature(g, p, aug, n, **info):
    # n = (gold, player health, free refreshes, rounds, champions, their cost)
    g.give_gold(p, n[0])
    g.heal_player(p, n[1])
    p.free_rerolls += int(n[2])
    g.after_rounds(p, int(n[3]), [{"unit": {"cost": int(n[5]), "n": int(n[4])}}])


@game_hook("pick", "四喜临门", note="the shop shows five random 2-star 4-cost champions; one may be bought for the gold of its three copies, or none (the text gives no price)")
def four_joys(g, p, aug, n, **info):
    # n = (star level, cost, gold)
    g.give_gold(p, n[2])
    keys = list(g.available(p, int(n[1])))
    g.rng.shuffle(keys)
    if keys:
        g.ask(p, aug, keys[:SHOP_SLOTS] + [SKIP])


@game_hook("choice", "四喜临门")
def four_joys_buy(g, p, aug, n, **info):
    key, star = info["option"], int(n[0])
    if key not in g.cost:
        return
    price = g.price(key) * COPIES[star - 1]
    if p.gold >= price:
        g.give_gold(p, -price)
        g.give_unit(p, key, star, from_pool=True)


@game_hook("pick", "团队建设")
def building_an_army(g, p, aug, n, **info):
    # n = (duplicators now, player combats until the next one, highest cost it copies, displayed countdown)
    _give_named(g, p, aug)
    g.after_rounds(p, int(n[1]), [{"item": _names(aug)[0]}], pvp=True)


@game_hook("pick", "坦克学徒", "射手学徒")
def apprentice(g, p, aug, n, **info):
    # n = (player combats until the second component,)
    now, later = _names(aug)
    g.give_item(p, now)
    g.after_rounds(p, int(n[0]), [{"item": later}], pvp=True)


@game_hook("pick", "大百宝袋")
def big_grab_bag(g, p, aug, n, **info):
    # n = (random components, gold, reforgers)
    g.give_random_item(p, "component", int(n[0]))
    g.give_gold(p, n[1])
    _give_named(g, p, aug)


@game_hook("pick", "小小福袋")
def small_grab_bag(g, p, aug, n, **info):
    # n = (random components,)
    g.give_random_item(p, "component", int(n[0]))


@game_hook("pick", "对冲基金")
def hedge_fund(g, p, aug, n, **info):
    # n = (interest cap, gold, gold per interest step)
    p.add_mod("interest_cap", n[0] - g.gd.economy["interest"]["cap"])
    g.give_gold(p, n[1])


@game_hook("pick", "属性叠属性", "属性叠属性 II", note="the stat consumables are the four 护符 of the dataset, one at random each; the game lets only 离子火花 units use them")
def stat_stacks(g, p, aug, n, **info):
    # n = (rounds between deliveries, consumables, displayed countdown)
    charms = [i.name for i in g.gd.items_of("consumable") if i.name.endswith("护符")]
    if charms:
        entries = [_one_of(charms)] * int(n[1])
        g.grant(p, entries)
        g.after_rounds(p, int(n[0]), entries, every=int(n[0]), times=0)


@game_hook("pick", "带之工匠 I", "带之工匠 II")
def belt_artisan(g, p, aug, n, **info):
    # n = (items now,) or (items now, rounds, items then)
    part = _names(aug)[0]
    pool = [x for x in g.item_pool("completed") if part in (g.gd.item(x).recipe or ())]
    if pool:
        g.grant(p, [_one_of(pool)] * int(n[0]))
        if len(n) > 2:
            g.after_rounds(p, int(n[1]), [_one_of(pool)] * int(n[2]))


GLOVES_NOTE = "recommended-item lists are not in the data, so 秘法手套 keeps rolling random completed items; only the 拳套 and the gold are given"


@game_hook("pick", "幸运手套", note=GLOVES_NOTE)
def lucky_gloves(g, p, aug, n, **info):
    # n = (gloves, gold)
    _give_named(g, p, aug)
    g.give_gold(p, n[1])


@game_hook("pick", "幸运手套+", note=GLOVES_NOTE)
def lucky_gloves_plus(g, p, aug, n, **info):
    # n = (gloves, player combats until one more)
    _give_named(g, p, aug)
    g.after_rounds(p, int(n[1]), [{"item": _names(aug)[1]}], pvp=True)


@game_hook("pick", "弈子套娃")
def nesting_dolls_pick(g, p, aug, n, **info):
    p.free_rerolls += int(n[4])


@game_hook("pick", "弈子配送", "弈子配送+", "弈子配送++")
def unit_delivery(g, p, aug, n, **info):
    # n = (champions now, their cost, rounds, champions then)
    g.give_random_unit(p, int(n[1]), int(n[0]))
    g.after_rounds(p, int(n[2]), [{"unit": {"cost": int(n[1]), "n": int(n[3])}}])


@game_hook("pick", "强化之能量")
def augmented_power(g, p, aug, n, **info):
    p.add_mod("augment_tier_shift", 1)  # "提高一阶": one tier, read by the next augment offer


# =================================================================================== game: later effects
@game_hook("round_start", "后期收益")
def late_game_xp(g, p, aug, n, **info):
    if info.get("kind") == "pvp":
        g.give_xp(p, n[0])


@game_hook("level_up", "大买特买")
def shopping_spree(g, p, aug, n, **info):
    # n = (added to the level, gold)
    p.free_rerolls += int(info["level"] + n[0])


@game_hook("pick", "大买特买")
def shopping_spree_pick(g, p, aug, n, **info):
    g.give_gold(p, n[1])


@game_hook("combat_end", "存心失利")
def calculated_loss(g, p, aug, n, **info):
    # n = (gold,); "一次" free refresh
    if info.get("lost"):
        g.give_gold(p, n[0])
        p.free_rerolls += 1


@game_hook("pick", "弑君突刺")
def kingslayer_pick(g, p, aug, n, **info):
    # n = (gold per win, gold per win over a healthier player, gold now)
    g.give_gold(p, n[2])


@game_hook("combat_end", "弑君突刺", note="the two players' health is compared as it stood before the fight")
def kingslayer(g, p, aug, n, **info):
    if not (info.get("pvp") and info.get("won")):
        return
    other = info["opponent"]
    # the second player of a pair is settled after the first, whose loss has already been taken off
    before = other.hp + (p.progress.get("player_damage_round", 0.0) if info.get("side") == 1 else 0.0)
    g.give_gold(p, n[1] if before > p.hp else n[0])


QUEST = "基础装备大冒险"


def _different_component(g, p) -> None:
    got = p.ctx.setdefault(QUEST + "_已得", [])
    name = g.rng.choice([c for c in BASIC_COMPONENTS if c not in got] or list(BASIC_COMPONENTS))
    got.append(name)
    g.give_item(p, name)


@game_hook("pick", "基础装备大冒险", note="once the seven wins are used up, every further win pays the gold")
def component_quest(g, p, aug, n, **info):
    # n = (components now, gold now, wins that pay a component, components per win, gold per win after that)
    p.ctx[QUEST + "_已得"] = []
    p.ctx[QUEST + "_胜场"] = 0
    for _ in range(int(n[0])):
        _different_component(g, p)
    g.give_gold(p, n[1])


@game_hook("combat_end", "基础装备大冒险")
def component_quest_win(g, p, aug, n, **info):
    if not (info.get("pvp") and info.get("won")):
        return
    wins = p.ctx.get(QUEST + "_胜场", 0)
    if wins < n[2]:
        p.ctx[QUEST + "_胜场"] = wins + 1
        for _ in range(int(n[3])):
            _different_component(g, p)
    else:
        g.give_gold(p, n[4])


# 基础装备自助餐. The game has no event for "an item arrives", so the item bench is compared with
# what it held at the last event. Kept between events: how many of each component lie loose on the
# item bench, and four totals: loose components, components on champions (plus two for every item
# the player has crafted, so that equipping and crafting cancel out), component anvils on the bench
# and component armories still open (so that the component chosen from an anvil is not swapped
# again). What the sum of the totals has grown by is what arrived.
BUFFET = "基础装备自助餐"
BUFFET_LOOSE = BUFFET + "_散件"
BUFFET_CAROUSEL = BUFFET + "_选秀"


def _buffet_count(g, p) -> tuple[dict, list]:
    items = g.gd.item_by_name
    loose: dict[str, int] = {}
    for x in p.items:
        if x in items and items[x].category == "component":
            loose[x] = loose.get(x, 0) + 1
    held = sum(1 for _i, u in p.units() for x in u.items if x in items and items[x].category == "component")
    armories = sum(1 for c in p.pending if c.kind == "item" and c.options and all(o in BASIC_COMPONENTS for o in c.options))
    return loose, [sum(loose.values()), held + 2 * int(p.stats.get("crafted", 0)), p.items.count(ANVIL), armories]


def _buffet(g, p, aug, n, **info):
    old, old_loose = p.ctx.get(BUFFET), p.ctx.get(BUFFET_LOOSE, {})
    loose, now = _buffet_count(g, p)
    if old is not None:
        fresh = {name: k - old_loose.get(name, 0) for name, k in loose.items()}  # new on the bench, by name
        arrived = now[0] - old[0] + now[2] - old[2] + now[3] - old[3]
        if not p.ctx.get(BUFFET_CAROUSEL):  # after a carousel the champion's own component is left on it
            arrived += now[1] - old[1]
        arrived -= max(0, now[2] - old[2])  # an anvil that came as an anvil
        arrived -= sum(k for name, k in fresh.items() if k > 0 and name not in BASIC_COMPONENTS)  # a 金铲铲 is kept
        i = len(p.items) - 1
        while arrived > 0 and i >= 0:  # what arrived is at the end of the bench
            name = p.items[i]
            if name in BASIC_COMPONENTS and fresh.get(name, 0) > 0:
                p.items[i : i + 1] = [ANVIL] * int(n[0])
                fresh[name] -= 1
                arrived -= 1
            i -= 1
        loose, now = _buffet_count(g, p)
    p.ctx[BUFFET], p.ctx[BUFFET_LOOSE] = now, loose


@game_hook(
    "pick", BUFFET,
    note="components that reach the item bench are swapped for anvils at the next round start, purchase, shop refresh or end of a fight (the game has no item event); "
    "a component that arrives on a champion (carousel) stays on it",
)  # fmt: skip
def component_buffet(g, p, aug, n, **info):
    # n = (anvils per component, random components now, options an anvil shows)
    for _ in range(int(n[0] * n[1])):
        g.give_item(p, ANVIL)
    p.ctx[BUFFET_LOOSE], p.ctx[BUFFET] = _buffet_count(g, p)
    p.ctx[BUFFET_CAROUSEL] = 1 if g.kind == "carousel" else 0


@game_hook("round_start", BUFFET)
def component_buffet_round(g, p, aug, n, **info):
    _buffet(g, p, aug, n)
    p.ctx[BUFFET_CAROUSEL] = 1 if info.get("kind") == "carousel" else 0


for _event in WATCH[1:]:
    game_hook(_event, BUFFET)(_buffet)


def _reached(p, key: str, star: int) -> list:
    """Units at ``star`` or above that were not there at the last call (their ids are kept in ``p.ctx[key]``)."""
    seen = p.ctx.get(key)
    now = [u for _i, u in p.units() if u.star >= star]
    p.ctx[key] = [u.uid for u in now]
    return [] if seen is None else [u for u in now if u.uid not in seen]


TWINS = "好事成双_三星"


@game_hook("pick", "好事成双 II", note="a champion reaching 3 stars is " + WATCH_NOTE)
def twins_pick(g, p, aug, n, **info):
    _reached(p, TWINS, int(n[3]))  # those already there earn nothing


def _twins_watch(g, p, aug, n, **info):
    for _ in range(8):  # a champion that was given can complete another three-star unit
        fresh = _reached(p, TWINS, int(n[3]))
        if not fresh:
            return
        for u in fresh:
            for _ in range(int(n[4])):
                g.give_unit(p, u.key, int(n[5]), from_pool=True)


SUPERSTAR = "巨星能量_二星"


@game_hook("pick", "巨星能量", note="the free champion is a random K/DA champion the player has access to; a K/DA champion reaching 2 stars is " + WATCH_NOTE)
def superstar_pick(g, p, aug, n, **info):
    # n = (K/DA units upgraded, star level, free K/DA champions, champions given ...)
    _give_named(g, p, aug)
    _reached(p, SUPERSTAR, int(n[1]))


def _superstar_watch(g, p, aug, n, **info):
    band = names_in(aug.desc)[0]
    for _ in range(8):  # the free champion can complete another two-star unit
        fresh = [u for u in _reached(p, SUPERSTAR, int(n[1])) if band in g.unit_traits(u)]
        if not fresh:
            return
        pool = [c.key for c in g.gd.roster if band in c.traits and c.key in g.available(p, c.cost)]
        for _u in fresh:
            for _ in range(int(n[2]) if pool else 0):
                g.give_unit(p, g.rng.choice(pool), 1, from_pool=True)


for _event in WATCH:
    game_hook(_event, "好事成双 II")(_twins_watch)
    game_hook(_event, "巨星能量")(_superstar_watch)


LUXURY = "奢侈品订购"


def _luxury_package(g, p, n) -> None:
    st = p.ctx[LUXURY]
    for _ in range(int(n[1]) if st["five"] else 0):
        g.give_unit(p, st["five"], 1, from_pool=True)
    for _ in range(int(n[3]) if st["one"] else 0):
        g.give_unit(p, st["one"], int(n[4]), from_pool=True)
    g.give_gold(p, n[6])


@game_hook("pick", LUXURY, note="the two champions are rolled once and every package holds the same ones (the text shows them as 弈子：？？？)")
def luxury_subscription(g, p, aug, n, **info):
    # n = (packages, 5-cost champions, 5, 2-star champions, 2, their cost, gold, later stages that bring it again)
    five, one = g.available(p, int(n[2])), g.available(p, int(n[5]))
    p.ctx[LUXURY] = {
        "five": g.rng.choice(five) if five else "", "one": g.rng.choice(one) if one else "",
        "left": int(n[7]), "stage": g.stage,
    }  # fmt: skip
    _luxury_package(g, p, n)


@game_hook("round_start", LUXURY)
def luxury_subscription_stage(g, p, aug, n, **info):
    st = p.ctx.get(LUXURY)
    if st and st["left"] > 0 and info["stage"] > st["stage"]:
        st["left"] -= 1
        st["stage"] = info["stage"]
        _luxury_package(g, p, n)


AIRDROP = "弈子空投"


@game_hook("pick", AIRDROP, note="the drops go on for the rest of the game, each one a round later and a champion larger than the last")
def airdrop(g, p, aug, n, **info):
    # n = (champions now, their cost, rounds until the next drop, champions then, growth of both per drop)
    g.give_random_unit(p, int(n[1]), int(n[0]))
    p.ctx[AIRDROP] = {"left": int(n[2]), "wait": int(n[2]), "count": int(n[3])}


@game_hook("round_start", AIRDROP)
def airdrop_round(g, p, aug, n, **info):
    st = p.ctx.get(AIRDROP)
    if not st:
        return
    st["left"] -= 1
    if st["left"] <= 0:
        g.give_random_unit(p, int(n[1]), st["count"])
        st["wait"] += int(n[4])
        st["count"] += int(n[4])
        st["left"] = st["wait"]


BOOSTER = "强化宝盒"


def _booster_pack(g, p) -> None:
    table = g.gd.tables.get(BOOSTER, {}).get("packs_by_stage")
    if table:
        stage = max(min(table), min(max(table), g.stage))
        g.grant(p, [{"any": table[stage]}])


@game_hook("pick", BOOSTER, note="what a pack holds is the TFT Set 19 table by stage (configs/game/tables/augments_2.yaml); 全息 is a look and changes nothing")
def booster_box(g, p, aug, n, **info):
    # n = (later stages that bring a pack, holographic champions per pack)
    _booster_pack(g, p)
    p.ctx[BOOSTER] = {"left": int(n[0]), "stage": g.stage}


@game_hook("round_start", BOOSTER)
def booster_box_stage(g, p, aug, n, **info):
    st = p.ctx.get(BOOSTER)
    if st and st["left"] > 0 and info["stage"] > st["stage"]:
        st["left"] -= 1
        st["stage"] = info["stage"]
        _booster_pack(g, p)


WARPATH = "征战之路"


@game_hook("pick", WARPATH, note="the chest is the TFT Set 19 one (configs/game/tables/augments_2.yaml): three 5-cost champions, two completed-item anvils and a 2-star 4-cost champion")
def warpath(g, p, aug, n, **info):
    # n = (star level, cost, player damage to deal, displayed progress)
    g.give_random_unit(p, int(n[1]), 1, int(n[0]))
    p.ctx[WARPATH + "_起点"] = p.stats.get("player_damage", 0.0)


def _warpath_watch(g, p, aug, n, **info):
    if p.ctx.get(WARPATH + "_已领"):
        return
    if p.stats.get("player_damage", 0.0) - p.ctx.get(WARPATH + "_起点", 0.0) >= n[2]:
        p.ctx[WARPATH + "_已领"] = 1
        g.grant(p, g.gd.tables.get(WARPATH, {}).get("chest", []))


# the damage of a fight is booked when the loser is settled, which can be after the winner's own
# combat_end; the start of the next round catches that case
game_hook("combat_end", WARPATH)(_warpath_watch)
game_hook("round_start", WARPATH)(_warpath_watch)
