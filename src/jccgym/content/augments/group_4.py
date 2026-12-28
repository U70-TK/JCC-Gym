"""Augments, group 4 (棱彩巡演 … 白银命运).

Combat functions come first, the hooks of the game loop after them. Every number is read from the
augment's own text (``n``), from the text of the trait or item it talks about, or from
``configs/game/tables/augments_4.yaml`` where JCC publishes none (each table names its source).
State kept between rounds lives in ``p.ctx`` under keys that start with the augment's name.
"""

from __future__ import annotations

import re

from jccgym.content.common import flag, own_row, stage_range, strongest
from jccgym.content.registry import augment, game_hook
from jccgym.data.text import names_in, nums
from jccgym.game.rewards import BASIC_COMPONENTS
from jccgym.game.state import BENCH, COPIES
from jccgym.sim.hexgrid import ROWS_PER_SIDE
from jccgym.sim.unit import MAGIC, PHYS, TRUE

BASE_AP = 100.0  # every unit starts at 100 法术加成 (Unit.__init__)
EQUIPMENT = ("component", "completed", "radiant", "artifact", "support", "emblem")  # 装备, as opposed to consumables
# Names the augment texts use for things the item data lists under another name.
ALIAS = {"神器锻造器": "神器装备锻造器", "暴风大剑": "暴风之剑"}
_LISTED = re.compile(r"(\d+|一)(?:个|件|把)(?:(\d)星)?【([^】]+)】")

TD = "棱彩巡演：真实伤害"
ION = "棱彩巡演：离子火花"
SOLO = "独自升级"
CAREER = "生涯规划"
BLEND = "水乳交融"


# ---------------------------------------------------------------------------------- helpers
def _each_unit(sim, team, apply, period: float = 0.5):
    """Run ``apply(u)`` once for every unit of the team: those fielded now and summons as they appear.

    Returns the function that looks for new units, for callers that need it done at a given moment.
    """
    seen: set[int] = set()

    def sweep() -> None:
        for u in list(sim.alive[team]):
            if u.uid not in seen:
                seen.add(u.uid)
                apply(u)

    sweep()
    sim.every(period, sweep)
    return sweep


def _team_stat(sim, team, stat: str, value: float):
    """Give the whole team ``value`` of a stat (summons included). Returns ``change(new_value)``."""
    now = [value]
    sweep = _each_unit(sim, team, lambda u: sim.add(u, stat, now[0]))

    def change(new: float) -> None:
        sweep()
        for u in sim.alive[team]:
            sim.add(u, stat, new - now[0])
        now[0] = new

    return change


def _carries(u, name: str) -> int:
    """How many copies of an item (or of its radiant version) a combat unit carries."""
    return sum(1 for it in u.items if it.name == name or it.base_item == name)


def _sentence(aug, k: int) -> str:
    return aug.desc.split("。")[k]


def _listed(text: str) -> list[tuple[str, int, int]]:
    """``(name, count, star)`` of everything a text lists as ``N个【name】`` / ``N个2星【name】``."""
    out = []
    for count, star, name in _LISTED.findall(text):
        out.append((ALIAS.get(name, name), int(count) if count.isdigit() else 1, int(star or 1)))
    return out


def _give_listed(g, p, text: str) -> None:
    """Hand out the items, consumables and champions a sentence lists."""
    for name, count, star in _listed(text):
        if name in g.gd.item_by_name:
            for _ in range(count):
                g.give_item(p, name)
        else:
            g.give_unit_named(p, name, star, count)


def _item_entries(g, text: str) -> list[dict]:
    """The items a sentence lists, as reward entries (for ``g.after_rounds``)."""
    return [{"item": name, "n": count} for name, count, _star in _listed(text) if name in g.gd.item_by_name]


def _pick_listed(k: int):
    """A ``pick`` hook that hands out what sentence ``k`` of the augment's text lists."""

    def pick(g, p, aug, n, **info):
        _give_listed(g, p, _sentence(aug, k))

    return pick


def _top_tier(gd, trait: str) -> int:
    """Index of a trait's highest tier: the "(5)真实伤害" / "(7)离子火花" the 棱彩巡演 quests ask for."""
    return len(gd.trait(trait).breakpoints) - 1


# ---------------------------------------------------------------------------------- combat: team stats
@augment("治疗法球 I", "治疗法球 II")
def healing_orbs(sim, team, aug, n):
    # n = (heal,)
    def orb(sim, dead, killer):
        near = sim.nearest(dead, sim.alive[team], 1)
        if near:
            sim.heal(None, near[0], n[0])

    sim.team_death[1 - team].append(orb)


def _ramp(stat: str):
    def fn(sim, team, aug, n):
        # n = (items given, value at the start, seconds, value from then on)
        change = _team_stat(sim, team, stat, n[1])
        sim.after(n[2], change, n[3])

    return fn


augment("泪流成河")(_ramp("mana_regen"))
augment("浓缩咖啡")(_ramp("as_pct"))


@augment("珠光莲花 I", "珠光莲花 II")
def pearlescent_lotus(sim, team, aug, n):
    # I: n = (crit %, crit damage of further 技能暴击 sources); II: n = (crit %, crit damage %, the same)
    def give(u):
        sim.add(u, "crit", n[0])
        if len(n) > 2:
            sim.add(u, "crit_dmg", n[1])
        u.ability_crit += 1  # what further sources add is SimConfig.ability_crit_extra

    _each_unit(sim, team, give)


@augment("正义报复", note="a 光明版正义之手 counts as a 正义之手")
def righteous_retribution(sim, team, aug, n):
    # n = (copies given, crit %, crit damage of further 技能暴击 sources)
    hand = names_in(aug.desc)[0]
    for u in sim.alive[team]:
        if _carries(u, hand):
            sim.add(u, "crit", n[1])
            u.ability_crit += 1


@augment("法杖溢流")
def rod_overflow(sim, team, aug, n):
    # n = (rods given, attack speed % per rod)
    rod = names_in(aug.desc)[0]
    for u in sim.alive[team]:
        rods = sum(1 for it in u.items if it.name == rod)
        if rods:
            sim.add(u, "as_pct", n[1] * rods)


def _project(stat: str):
    def fn(sim, team, aug, n):
        # n = (items needed, health, bonus, components given)
        for u in sim.alive[team]:
            if len(u.items) >= n[0]:
                sim.add(u, "hp", n[1])
                sim.add(u, stat, n[2])

    return fn


augment("源计划上行链路")(_project("mana_regen"))
augment("源计划植入")(_project("ad_pct"))


@augment("20674", "20866")  # 水乳交融: two entries with one name, 30% and 25%
def blend(sim, team, aug, n):
    # n = (emblems given, anvils given, attack speed %, year of the tournament in the flavour line)
    trait = sim.ctx[team].get(BLEND + "_特质")
    for u in sim.alive[team]:
        if trait in u.traits:
            sim.add(u, "as_pct", n[2])


@augment("灵活摇摆")
def flexible(sim, team, aug, n):
    # n = (emblems at once, emblems per stage, health per emblem carried)
    emblems = sum(1 for u in sim.alive[team] for it in u.items if it.category == "emblem")
    if emblems:
        _team_stat(sim, team, "hp", n[2] * emblems)


@augment("甜点")
def dessert(sim, team, aug, n):
    # n = (anvils given, per this many items, health, the counter printed in the text, year)
    items = sum(len(u.items) for u in sim.alive[team])
    if items:
        _team_stat(sim, team, "hp", n[2] * items / n[1])


@augment("洗耳恭听")
def all_ears(sim, team, aug, n):
    # n = (% more from the 爵士乐 trait, ...). The trait (content.traits.origins.jazz) gives every unit its
    # tier's % health and % damage amp per active non-unique trait, 爵士乐 members half as much again at (4).
    tier = sim.trait_tier[team].get("爵士乐", -1)
    if tier < 0:
        return
    t = sim.gd.trait("爵士乐")
    base = t.tier_nums(min(tier, 1))
    extra = t.tier_nums(2)[0] / 100.0 if tier >= 2 else 0.0
    active = sum(1 for name, k in sim.trait_tier[team].items() if k >= 0 and not sim.gd.trait(name).unique)
    more = active * (1.0 + extra) * n[0] / 100.0
    for u in sim.alive[team]:
        if "爵士乐" in u.traits:
            sim.add(u, "hp_pct", base[0] * more)
            sim.add(u, "amp", base[1] * more)


@augment("玻璃大炮 I", "玻璃大炮 II")
def glass_cannon(sim, team, aug, n):
    # n = (% health at the start, damage amp %)
    back = [u for u in sim.alive[team] if u.spec is not None and own_row(u) == ROWS_PER_SIDE - 1]
    for u in back:
        sim.add(u, "amp", n[1])

    def wound():  # the fight setup fills every unit's health after the augments have run
        for u in back:
            if u.alive:
                u.hp = min(u.hp, u.max_hp * n[0] / 100.0)

    sim.after(0.0, wound)


# ---------------------------------------------------------------------------------- combat: timed effects
@augment("爆点 I", "爆点 II")
def beat_drop(sim, team, aug, n):
    # n = (seconds, team heal as % of max health, true damage as % of each enemy's max health)
    def drop():
        for u in list(sim.alive[team]):
            sim.heal(None, u, u.max_hp * n[1] / 100.0)
        for e in list(sim.alive[1 - team]):
            sim.damage(None, e, e.max_hp * n[2] / 100.0, TRUE)

    sim.after(n[0], drop)


@augment("灵魂唤醒")
def soul_awakening(sim, team, aug, n):
    # n = (物理加成 and 法术加成 % per second, seconds, % bonus true damage at full stacks)
    stacks = [0]

    def bonus(sim, u, tg, dealt, kind, attack, skill, crit):
        if attack or skill:
            sim.damage(u, tg, dealt * n[2] / 100.0, TRUE)

    def tick():
        stacks[0] += 1
        for u in sim.alive[team]:
            sim.add(u, "ad_pct", n[0])
            sim.add(u, "ap", n[0])
            if stacks[0] == int(n[1]):
                u.h_deal.append(bonus)

    sim.every(1.0, tick, times=int(n[1]))


@augment("男爵幻域", note="the tank items and their odds are the TFT list (JCC names none)")
def barons_lair(sim, team, aug, n):
    # n = (seconds, 物理加成 and 法术加成 % per second from then on, year)
    def tick():
        for u in sim.alive[team]:
            sim.add(u, "ad_pct", n[1])
            sim.add(u, "ap", n[1])

    sim.every(1.0, tick, first=n[0])


@augment("炽天使之拥", note='"110%法术加成" is read as 110 above the base 100 (any carrier has 110 in total); checked once a second')
def seraphs_embrace(sim, team, aug, n):
    # n = (staffs given, 法术加成 needed, mana regen)
    staff = names_in(aug.desc)[0]
    for u in sim.alive[team]:
        copies = _carries(u, staff)
        if not copies:
            continue
        on = [False]

        def check(u=u, copies=copies, on=on):
            want = u.ap - BASE_AP >= n[1]
            if want != on[0]:
                on[0] = want
                sim.add(u, "mana_regen", n[2] * copies * (1 if want else -1))

        sim.every(1.0, check, owner=u, first=0.0)


@augment("电火花 I", "电火花 II", note='"附近" is within 1 hex; every unit counts the attacks it takes and cools down on its own')
def sparks(sim, team, aug, n):
    # n = (attacks taken, damage at the lowest stage, at the highest, cooldown seconds)
    amount = stage_range(sim, team, n[1], n[2])

    def arm(u):
        st = {"hits": 0, "ready": 0.0}

        def struck(sim, u, src, dealt, kind, attack, skill):
            if not attack:
                return
            st["hits"] += 1
            if st["hits"] >= n[0] and sim.now >= st["ready"]:
                st["hits"] = 0
                st["ready"] = sim.now + n[3]
                for e in sim.enemies_within(u, 1):
                    sim.damage(u, e, amount, MAGIC)

        u.h_hurt.append(struck)

    _each_unit(sim, team, arm)


# ---------------------------------------------------------------------------------- combat: 生涯规划
@augment(
    CAREER,
    note="the roll is made at every 经纪人 pulse (fight start, then each 5 seconds) while the 聚光灯 unit lives; "
    "the 35 gold counts this gold and the gold the (4) trait drops",
)
def career_planning(sim, team, aug, n):
    # n = (emblems given, % chance, gold, gold to collect, ...). The pulse and the unit are those of
    # content.traits.classes.manager: the unit on the 聚光灯格, else the one carrying the most items.
    tier = sim.trait_tier[team].get("经纪人", -1)
    if tier < 0:
        return
    t = sim.gd.trait("经纪人")
    period = nums(t.desc)[1]
    drop = t.tier_nums(2)[0] if tier >= 2 else 0.0
    ctx, units = sim.ctx[team], list(sim.alive[team])
    if "聚光灯" in ctx:
        star = next((u for u in units if u.spec is not None and u.spec.hex == ctx["聚光灯"]), None)
    else:
        star = max(units, key=lambda u: (len(u.items), u.cost, u.star, -u.uid), default=None)
    if star is None:
        return

    def pulse():
        gold = drop  # paid by the trait itself; only counted here
        if sim.rng.random() * 100.0 < n[1]:
            sim.give_gold(team, n[2])
            gold += n[2]
        if gold:
            sim.bump_ctx(team, CAREER + "_金币", gold)

    pulse()
    sim.every(period, pulse, owner=star)


# ---------------------------------------------------------------------------------- combat: 独自升级
@augment(SOLO)
def solo_leveling(sim, team, aug, n):
    # n = (combat rounds, team size, xp per takedown, components afterwards)
    replaced = sim.ctx[team].get(SOLO + "_队伍", 0)  # set by solo_start for the fights the augment covers
    if not replaced:
        return
    more = 100.0 * (replaced / max(1, len(sim.alive[team])) - 1.0)
    for u in sim.alive[team]:
        for stat in ("hp_pct", "ad_pct", "ap"):
            sim.add(u, stat, more)
        u.h_takedown.append(lambda sim, u, victim: sim.reward(team, "xp", n[2]))


# ---------------------------------------------------------------------------------- combat: 棱彩巡演：真实伤害
@augment(TD, TD + "+")
def true_damage_tour(sim, team, aug, n):
    """Once the quest is done, (5) 真实伤害 plays at its prismatic tier (numbers: augments_4.yaml)."""
    ctx = sim.ctx[team]
    seq = ctx.get(TD + "_序列", "")
    top = _top_tier(sim.gd, "真实伤害")
    if not seq or ctx.get(TD + "_进度", 0) < len(seq) or sim.trait_tier[team].get("真实伤害", -1) < top:
        return
    tier = sim.gd.trait("真实伤害").tier_nums(top)  # (% true damage, bling per kill, bling per win, ...): what the trait applied
    pr = sim.gd.tables[TD]["prismatic"]
    more = (pr["true_damage_pct"] - tier[0]) / 100.0

    def bonus(sim, u, tg, dealt, kind, attack, skill, crit):
        if attack or skill:
            sim.damage(u, tg, dealt * more, TRUE)

    for u in sim.alive[team]:
        if "真实伤害" in u.traits:
            u.h_deal.append(bonus)

    def end(sim):  # runs after the trait's own end-of-fight hook
        if sim.pvp and sim.winner == team and ctx.get("真实伤害面", "A") == "A":
            kills = sim.events[team].get("kills", 0)
            sim.bump_ctx(team, "珠光贵气", (pr["bling_per_kill"] - tier[1]) * kills + pr["bling_per_win"] - tier[2])

    sim.on_end.append(end)


# ---------------------------------------------------------------------------------- combat: champion augments
def _strongest_named(sim, team, name: str):
    return next((u for u in sim.alive[team] if u.name == name and not u.summoned and strongest(sim, u)), None)


def _become(sim, u, aug, form: dict, role: str) -> None:
    """Give a unit the body of the champion version an augment describes (see augments_4.yaml).

    Runs during fight setup, before item effects and passives. The base champion's passive belongs
    to the skill that is replaced, and the engine finds it by ``u.key`` later in the setup, so the
    key is hidden until the fight starts.
    """
    cfg, i = sim.cfg, u.star - 1
    by_stage = cfg.fighter_as_by_stage
    fighter_as = by_stage[max(1, min(len(by_stage), sim.specs[u.team].stage)) - 1]
    if u.role == "caster":  # undo what Combat._make_unit gave the old role, then give the new one its own
        u.mana_regen -= cfg.caster_mana_regen
    elif u.role == "fighter":
        u.as_pct -= fighter_as
    u.role = role
    u.mana_on_attack = cfg.mana_on_attack.get(role, 0.0)
    if role == "caster":
        u.mana_regen += cfg.caster_mana_regen
    elif role == "fighter":
        u.as_pct += fighter_as
    u.base_ad, u.base_as, u.range = float(form["ad"][i]), float(form["attack_speed"]), int(form["range"])
    sim.add(u, "armor", form["armor"] - u.cdef.armor)
    sim.add(u, "mr", form["mr"] - u.cdef.mr)
    u.mana += form["mana"][0] - u.cdef.mana_start
    u.max_mana = float(form["mana"][1])
    u.base_hp = float(form["hp"][i])
    sim.add(u, "hp", 0.0)  # recomputes maximum health from the new base
    key = u.key
    u.key = f"{key}#{aug.name}"
    sim.after(0.0, setattr, u, "key", key)


@augment(
    "爆梗重拳",
    note="stats and skill of the new 瑟提 are the official champion rows named 爆梗重拳; he keeps his traits; "
    "the executed enemy flies to the edge of the board, and a chained one flies on from where the last one stood",
)
def punchline(sim, team, aug, n):
    u = _strongest_named(sim, team, names_in(aug.desc)[0])
    form = sim.gd.tables.get(aug.name + "_英雄")
    if u is None or not form:
        return
    _become(sim, u, aug, form, "fighter")  # "成为一个物理战士"
    i = u.star - 1
    d = nums(form["skill_desc"])  # (punch at 1 star, execute below % health, knock-back damage at 1 star, 本命: % 物理加成 against tanks)
    biased = bool(flag(u, "本命"))

    def ad_mult(t) -> float:
        return u.ad_mult + (d[3] / 100.0 if biased and t.role == "tank" else 0.0)

    def punch(c):
        if c.t is None:
            return
        flown: set[int] = set()

        def finish(e, origin: int) -> None:
            if not e.alive or e.uid in flown or e.hp >= e.max_hp * d[1] / 100.0:
                return
            flown.add(e.uid)
            behind = [x for x in c.line(e, origin=origin) if x is not e]
            here = e.hex
            c.sim.execute(u, e)
            if e.alive:  # something kept it on its feet
                return
            for x in behind:
                c.phys(x, form["knock_ad"][i] * ad_mult(x))
            for x in behind:
                finish(x, here)

        c.phys(c.t, form["punch_ad"][i] * ad_mult(c.t) + form["punch_ap"][i] * u.ap / 100.0)
        finish(c.t, u.hex)

    u.state["skill_override"] = punch
    if biased:
        u.h_out.append(lambda sim, u, t, amount, kind, attack, skill: amount * ad_mult(t) / u.ad_mult if attack else amount)


@augment(
    "狂斧渐强音",
    note="stats and skill of the new 奥拉夫 are the official champion rows named 狂斧渐强音; he keeps his traits; "
    "each of the 3 attacks throws one axe per cast made so far",
)
def axe_crescendo(sim, team, aug, n):
    u = _strongest_named(sim, team, names_in(aug.desc)[0])
    form = sim.gd.tables.get(aug.name + "_英雄")
    if u is None or not form:
        return
    _become(sim, u, aug, form, "marksman")  # "成为一个远程物理射手"
    i = u.star - 1
    d = nums(form["skill_desc"])  # (attacks, damage at 1 star, axes added per cast)

    def throw(sim, u, t):
        for _ in range(int(1 + (u.cast_count - 1) * d[2])):
            sim.damage(u, t, form["axe_ad"][i] * u.ad_mult + form["axe_ap"][i] * u.ap / 100.0, PHYS, skill=True)

    u.state["skill_override"] = lambda c: c.empower(int(d[0]), throw)


# ================================================================================== game hooks
game_hook(
    "pick", "法师之冕", "法师之环", "海之歌之冕", "海之歌之环", "爵士乐之冕", "爵士乐之环",
    "正义报复", "法杖溢流", "泪流成河", "浓缩咖啡", "炽天使之拥", "爆梗重拳", "狂斧渐强音", "甜点", CAREER,
)(_pick_listed(0))  # fmt: skip
game_hook("pick", "洗耳恭听", "源计划上行链路", "源计划植入")(_pick_listed(1))


@game_hook("pick", "20674", "20866")
def blend_pick(g, p, aug, n, **info):
    emblem = g.rng.choice(g.item_pool("emblem"))
    g.give_item(p, emblem)
    p.ctx[BLEND + "_特质"] = g.gd.item(emblem).grants_trait
    _give_listed(g, p, _sentence(aug, 0))  # the 成装锻造器


@game_hook("pick", "法师学徒")
def apprentice(g, p, aug, n, **info):
    # n = (player combats until the second item,)
    _give_listed(g, p, _sentence(aug, 0))
    g.after_rounds(p, int(n[0]), _item_entries(g, _sentence(aug, 1)), pvp=True)


@game_hook("pick", "活体锻炉")
def living_forge(g, p, aug, n, **info):
    # n = (player combats between anvils, anvils)
    anvil = _item_entries(g, aug.desc)
    g.grant(p, anvil)
    g.after_rounds(p, int(n[0]), anvil, pvp=True, every=int(n[0]), times=0)


@game_hook("pick", "珍藏财宝III")
def hoarded_treasure(g, p, aug, n, **info):
    # n = (further rounds, components each time)
    loot = [{"component": int(n[1])}]
    g.grant(p, loot)
    g.after_rounds(p, 1, loot, every=1, times=int(n[0]))


@game_hook("pick", "版税")
def royalties(g, p, aug, n, **info):
    # n = (crowns, gold now, gold every round)
    _give_listed(g, p, _sentence(aug, 0))
    g.give_gold(p, n[1])
    p.add_mod("income", n[2])


@game_hook("pick", "男爵幻域")
def barons_lair_pick(g, p, aug, n, **info):
    g.grant(p, g.gd.tables[aug.name + "_坦克装备"])


@game_hook("reroll", "棱彩门票", note="only refreshes the player makes count, not the new shop of each round")
def prismatic_ticket(g, p, aug, n, **info):
    # n = (% chance, free refreshes)
    if g.rng.random() * 100.0 < n[0]:
        p.free_rerolls += int(n[1])


@game_hook("combat_end", "武者之心，灭而后生")
def warriors_heart(g, p, aug, n, lost=False, pvp=False, **info):
    # n = (losses that pay, champions, their cost, components, year)
    key = aug.name + "_次数"
    if pvp and lost and p.ctx.get(key, 0) < n[0]:
        p.ctx[key] = p.ctx.get(key, 0) + 1
        g.give_random_unit(p, int(n[2]), int(n[1]))
        g.give_random_item(p, "component", int(n[3]))


@game_hook("combat_end", "清晰头脑")
def clear_mind(g, p, aug, n, pvp=False, **info):
    if pvp and not p.bench():
        g.give_xp(p, n[0])


@game_hook("pick", "物尽其用", "物尽其用+")
def waste_not_pick(g, p, aug, n, **info):
    # 物尽其用: n = (gold, xp per round); 物尽其用+: n = (gold, xp at once, xp per round)
    g.give_gold(p, n[0])
    if len(n) > 2:
        g.give_xp(p, n[1])


@game_hook("combat_end", "物尽其用", "物尽其用+", note="消耗品 are the items of the categories consumable and special (anvils, 本命选择器, 幸运装备宝箱 ...)")
def waste_not(g, p, aug, n, pvp=False, **info):
    if pvp and not any(g.gd.item(name).category in EQUIPMENT for name in p.items):
        g.give_xp(p, n[-1])


# ---------------------------------------------------------------------------------- champions over time
@game_hook("pick", "游神的盟友")
def wandering_ally_pick(g, p, aug, n, **info):
    # n = (copies, cost)
    keys = g.available(p, int(n[1]))
    if keys:
        p.ctx[aug.name + "_弈子"] = g.rng.choice(keys)
        wandering_ally(g, p, aug, n)


@game_hook("level_up", "游神的盟友")
def wandering_ally(g, p, aug, n, **info):
    key = p.ctx.get(aug.name + "_弈子")
    for _ in range(int(n[0]) if key else 0):
        g.give_unit(p, key, 1, from_pool=True)


@game_hook("level_up", "游神的眷顾", note="a level reached before the augment was picked pays nothing")
def wandering_favour(g, p, aug, n, level=0, **info):
    # n = (the levels ..., anvils, options of an anvil); GameRules.armory_choices is that number of options
    if level in n[:-2]:
        g.grant(p, [{"anvil": "component", "n": int(n[-2])}])


@game_hook("level_up", "生日礼物", note="below level 5 the champion is a 1-cost (the text gives only the maximum)")
def birthday_present(g, p, aug, n, level=0, **info):
    # n = (champions, star, gold, level minus this is the cost, highest cost)
    g.give_random_unit(p, int(max(1, min(n[4], level - n[3]))), int(n[0]), star=int(n[1]))
    g.give_gold(p, n[2])


def _reunion(g, p, n, level: int) -> None:
    # n = (champions, star, cost, level, components, level, champions, star, cost, year)
    if level == n[3]:
        g.give_random_item(p, "component", int(n[4]))
    elif level == n[5]:
        g.give_random_unit(p, int(n[8]), int(n[6]), star=int(n[7]))


@game_hook("pick", "生日聚会", note="a level already reached when the augment is picked pays at once")
def birthday_reunion_pick(g, p, aug, n, **info):
    g.give_random_unit(p, int(n[2]), int(n[0]), star=int(n[1]))
    for level in range(1, p.level + 1):
        _reunion(g, p, n, level)


@game_hook("level_up", "生日聚会")
def birthday_reunion(g, p, aug, n, level=0, **info):
    _reunion(g, p, n, level)


# ---------------------------------------------------------------------------------- 潘朵拉
@game_hook("pick", "潘朵拉的备战席")
def pandoras_bench_pick(g, p, aug, n, **info):
    g.give_gold(p, n[1])


@game_hook("round_start", "潘朵拉的备战席", note="the new champion has the old one's star level and items, not its permanent bonuses")
def pandoras_bench(g, p, aug, n, **info):
    # n = (bench slots counted from the right, gold)
    last = len(p.slots)
    for slot in range(last - int(n[0]), last):
        old = p.slots[slot]
        if old is None:
            continue
        pool = [k for k in g.available(p, g.cost[old.key]) if k != old.key]
        if not pool:
            continue
        p.slots[slot] = None
        g.pool.give(old.key, COPIES[old.star - 1])
        new = g.give_unit(p, g.rng.choice(pool), old.star, from_pool=True, items=tuple(old.items))
        # give_unit uses the first free bench slot; put the unit back where the old one stood unless it merged away
        at = next((j for j, x in enumerate(p.slots) if x is new), -1)
        if at >= last - BENCH and at != slot and new.star == old.star and p.slots[slot] is None:
            p.slots[at], p.slots[slot] = None, new


PANDORA_ITEMS = ("潘朵拉的装备 I", "潘朵拉的装备 II", "潘朵拉的装备 III", "潘朵拉的装备 II+", "潘朵拉的装备 II++")


@game_hook("pick", *PANDORA_ITEMS)
def pandoras_items_pick(g, p, aug, n, **info):
    # n = (items[, gold]); III gives a radiant item, the others components
    g.give_random_item(p, "radiant" if "光明" in aug.desc else "component", int(n[0]))
    if len(n) > 1:
        g.give_gold(p, n[1])


@game_hook(
    "round_start", *PANDORA_ITEMS,
    note="an item on the bench becomes another of its kind (component, completed, radiant, artifact, support, emblem); "
    "金铲铲, 金锅锅, 冠冕 and consumables stay as they are",
)  # fmt: skip
def pandoras_items(g, p, aug, n, **info):
    for i, name in enumerate(p.items):
        kind = g.gd.item(name).category
        if name in BASIC_COMPONENTS:
            pool = BASIC_COMPONENTS
        elif kind in EQUIPMENT and kind != "component" and "冠冕" not in name:
            pool = g.item_pool(kind)
        else:
            continue
        p.items[i] = g.rng.choice([x for x in pool if x != name] or [name])


# ---------------------------------------------------------------------------------- emblems
@game_hook("pick", "灵活摇摆")
def flexible_pick(g, p, aug, n, **info):
    g.give_random_item(p, "emblem", int(n[0]))


@game_hook("round_start", "灵活摇摆")
def flexible_stage(g, p, aug, n, **info):
    if info.get("round") == 1:  # the first round of a stage
        g.give_random_item(p, "emblem", int(n[1]))


# ---------------------------------------------------------------------------------- 独自升级
@game_hook("pick", SOLO)
def solo_pick(g, p, aug, n, **info):
    p.ctx[SOLO + "_回合"] = int(n[0])


@game_hook(
    "combat_start", SOLO,
    note="only player combats are fought, so those are the 5 rounds; the unit fielded is the best one on the board "
    "(star, cost, items); 巨幅提升 has no number: its health, 物理加成 and 法术加成 are multiplied by the number of units it stands in for",
)  # fmt: skip
def solo_start(g, p, aug, n, team=None, pvp=False, **info):
    if not pvp or p.ctx.get(SOLO + "_回合", 0) <= 0 or not team.units:
        return
    ranked = sorted(team.units, key=lambda s: (-s.star, -g.cost.get(s.champ, 0), -len(s.items)))
    team.ctx[SOLO + "_队伍"] = len(team.units)  # read by solo_leveling in this fight only
    team.units = ranked[: int(n[1])]


@game_hook("combat_end", SOLO)
def solo_end(g, p, aug, n, pvp=False, **info):
    left = p.ctx.get(SOLO + "_回合", 0)
    if pvp and left > 0:
        p.ctx[SOLO + "_回合"] = left - 1
        if left == 1:
            g.give_random_item(p, "component", int(n[3]))


# ---------------------------------------------------------------------------------- 生涯规划
@game_hook("combat_end", CAREER)
def career_reward(g, p, aug, n, **info):
    if p.ctx.get(CAREER + "_金币", 0) >= n[3] and not p.ctx.get(CAREER + "_完成"):
        p.ctx[CAREER + "_完成"] = 1
        _give_listed(g, p, aug.desc.split("后，")[-1])


# ---------------------------------------------------------------------------------- other augments as rewards
@game_hook("pick", "白银命运", "白银命运+", "白银命运++")
def silver_destiny(g, p, aug, n, **info):
    # n = (augments, gold)
    g.give_gold(p, n[1])
    owned = {g.gd.augment_by_key[k].name for k in p.augments if k in g.gd.augment_by_key}
    pool = [a for a in g.gd.augments if a.tier == "silver" and a.name not in owned and not a.name.startswith("白银命运")]
    if g.rules.only_implemented_augments:
        pool = [a for a in pool if g.augment_implemented(a)] or pool
    for a in g.rng.sample(pool, min(len(pool), int(n[0]))):
        g.add_augment(p, a.key)


@game_hook(
    "pick", "混沌召唤",
    note="the ten outcomes are equally likely; 幸运装备推荐器 is the 幸运装备宝箱, the radiant chest is a choice of four radiant "
    "items, the 金蛋 is the augment of that name, and the 魔像's three items go to the item bench (no golem body)",
)  # fmt: skip
def call_to_chaos(g, p, aug, n, **info):
    # n = (gold, xp, completed anvils, free refreshes, chests, removers, component anvils, gold, removers,
    #      秘法手套, removers, different components, items of each kind on the golem)
    remover = "装备拆卸器"
    roll = g.rng.randrange(10)
    p.ctx[aug.name + "_结果"] = roll
    if roll == 0:
        g.give_gold(p, n[0])
    elif roll == 1:
        g.give_xp(p, n[1])
    elif roll == 2:
        g.grant(p, [{"anvil": "completed", "n": int(n[2])}])
        egg = next((a.key for a in g.gd.augments if a.name == "金蛋"), None)
        if egg is not None:
            g.add_augment(p, egg)
    elif roll == 3:
        p.free_rerolls += int(n[3])
    elif roll == 4:
        g.grant(p, [{"item": "幸运装备宝箱", "n": int(n[4])}, {"item": remover, "n": int(n[5])}])
    elif roll == 5:
        g.grant(p, [{"item": "金铲铲"}, {"item": "金锅锅"}, {"anvil": "component", "n": int(n[6])}])
    elif roll == 6:
        g.offer_items(p, "radiant")
        g.grant(p, [{"gold": n[7]}, {"item": remover, "n": int(n[8])}])
    elif roll == 7:
        g.grant(p, [{"item": "秘法手套", "n": int(n[9])}, {"item": remover, "n": int(n[10])}])
    elif roll == 8:
        for name in g.rng.sample(BASIC_COMPONENTS, int(n[11])):
            g.give_item(p, name)
    else:
        g.grant(p, [{kind: int(n[12])} for kind in ("radiant", "artifact", "completed")])


# ---------------------------------------------------------------------------------- 棱彩巡演
@game_hook(
    "pick", TD, TD + "+",
    note="champions, components, win/loss sequences and the prismatic tier (67% true damage; on the A side 10 珠光贵气 per kill "
    "and 30 per win) are the TFT ones; a wrong result does not reset the sequence; the entry without a JCC text gets the TFT contents",
)  # fmt: skip
def true_damage_tour_pick(g, p, aug, n, **info):
    # n = (champions, components, gold); the entry "x:棱彩巡演：真实伤害" has no text, so no n
    t = g.gd.tables[TD]
    units, parts, gold = (int(n[0]), int(n[1]), n[2]) if n else (len(t["units"]), len(t["components"]), t["gold"])
    for name in t["units"][:units]:
        g.give_unit_named(p, name)
    for name in t["components"][:parts]:
        g.give_item(p, name)
    g.give_gold(p, gold)
    p.ctx[TD + "_序列"] = g.rng.choice(t["sequences"])
    p.ctx[TD + "_进度"] = 0


@game_hook("combat_end", TD, TD + "+")
def true_damage_tour_step(g, p, aug, n, won=False, lost=False, pvp=False, **info):
    seq = p.ctx.get(TD + "_序列", "")
    done = int(p.ctx.get(TD + "_进度", 0))
    if not pvp or done >= len(seq) or g.trait_tiers(p).get("真实伤害", -1) < _top_tier(g.gd, "真实伤害"):
        return
    if (seq[done] == "W" and won) or (seq[done] == "L" and lost):
        p.ctx[TD + "_进度"] = done + 1


@game_hook(
    "pick", ION, ION + "+",
    note="champions and components are the TFT ones; the player cannot place the 粉丝签名会格, so it lies under a 2-star "
    "member whenever there is one; the (10) tier the quest unlocks has no published effect, so finishing it only sets a flag",
)  # fmt: skip
def ionic_spark_tour_pick(g, p, aug, n, **info):
    # n = (champions, items, gold, signatures)
    t = g.gd.tables[aug.name]
    for name in t["units"][: int(n[0])]:
        g.give_unit_named(p, name)
    for name in t["items"][: int(n[1])]:
        g.give_item(p, name)
    g.give_gold(p, n[2])


@game_hook("combat_start", ION, ION + "+")
def ionic_spark_tour_spot(g, p, aug, n, team=None, **info):
    if "签名格" in team.ctx:
        return
    for u in team.units:  # the 离子火花 trait counts a signature when a 2-star member stands on the spot
        traits = set(g.gd.champion(u.champ).traits) | set(u.extra_traits) | {g.gd.item(x).grants_trait for x in u.items}
        if u.star >= 2 and "离子火花" in traits:
            team.ctx["签名格"] = u.hex
            return


@game_hook("combat_end", ION, ION + "+")
def ionic_spark_tour_step(g, p, aug, n, **info):
    field = int(re.findall(r"【\((\d+)\)离子火花】", aug.desc)[-1])  # "然后登场【(10)离子火花】"
    if p.ctx.get("专辑签名", 0) >= n[3] and g.traits(p).get("离子火花", 0) >= field:
        p.ctx[ION + "_完成"] = 1
