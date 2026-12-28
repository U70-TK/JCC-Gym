"""Augments, group 5 (皮纳塔 ... 贪财+).

Combat functions come first, then the hooks of the game loop. ``n`` is always the tuple of numbers
of the augment's own text; the comment under each ``def`` says what its entries are. Keys this
module keeps in ``p.ctx`` / ``sim.ctx[team]`` start with the name of the augment that owns them.
"""

from __future__ import annotations

from jccgym.content.common import flag, front_two_rows
from jccgym.content.registry import augment, game_hook
from jccgym.data.gamedata import DUMMY_KEY
from jccgym.data.text import names_in, nums
from jccgym.sim.hexgrid import to_combat

BELT = "巨人腰带"
GLOVE = "秘法手套"
AGENT = "经纪人"
DUMMY_HEX = 3  # own-board hex of a 训练假人: the middle of the front row (a dummy takes no board slot)
DUMMY_NOTE = (
    "the health of a 训练假人 is not published: it has the base health of the dataset entry "
    "(SimConfig.assumed['dummy_hp'] replaces it) plus what its items give, and stands in the middle of the front row"
)


def _fielded(sim, team):
    """The units the player put on the board (no summons, no dummies)."""
    return [u for u in sim.alive[team] if not u.summoned]


def _whole_team(sim, team, give):
    """Run ``give(u)`` once for every unit of the team: those on the board now and the bodies that
    other augments add during setup (a 训练假人). Units summoned during the fight are not included."""
    done = set()

    def run():
        for u in sim.alive[team]:
            if u.uid not in done:
                done.add(u.uid)
                give(u)

    run()
    sim.after(0.0, run)


def _dummy(sim, team):
    hp = sim.cfg.assumed.get("dummy_hp", sim.gd.champion(DUMMY_KEY).hp[0])
    return sim.spawn_dummy(team, to_combat(DUMMY_HEX, team), hp)


def _carry(sim, u, name):
    """Put an item on a body made during fight setup: the stat line now, the effect when the engine
    runs the item effects of every unit (which happens after the augment functions)."""
    it = sim.gd.item(name)
    u.items.append(it)
    for stat, amount in it.stats.items():
        sim.add(u, stat, amount)


# =================================================================================== combat
PINATA = "皮纳塔_伤害"


@augment(
    "皮纳塔",
    note=DUMMY_NOTE + "; the damage counter carries over from fight to fight and ignores overkill; PvE rounds are "
    "not fought, so only player combats count",
)
def pinata(sim, team, aug, n):
    # n = (dummies, belts each carries, damage per drop, gold per drop)
    belt = names_in(aug.desc)[0]
    for _ in range(int(n[0])):
        d = _dummy(sim, team)
        for _ in range(int(n[1])):
            _carry(sim, d, belt)
    ctx = sim.ctx[team]

    def hurt(sim, u, src, dealt, kind, attack, skill):
        taken = dealt + min(0.0, u.hp)  # the part of the hit that found health or shield
        if taken <= 0:
            return
        sim.bump_ctx(team, PINATA, taken)
        while ctx[PINATA] >= n[2]:
            sim.bump_ctx(team, PINATA, -n[2])
            sim.give_gold(team, n[3])

    def arm():  # "你的训练假人": every dummy of the team, whichever augment made it
        for d in sim.alive[team]:
            if d.key == DUMMY_KEY:
                d.h_hurt.append(hurt)

    sim.after(0.0, arm)


@augment(
    "盔甲架",
    note=DUMMY_NOTE + "; JCC lists no tank items, so the glove draws from the tank items of the TFT reference "
    "(configs/game/tables/augments_5.yaml), uniformly and without repeats, each fight",
)
def armor_stand(sim, team, aug, n):
    # n = (dummies, gloves each carries)
    gd = sim.gd
    glove = gd.item(names_in(aug.desc)[1])
    pool = [x for x in gd.tables.get("盔甲架_坦克装备", ()) if x in gd.item_by_name]
    for _ in range(int(n[0])):
        d = _dummy(sim, team)
        for _ in range(int(n[1])):
            # The glove is not put into d.items: its own effect would roll from every item. Its stat
            # line is applied here and the rolled items are carried as real items instead.
            for stat, amount in glove.stats.items():
                sim.add(d, stat, amount)
            rolled = sim.rng.sample(pool, min(int(glove.desc_nums()[0]), len(pool)))
            d.state.setdefault("glove_items", []).extend(rolled)
            for name in rolled:
                _carry(sim, d, name)


@augment("腰带溢流")
def belt_overflow(sim, team, aug, n):
    # n = (belts given, extra health per belt)
    def pad(u):
        belts = sum(1 for it in u.items if it.name == BELT)
        if belts:
            sim.add(u, "hp", n[1] * belts)

    _whole_team(sim, team, pad)


@augment("科学狂人", note="each fielded unit is rolled once, with even odds, and keeps its size for the rest of the game; summoned units are not rolled")
def mad_scientist(sim, team, aug, n):
    # n = (max health %, 物理加成 and 法术加成, damage reduction %, attack speed %)
    for u in _fielded(sim, team):
        size = flag(u, "科学狂人")  # 1 = bigger, 2 = smaller
        if not size:
            size = 1 if sim.rng.random() < 0.5 else 2
            sim.bump_flag(u, "科学狂人", size)
        if size == 1:
            sim.add(u, "hp_pct", n[0])
            sim.add(u, "ad_pct", n[1])
            sim.add(u, "ap", n[1])
        else:
            sim.add(u, "dr", n[2])
            sim.add(u, "as_pct", n[3])


@augment("稀有珍藏", note="units summoned during the fight do not get the bonus")
def rare_collection(sim, team, aug, n):
    # n = (per champion, health, attack speed %, shown totals ...)
    rare = len({u.name for u in _fielded(sim, team) if u.cdef.unlockable}) / n[0]

    def collect(u):
        sim.add(u, "hp", n[1] * rare)
        sim.add(u, "as_pct", n[2] * rare)

    if rare:
        _whole_team(sim, team, collect)


@augment("纵深 I", "纵深 II", "纵深 III", note="a unit gains the bonus once for each other fielded ally that shares at least one trait with it")
def depth(sim, team, aug, n):
    # n = (per ally, 物理加成 %, 法术加成, armor, magic resist)
    units = _fielded(sim, team)
    for u in units:
        k = sum(1 for a in units if a is not u and a.traits & u.traits) / n[0]
        if k:
            sim.add(u, "ad_pct", n[1] * k)
            sim.add(u, "ap", n[2] * k)
            sim.add(u, "armor", n[3] * k)
            sim.add(u, "mr", n[4] * k)


@augment("腐蚀", note="the enemies that start the fight in their own front two rows; armor and magic resist do not go below 0")
def corrosion(sim, team, aug, n):
    # n = (seconds, armor and magic resist lost)
    def corrode():
        for e in sim.alive[1 - team]:
            if front_two_rows(sim, e):
                sim.add(e, "armor", -min(n[1], max(0.0, e.armor)))
                sim.add(e, "mr", -min(n[1], max(0.0, e.mr)))

    sim.every(n[0], corrode)


WEAVE_MANA, WEAVE_GOT = "纺织魔法_法力", "纺织魔法_已得"


@augment(
    "纺织魔法",
    note="a cast spends the caster's maximum mana; '进度0/3' is read as at most 3 extra components in a game; PvE "
    "rounds are not fought, so only casts in player combats count",
)
def spellweaving(sim, team, aug, n):
    # n = (components now, mana per reward, components per reward, shown progress, most rewards, shown mana, mana per reward)
    ctx = sim.ctx[team]

    def spent(sim, caster):
        if ctx.get(WEAVE_GOT, 0) >= n[4]:
            return
        sim.bump_ctx(team, WEAVE_MANA, caster.max_mana)
        while ctx[WEAVE_MANA] >= n[1] and ctx.get(WEAVE_GOT, 0) < n[4]:
            sim.bump_ctx(team, WEAVE_MANA, -n[1])
            sim.bump_ctx(team, WEAVE_GOT, 1)
            for _ in range(int(n[2])):
                sim.give_item(team, "component")

    sim.team_cast[team].append(spent)


LAST_STAND, LAST_STAND_HP = "绝境反击_损失", "绝境反击_上次"


@augment(
    "绝境反击",
    note="counts the player health lost after the augment was taken (the text shows the bonus starting at 0), health "
    "healed back included; units summoned during the fight do not get the bonus",
)
def last_stand(sim, team, aug, n):
    # n = (per health lost, health, attack speed %, shown totals ...)
    lost = sim.ctx[team].get(LAST_STAND, 0) / n[0]

    def rally(u):
        sim.add(u, "hp", n[1] * lost)
        sim.add(u, "as_pct", n[2] * lost)

    if lost > 0:
        _whole_team(sim, team, rally)


@augment(
    "股东大会",
    "股东大会+",
    note="经纪人格 is read as the 聚光灯格 of 经纪人, so the extra hexes need that trait active; like the trait's own hex "
    "they go to the units carrying the most items; the extra 50% applies to the stats and the mana, not to the gold",
)
def shareholders(sim, team, aug, n):
    # n = (extra hexes, max health % of a 经纪人 in a hex, extra share of the hex bonus %, ...)
    tier = sim.trait_tier[team].get(AGENT, -1)
    if tier < 0:
        return
    t = sim.gd.trait(AGENT)
    period = nums(t.desc)[1]
    stat = t.tier_nums(0)[0]
    mana = t.tier_nums(1)[0] if tier >= 1 else 0.0
    gold = t.tier_nums(2)[0] if tier >= 2 else 0.0
    # the trait's own hex, found the way the trait finds it (content/traits/classes.py)
    order = sorted(_fielded(sim, team), key=lambda u: (len(u.items), u.cost, u.star, -u.uid), reverse=True)
    if "聚光灯" in sim.ctx[team]:
        first = next((u for u in order if u.spec.hex == sim.ctx[team]["聚光灯"]), None)
    else:
        first = order[0] if order else None

    def light(u, share, pay):
        def proc():
            sim.add(u, "ad_pct", stat * share)
            sim.add(u, "ap", stat * share)
            if mana:
                sim.gain_mana(u, mana * share)
            if gold and pay:
                sim.give_gold(team, gold)

        proc()
        sim.every(period, proc, owner=u)

    more = n[2] / 100.0
    if first is not None and AGENT in first.traits:
        sim.add(first, "hp_pct", n[1])
        light(first, more, False)  # the trait already pays this hex's own bonus
    for u in [x for x in order if x is not first][: int(n[0])]:
        agent = AGENT in u.traits
        if agent:
            sim.add(u, "hp_pct", n[1])
        light(u, 1.0 + more if agent else 1.0, True)


# =================================================================================== game: one-off gains
def _give(g, p, name, count=1):
    """``获得count个【name】``: an item or consumable of the dataset, else a champion."""
    if name in g.gd.item_by_name:
        for _ in range(int(count)):
            g.give_item(p, name)
    else:
        g.give_unit_named(p, name, n=int(count))


@game_hook(
    "pick",
    "真实伤害之冕", "真实伤害之环", "离子火花之冕", "离子火花之环", "编舞师之冕", "编舞师之环", "舞者之冕", "舞者之环",
    "能量圣杯",
)  # fmt: skip
def named_gains(g, p, aug, n, **info):
    # the text is a list of "count个【name】" (能量圣杯 goes on to describe the item; those numbers have no name)
    for count, name in zip(n, names_in(aug.desc), strict=False):
        _give(g, p, name, count)


@game_hook("pick", "知识下载 I", "知识下载 II")
def knowledge_download(g, p, aug, n, **info):
    # n = (experience,)
    g.give_xp(p, n[0])


@game_hook("pick", "获得21金币", "获得28金币")
def gold_now(g, p, aug, n, **info):
    # n = (gold,)
    g.give_gold(p, n[0])


@game_hook("pick", "装备百宝袋 I")
def item_grab_bag(g, p, aug, n, **info):
    # n = (completed items,)
    g.give_random_item(p, "completed", int(n[0]))


@game_hook("pick", "纹章树")
def emblem_tree(g, p, aug, n, **info):
    # n = (emblems, gold)
    g.give_random_item(p, "emblem", int(n[0]))
    g.give_gold(p, n[1])


@game_hook("pick", "节外生枝", "节外生枝+")
def branching_out(g, p, aug, n, **info):
    # n = (emblems[, reforgers])
    g.give_random_item(p, "emblem", int(n[0]))
    if len(n) > 1:
        _give(g, p, "装备重铸器", n[1])


@game_hook("pick", "蔓延之根", "蔓延之根+")
def spreading_roots(g, p, aug, n, **info):
    # 蔓延之根: n = (emblems, rounds, emblems later); 蔓延之根+: n = (emblems, gold)
    g.give_random_item(p, "emblem", int(n[0]))
    if "回合后" in aug.desc:
        g.after_rounds(p, int(n[1]), [{"emblem": int(n[2])}])
    else:
        g.give_gold(p, n[1])


@game_hook("pick", "英勇福袋", "英勇福袋+", "英勇福袋++")
def heroic_grab_bag(g, p, aug, n, **info):
    # n = (lesser duplicators, gold, cost limit of the duplicator)
    _give(g, p, names_in(aug.desc)[0], n[0])
    g.give_gold(p, n[1])


@game_hook("pick", "秘法帮派", "秘法帮派 II", "秘法帮派 II+", "秘法帮派 II++")
def thieving_gang(g, p, aug, n, **info):
    # n = (gloves[, player combats until the next one[, gloves then]]); "另一个" is one glove
    _give(g, p, GLOVE, n[0])
    if len(n) > 1:
        g.after_rounds(p, int(n[1]), [{"item": GLOVE, "n": int(n[2]) if len(n) > 2 else 1}], pvp=True)


@game_hook("pick", "腰带溢流")
def belt_overflow_pick(g, p, aug, n, **info):
    _give(g, p, BELT, n[0])


@game_hook("pick", "认知过载")
def cognitive_overload(g, p, aug, n, **info):
    # n = (gold, units, their star, their cost, units, cost, units, cost, experience, shop refreshes)
    g.give_gold(p, n[0])
    g.give_random_unit(p, int(n[3]), int(n[1]), star=int(n[2]))
    g.give_random_unit(p, int(n[5]), int(n[4]))
    g.give_random_unit(p, int(n[7]), int(n[6]))
    g.give_xp(p, n[8])
    p.free_rerolls += int(n[9])


@game_hook(
    "pick",
    "蘑菇大礼包",
    "蘑菇大礼包 II",
    note="the three rewards are equally likely; the chance of a giant mushroom is not published, so none is rolled "
    "unless configs/game/tables/augments_5.yaml sets one",
)
def mushrooms(g, p, aug, n, **info):
    # n = (mushrooms, shop refreshes, experience, player health)
    giant = float(g.gd.tables.get("蘑菇大礼包", {}).get("giant_chance", 0.0))
    for _ in range(int(n[0])):
        size = 2 if g.rng.random() < giant else 1  # 巨型蘑菇: "双倍战利品"
        kind = g.rng.randrange(3)
        if kind == 0:
            p.free_rerolls += int(n[1]) * size
        elif kind == 1:
            g.give_xp(p, n[2] * size)
        else:
            g.heal_player(p, n[3] * size)


@game_hook("pick", "盲盒", "盲盒 II", note="any augment of the named tier the player does not own, 盲盒 II included; the gold is taken after it is granted")
def blind_box(g, p, aug, n, **info):
    # n = (augments, gold lost)
    tier = "prismatic" if "棱彩" in aug.desc else "gold" if "黄金" in aug.desc else "silver"
    owned = {g.gd.augment_by_key[k].name for k in p.augments if k in g.gd.augment_by_key}
    pool = [a for a in g.gd.augments if a.tier == tier and a.name not in owned]
    if g.rules.only_implemented_augments:
        pool = [a for a in pool if g.augment_implemented(a)] or pool
    for _ in range(int(n[0])):
        if pool:
            got = g.rng.choice(pool)
            pool = [a for a in pool if a.name != got.name]
            g.add_augment(p, got.key)
    g.give_gold(p, -n[1])


# =================================================================================== game: economy over time
@game_hook("pick", "贪财", "贪财+")
def greed_pick(g, p, aug, n, **info):
    # n = (gold now, gold at the start of each stage); the growing tactician is cosmetic
    g.give_gold(p, n[0])


@game_hook("round_start", "贪财", "贪财+")
def greed_stage(g, p, aug, n, **info):
    if info.get("round") == 1:
        g.give_gold(p, n[1])


@game_hook("pick", "花到上头")
def spend_it_pick(g, p, aug, n, **info):
    # n = (gold at the start of each player-combat round, gold now, gold per interest step)
    g.give_gold(p, n[1])


@game_hook("income", "花到上头")
def spend_it_income(g, p, aug, n, **info):
    info["income"]["interest"] = 0


@game_hook("round_start", "花到上头")
def spend_it_round(g, p, aug, n, **info):
    if info.get("kind") == "pvp":
        g.give_gold(p, n[0])


@game_hook("combat_end", "耐心学习", note="a draw counts as a loss, as it does for player damage")
def patient_study(g, p, aug, n, **info):
    # n = (experience after a win, experience after a loss)
    if info.get("pvp"):
        g.give_xp(p, n[0] if info.get("won") else n[1])


PATIENCE = "耐心是一种美德_已购买"


@game_hook("pick", "耐心是一种美德")
def patience_pick(g, p, aug, n, **info):
    # n = (refreshes now, free refreshes after a round without a purchase)
    p.free_rerolls += int(n[0])
    p.ctx[PATIENCE] = 0


@game_hook("buy", "耐心是一种美德")
def patience_buy(g, p, aug, n, **info):
    p.ctx[PATIENCE] = 1


@game_hook("round_start", "耐心是一种美德")
def patience_round(g, p, aug, n, **info):
    if not p.ctx.get(PATIENCE):
        p.free_rerolls += int(n[1])
    p.ctx[PATIENCE] = 0


CRAFTED = "精心打造_已合成"


@game_hook("pick", "精心打造", note="there is no hook for crafting: the refreshes arrive at the player's next purchase, sale, refresh or round boundary")
def well_crafted_pick(g, p, aug, n, **info):
    p.ctx[CRAFTED] = p.stats.get("crafted", 0)


def well_crafted(g, p, aug, n, **info):
    # n = (refreshes per completed item crafted)
    made = p.stats.get("crafted", 0)
    new = made - p.ctx.get(CRAFTED, made)
    if new > 0:
        p.free_rerolls += int(n[0] * new)
    p.ctx[CRAFTED] = made


for _event in ("round_start", "combat_start", "combat_end", "buy", "sell", "reroll"):
    game_hook(_event, "精心打造")(well_crafted)


@game_hook("pick", "纷乱头脑")
def scattered_mind_pick(g, p, aug, n, **info):
    # n = (champions, their cost, experience when the bench is full after a player combat)
    g.give_random_unit(p, int(n[1]), int(n[0]))


@game_hook("combat_end", "纷乱头脑")
def scattered_mind_end(g, p, aug, n, **info):
    if info.get("pvp") and p.free_bench() < 0:
        g.give_xp(p, n[2])


@game_hook("pick", "纺织魔法")
def spellweaving_pick(g, p, aug, n, **info):
    g.give_random_item(p, "component", int(n[0]))


@game_hook("round_start", "砍价高手", note="the player is handed a random champion still on the carousel when its turn comes (picks resolve in health order; there is no hook after the others have chosen)")
def haggler(g, p, aug, n, **info):
    # n = (player health, gold) on every carousel round
    if info.get("kind") != "carousel":
        return
    g.heal_player(p, n[0])
    g.give_gold(p, n[1])
    options = next((c.options for c in p.pending if c.kind == "carousel"), None)
    if options:
        p.pending = [c for c in p.pending if c.kind != "carousel"]  # "你无法选择你的选秀奖励"
        p.ctx["_carousel_pick"] = g.rng.randrange(len(options))


@game_hook("pick", "舞蹈派对", note="the two 编舞师 are drawn uniformly from the champions of that trait the player can find in the shop; only player combats are fought, so only they can drop gold")
def dance_party_pick(g, p, aug, n, **info):
    # n = (per survivor, chance %, gold, per fielded 编舞师, extra chance %, 编舞师 champions given, shown chance)
    trait = names_in(aug.desc)[0]
    pool = [k for k in g.gd.trait(trait).members if k in g.cost and (k not in g.unlockable or k in p.unlocked)]
    for _ in range(int(n[5]) if pool else 0):
        g.give_unit(p, g.rng.choice(pool), 1, from_pool=True)


@game_hook("combat_end", "舞蹈派对")
def dance_party_end(g, p, aug, n, **info):
    res = info.get("result")
    if res is None or not info.get("won"):
        return
    trait = names_in(aug.desc)[0]
    dancers = sum(1 for _i, u in p.board() if trait in g.unit_traits(u))
    chance = n[1] + n[4] * dancers / n[3]
    alive = int(res.units_left[info.get("side", 0)] / n[0])
    gold = sum(n[2] for _ in range(alive) if g.rng.random() * 100.0 < chance)
    if gold:
        g.give_gold(p, gold)


FORGED = "神力天铸_已领"


@game_hook("pick", "神力天铸")
def forged_pick(g, p, aug, n, **info):
    # n = (artifacts now, player health threshold, artifacts, completed items, components, year of the tournament)
    g.give_random_item(p, "artifact", int(n[0]))
    forged_check(g, p, aug, n)


@game_hook("round_start", "神力天铸")
@game_hook("combat_end", "神力天铸")
def forged_check(g, p, aug, n, **info):
    if p.hp <= n[1] and not p.ctx.get(FORGED):
        p.ctx[FORGED] = 1
        g.give_random_item(p, "artifact", int(n[2]))
        g.give_random_item(p, "completed", int(n[3]))
        g.give_random_item(p, "component", int(n[4]))


@game_hook("pick", "绝境反击")
def last_stand_pick(g, p, aug, n, **info):
    p.ctx[LAST_STAND_HP] = p.hp
    p.ctx.setdefault(LAST_STAND, 0)


@game_hook("round_start", "绝境反击")
@game_hook("combat_end", "绝境反击")
def last_stand_track(g, p, aug, n, **info):
    before = p.ctx.get(LAST_STAND_HP, p.hp)
    if p.hp < before:
        p.ctx[LAST_STAND] = p.ctx.get(LAST_STAND, 0) + before - p.hp
    p.ctx[LAST_STAND_HP] = p.hp


CURSED = "诅咒冠冕_战前"


@game_hook("pick", "诅咒冠冕", note="the game has no damage multiplier: the health lost in a lost or drawn player combat is taken a second time when the fight ends")
def cursed_crown_pick(g, p, aug, n, **info):
    # n = (team size, multiplier of the player damage taken)
    p.add_mod("team_size", n[0])


@game_hook("combat_start", "诅咒冠冕")
def cursed_crown_before(g, p, aug, n, **info):
    p.ctx[CURSED] = p.hp


@game_hook("combat_end", "诅咒冠冕")
def cursed_crown_after(g, p, aug, n, **info):
    before = p.ctx.pop(CURSED, None)
    if before is not None and info.get("pvp") and not info.get("won") and p.hp < before:
        g.heal_player(p, -(before - p.hp) * (n[1] - 1))


# =================================================================================== game: champions over time
COMMIT = "硬性承诺_特质"


def _commit_pay(g, p, n):
    trait = p.ctx.get(COMMIT)
    cost = min(g.stage, int(n[3]))
    members = [k for k in (g.gd.trait(trait).members if trait else ()) if k in g.cost and not g.gd.champion(k).special]
    pool = [k for k in members if k not in g.unlockable or k in p.unlocked] or members
    for _ in range(int(n[1]) if pool else 0):
        near = min(abs(g.cost[k] - cost) for k in pool)
        g.give_unit(p, g.rng.choice([k for k in pool if abs(g.cost[k] - cost) == near]), int(n[2]), from_pool=True)
    g.give_gold(p, n[4])


@game_hook("pick", "硬性承诺", note="when the trait has no champion of the stage's cost the nearest cost is given; champions still locked are given only if the trait has no others")
def hard_commit_pick(g, p, aug, n, **info):
    # n = (emblems, champions, their star, highest cost, gold)
    for _ in range(int(n[0])):
        emblem = g.rng.choice(g.item_pool("emblem"))
        g.give_item(p, emblem)
        p.ctx[COMMIT] = g.gd.item(emblem).grants_trait
    _commit_pay(g, p, n)


@game_hook("round_start", "硬性承诺")
def hard_commit_stage(g, p, aug, n, **info):
    if info.get("round") == 1:
        _commit_pay(g, p, n)


SHARE_WAIT = "股东大会_回合"


def _shareholder_units(g, p, aug, n):
    champs = [name for name in names_in(aug.desc) if g.key_of(name)]
    for count, name in zip(n[-len(champs) :], champs, strict=True):
        _give(g, p, name, count)


@game_hook("pick", "股东大会", "股东大会+")
def shareholders_pick(g, p, aug, n, **info):
    # 股东大会: n = (..., rounds, 蕾欧娜, 艾克, 玛尔扎哈); 股东大会+ has no wait
    if "回合后" in aug.desc:
        p.ctx[SHARE_WAIT] = int(n[3])
    else:
        _shareholder_units(g, p, aug, n)


@game_hook("round_start", "股东大会")
def shareholders_round(g, p, aug, n, **info):
    left = p.ctx.get(SHARE_WAIT)
    if left is None:
        return
    if left > 1:
        p.ctx[SHARE_WAIT] = left - 1
    else:
        del p.ctx[SHARE_WAIT]
        _shareholder_units(g, p, aug, n)


WAIT_SEEN, WAIT_KEY, WAIT_COPIES = "等待得值_已见", "等待得值_弈子", "等待得值_数量"


def _worth_scan(g, p, n):
    """Notice units that reached 3 stars since the last look (the game has no hook for a star-up)."""
    seen = p.ctx.setdefault(WAIT_SEEN, [])
    for _i, u in p.units():
        if u.star >= n[1] and u.uid not in seen:
            seen.append(u.uid)
            if WAIT_KEY not in p.ctx:
                p.ctx[WAIT_KEY], p.ctx[WAIT_COPIES] = u.key, n[2]
            elif p.ctx[WAIT_KEY] == u.key:
                p.ctx[WAIT_COPIES] += n[2]


@game_hook("pick", "等待得值", note="units already at 3 stars when the augment is taken do not count; '额外的1星复制体' is read as one more copy every round")
def worth_the_wait_pick(g, p, aug, n, **info):
    # n = (units, star to reach, copies per round, their star, star to reach again, star of the extra copy, lesser duplicators)
    p.ctx[WAIT_SEEN] = [u.uid for _i, u in p.units() if u.star >= n[1]]
    _give(g, p, names_in(aug.desc)[0], n[6])


@game_hook("buy", "等待得值")
def worth_the_wait_buy(g, p, aug, n, **info):
    _worth_scan(g, p, n)


@game_hook("round_start", "等待得值")
def worth_the_wait_round(g, p, aug, n, **info):
    _worth_scan(g, p, n)
    key = p.ctx.get(WAIT_KEY)
    for _ in range(int(p.ctx.get(WAIT_COPIES, 0)) if key else 0):
        g.give_unit(p, key, int(n[3]))
    _worth_scan(g, p, n)  # the copies themselves may have completed another 3-star


THIEF_OLD = "盗宗逆徒_三星"


@game_hook(
    "pick",
    "盗宗逆徒",
    note="the game merges units automatically and has no per-player star cap: a unit that reaches 3 stars after "
    "the pick still merges, but it fights as a 2-star",
)
def renegade_pick(g, p, aug, n, **info):
    # n = (champion duplicators, star level that is no longer reachable)
    _give(g, p, names_in(aug.desc)[0], n[0])
    p.ctx[THIEF_OLD] = [u.uid for _i, u in p.units() if u.star >= n[1]]


@game_hook("combat_start", "盗宗逆徒")
def renegade_cap(g, p, aug, n, **info):
    old = p.ctx.get(THIEF_OLD, ())
    for us in info["team"].units:
        if us.star >= n[1] and us.uid not in old:
            us.star = int(n[1]) - 1
