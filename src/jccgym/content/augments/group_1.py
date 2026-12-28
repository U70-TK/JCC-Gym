"""Augments, group 1 of 6: what they hand out when picked, what they do between rounds and in fights.

The conventions are those of :mod:`jccgym.content.registry`. Every number is read from ``n``, the
numbers of the augment's own text; reward tables that the JCC texts leave out are in
``configs/game/tables/augments_1.yaml`` (TFT Set 19 fallback, labelled there). What an augment has to
remember between rounds is kept in ``p.ctx`` under keys that start with the augment's name.
"""

from __future__ import annotations

import re

from jccgym.content.common import flag, own_row, stage, strongest
from jccgym.content.registry import augment, game_hook
from jccgym.data.text import names_in
from jccgym.game.rewards import BASIC_COMPONENTS
from jccgym.game.state import COPIES
from jccgym.sim import hexgrid as hg
from jccgym.sim.unit import TRUE

# Names the augment texts write differently from the item list.
ALIAS = {"光明秘法手套": "光明版秘法手套", "暴风大剑": "暴风之剑"}
_GAIN = re.compile(r"(\d+)个(?:(\d+)星)?【([^】]+)】")  # "1个【红霸符】", "1个2星【吉格斯】"
_COUNT_WORD = {"一": 1, "两": 2, "二": 2, "三": 3}  # counts the texts spell out ("每个阶段两次")
# The five bands (the origins 娑娜 can guest with, ``jccgym.game.game.GUEST_BANDS``).
BANDS = ("K/DA", "五杀乐队", "真实伤害", "离子火花", "心之钢")


# ---------------------------------------------------------------------------------- helpers
def _champion_key(g, name: str) -> str | None:
    """Champion key for a name as an augment text writes it (``烈娜塔`` for ``烈娜塔·戈拉斯克``)."""
    key = g.key_of(name)
    if key is None:
        found = [c.key for c in g.gd.roster if c.name.startswith(name)]
        key = found[0] if len(found) == 1 else None
    return key


def _gain_named(g, p, aug, skip: tuple[str, ...] = ()) -> None:
    """Hand out everything the text lists as ``N个【name】``: items, consumables and champions."""
    for count, star, name in _GAIN.findall(aug.desc):
        if name in skip:
            continue
        name = ALIAS.get(name, name)
        if name in g.gd.item_by_name:
            for _ in range(int(count)):
                g.give_item(p, name)
            continue
        key = _champion_key(g, name)
        if key is None:
            raise KeyError(f"augment {aug.name}: {name!r} is neither an item nor a champion")
        for _ in range(int(count)):
            g.give_unit(p, key, int(star or 1), from_pool=True)


def _fielded(sim, team: int) -> list:
    """The units the player put on the board (no summons)."""
    return [u for u in sim.alive[team] if u.spec is not None and not u.summoned]


def _strongest_named(sim, team: int, name: str):
    return next((u for u in _fielded(sim, team) if u.name == name and strongest(sim, u)), None)


def _dummy_hex(sim, team: int) -> int:
    """Where a 训练假人 the player cannot place stands: the free hex of the front row nearest its middle."""
    middle = hg.COLS // 2
    for row in range(hg.ROWS_PER_SIDE):
        for col in sorted(range(hg.COLS), key=lambda c: (abs(c - middle), c)):
            h = hg.to_combat(row * hg.COLS + col, team)
            if sim.grid[h] is None:
                return h
    return hg.to_combat(middle, team)


def _once(p, key: str) -> bool:
    """True the first time it is called for ``key``; marks the key in ``p.ctx``."""
    if p.ctx.get(key):
        return False
    p.ctx[key] = 1
    return True


# ---------------------------------------------------------------------------------- pick only
@game_hook(
    "pick", "1个霸符，2个霸符", "K/DA之冕", "K/DA之环", "五杀乐队之冕", "五杀乐队之环", "古典乐之冕", "古典乐之环",
    "兰顿之兆", "兹若特传送门", "交给运气",
)  # fmt: skip
def named_gains(g, p, aug, n, **info):
    # 交给运气: its second sentence is the text of the glove itself, which rolls its radiant items in every fight
    _gain_named(g, p, aug)


@game_hook("pick", "专属定制")
def tailored(g, p, aug, n, **info):
    # n = (chests, removers, gold, ...)
    _gain_named(g, p, aug)
    g.give_gold(p, n[2])


@game_hook("pick", "可大可小")
def big_and_small(g, p, aug, n, **info):
    # n = (golden removers, components, gold)
    _gain_named(g, p, aug)
    g.give_random_item(p, "component", int(n[1]))
    g.give_gold(p, n[2])


@game_hook("pick", "一，二，三")
def one_two_three(g, p, aug, n, **info):
    # n = (count, cost) three times
    for count, cost in zip(n[0::2], n[1::2], strict=True):
        g.give_random_unit(p, int(cost), int(count))


@game_hook("pick", "一，二，五！")
def one_two_five(g, p, aug, n, **info):
    # n = (components, gold, champions, their cost)
    g.give_random_item(p, "component", int(n[0]))
    g.give_gold(p, n[1])
    g.give_random_unit(p, int(n[3]), int(n[2]))


@game_hook("pick", "博弈开启")
def opening_gambit(g, p, aug, n, **info):
    # n = (champions, star, cost, gold)
    g.give_random_unit(p, int(n[2]), int(n[0]), star=int(n[1]))
    g.give_gold(p, n[3])


@game_hook("pick", "双排")
def duo_queue(g, p, aug, n, **info):
    # n = (champions, their cost, copies of one random component)
    g.give_random_unit(p, int(n[1]), int(n[0]))
    component = g.rng.choice(BASIC_COMPONENTS)
    for _ in range(int(n[2])):
        g.give_item(p, component)


@game_hook("pick", "别再错过")
def missed_connections(g, p, aug, n, **info):
    # n = (cost, copies of each champion of that cost)
    for key in g.available(p, int(n[0])):
        for _ in range(int(n[1])):
            g.give_unit(p, key, 1, from_pool=True)


@game_hook("pick", "不拘一格", note="only the gold is given: picking first in the carousel is not modelled (no hook reaches the carousel order)")
def free_spirit(g, p, aug, n, **info):
    g.give_gold(p, n[0])


@game_hook("pick", "便携锻炉")
def portable_forge(g, p, aug, n, **info):
    # n = (artifacts offered, artifacts taken)
    pool = list(g.item_pool("artifact"))
    g.rng.shuffle(pool)
    g.offer(p, "item", pool[: int(n[0])])


@game_hook("pick", "光明圣物")
def radiant_relics(g, p, aug, n, **info):
    # n = (radiant items offered, taken, removers)
    pool = list(g.item_pool("radiant"))
    g.rng.shuffle(pool)
    g.offer(p, "item", pool[: int(n[0])])
    _gain_named(g, p, aug)


@game_hook("pick", "10630", "20630")  # 剑之工匠, silver and gold
def sword_smith(g, p, aug, n, **info):
    # n = (items now[, rounds to wait, items then])
    sword = ALIAS.get(names_in(aug.desc)[0], names_in(aug.desc)[0])
    pool = [i.name for i in g.gd.items_of("completed") if i.recipe and sword in i.recipe]
    for _ in range(int(n[0])):
        g.give_item(p, g.rng.choice(pool))
    if len(n) > 1:
        later = [{"any": [[1, [{"item": name}]] for name in pool]}] * int(n[2])
        g.after_rounds(p, int(n[1]), later)


def _unit_and_emblem(g, p, cost: int, star: int, count: int, tank: bool) -> None:
    """A random champion of a role group, plus the emblem of the last trait on its list."""
    emblem = lambda k: g.gd.champion(k).traits[-1] + "纹章"  # noqa: E731
    pool = [k for k in g.available(p, cost) if (g.gd.champion(k).role == "tank") == tank]
    pool = [k for k in pool if emblem(k) in g.gd.item_by_name] or pool
    for _ in range(count if pool else 0):
        key = g.rng.choice(pool)
        g.give_unit(p, key, star, from_pool=True)
        if emblem(key) in g.gd.item_by_name:
            g.give_item(p, emblem(key))


@game_hook("pick", "前线地基", note="a champion whose last listed trait has no emblem in the item list is not drawn")
def frontline_foundation(g, p, aug, n, **info):
    # n = (champions, star, cost)
    _unit_and_emblem(g, p, int(n[2]), int(n[1]), int(n[0]), tank=True)


@game_hook("pick", "后排蓝图", note="a champion whose last listed trait has no emblem in the item list is not drawn")
def backline_blueprint(g, p, aug, n, **info):
    # n = (champions, cost)
    _unit_and_emblem(g, p, int(n[1]), 1, int(n[0]), tank=False)


@game_hook("pick", "变形重组器", note="units already at the highest cost stay as they are; a transformed unit keeps its star level, items and position")
def recombobulator(g, p, aug, n, **info):
    # n = (cost steps up, highest cost, removers, free refreshes)
    for slot, u in p.board():
        if p.slots[slot] is not u or g.cost[u.key] >= n[1]:  # merged away by an earlier transformation, or at the cap
            continue
        pool = [k for k in g.available(p, int(g.cost[u.key] + n[0])) if k != u.key]
        if not pool:
            continue
        new = g.rng.choice(pool)
        g.pool.give(u.key, COPIES[u.star - 1])
        g.pool.take(new, COPIES[u.star - 1])
        u.key = new
        g._merge(p, new)  # three of a kind combine, as after any other way of getting a unit
    _gain_named(g, p, aug)
    p.free_rerolls += int(n[3])


# ---------------------------------------------------------------------------------- economy and levels
@game_hook("pick", "升级咯！")
def level_up_now(g, p, aug, n, **info):
    # n = (experience now, extra experience per purchase)
    p.add_mod("xp_per_buy", n[1])
    g.give_xp(p, n[0])


@game_hook("pick", "上进心")
def ambition_pick(g, p, aug, n, **info):
    # n = (gold off an experience purchase, player health per level, free refreshes per level)
    p.add_mod("xp_cost", -n[0])


@game_hook("level_up", "上进心")
def ambition_level(g, p, aug, n, **info):
    g.heal_player(p, n[1])
    p.free_rerolls += int(n[2])


def _at_level(g, p, aug, n, pay) -> None:
    """Pay once when the player is at level ``n[0]`` or above."""
    if p.level >= n[0] and _once(p, aug.name):
        pay()


@game_hook("pick", "8级嘀干的传说")
@game_hook("level_up", "8级嘀干的传说")
def level_eight_rolls(g, p, aug, n, **info):
    # n = (level, free refreshes, year of the tournament the augment is named after)
    def pay():
        p.free_rerolls += int(n[1])

    _at_level(g, p, aug, n, pay)


@game_hook("pick", "后期专家")
@game_hook("level_up", "后期专家")
def late_game_specialist(g, p, aug, n, **info):
    # n = (level, gold)
    _at_level(g, p, aug, n, lambda: g.give_gold(p, n[1]))


@game_hook("pick", "世界巡演")
def world_tour(g, p, aug, n, **info):
    # n = (player combats, completed-item anvils)
    g.after_rounds(p, int(n[0]), [{"anvil": "completed", "n": int(n[1])}], pvp=True, every=int(n[0]), times=0)


@game_hook("pick", "休眠锻炉")
def sleeping_forge(g, p, aug, n, **info):
    # n = (player combats, artifact anvils, options the anvil shows)
    g.after_rounds(p, int(n[0]), [{"anvil": "artifact", "n": int(n[1])}], pvp=True)


@game_hook("pick", "反响", note="the chosen component is given at once and one more in each of the next 2 rounds (3 in all)")
def reverb(g, p, aug, n, **info):
    # n = (components offered, taken, following rounds, copies per round)
    g.ask(p, aug, g.rng.sample(BASIC_COMPONENTS, int(n[0])))


@game_hook("choice", "反响")
def reverb_choice(g, p, aug, n, **info):
    name = info["option"]
    for _ in range(int(n[1])):
        g.give_item(p, name)
    g.after_rounds(p, 1, [{"item": name, "n": int(n[3])}], every=1, times=int(n[2]))


def _two_eliminated(g, p, n) -> None:
    if len(g.out) >= n[1] and _once(p, "一波带走俩"):
        g.give_gold(p, n[2])


@game_hook("pick", "一波带走俩", note="every elimination of the game counts, also those before the augment was picked")
def two_for_one(g, p, aug, n, **info):
    # n = (rageblades, players eliminated, gold, year)
    _gain_named(g, p, aug)
    _two_eliminated(g, p, n)


@game_hook("round_start", "一波带走俩")
def two_for_one_round(g, p, aug, n, **info):
    _two_eliminated(g, p, n)


def _refresh_exe(g, p, n) -> None:
    p.ctx["刷新.exe_阶段"] = g.stage
    p.free_rerolls += int(n[0] + n[2] * (p.ctx.get("热度", 0) // n[1]))


@game_hook("pick", "刷新.exe")
def refresh_exe(g, p, aug, n, **info):
    # n = (free refreshes per stage, 热度 per extra refresh, extra refreshes, 吉格斯 given, his star level)
    _gain_named(g, p, aug)
    _refresh_exe(g, p, n)


@game_hook("round_start", "刷新.exe")
def refresh_exe_round(g, p, aug, n, **info):
    if g.stage > p.ctx.get("刷新.exe_阶段", g.stage):
        _refresh_exe(g, p, n)


# ---------------------------------------------------------------------------------- champions over time
def _worth_the_wait(g, p, aug, cost: float, copies: float) -> None:
    keys = g.available(p, int(cost))
    if not keys:
        return
    p.ctx[aug.name] = g.rng.choice(keys)
    for _ in range(int(copies)):
        g.give_unit(p, p.ctx[aug.name], 1, from_pool=True)


@game_hook("pick", "值得等待")
def worth_the_wait(g, p, aug, n, **info):
    # n = (copies, cost, star)
    _worth_the_wait(g, p, aug, n[1], n[0])


@game_hook("pick", "值得等待 II")
def worth_the_wait_2(g, p, aug, n, **info):
    # n = (cost, copies, star, star)
    _worth_the_wait(g, p, aug, n[0], n[1])


@game_hook("round_start", "值得等待", "值得等待 II")
def worth_the_wait_round(g, p, aug, n, **info):
    key = p.ctx.get(aug.name)
    if key:
        g.give_unit(p, key, 1, from_pool=True)  # "又一个1星版本"


SLICE = "人生切片"


def _slice_of_life(g, p, aug, n) -> None:
    # n = (five-cost champions that end the effect, the highest cost)
    ctx = p.ctx
    if ctx.get(SLICE + "_结束"):
        return
    word = re.search(r"每个阶段(.)次", aug.desc)
    times = _COUNT_WORD.get(word.group(1), 1) if word else 1
    if ctx.get(SLICE + "_阶段") != g.stage:
        ctx[SLICE + "_阶段"] = g.stage
        ctx[SLICE + "_次数"] = 0
    gap = int(g.gd.rounds["later_stages"]["rounds_per_stage"]) // times
    due = sum(1 for i in range(times) if g.round >= 1 + i * gap)
    first_stage = int(g.gd.rounds["augment_rounds"][0].split("-")[0])  # the stage augments are first offered in
    cost = int(max(1, min(n[1], g.stage - first_stage + 1)))
    while ctx[SLICE + "_次数"] < due and not ctx.get(SLICE + "_结束"):
        ctx[SLICE + "_次数"] += 1
        g.give_random_unit(p, cost)
        if cost >= n[1]:
            ctx[SLICE + "_五费"] = ctx.get(SLICE + "_五费", 0) + 1
            if ctx[SLICE + "_五费"] >= n[0]:
                ctx[SLICE + "_结束"] = 1


@game_hook(
    "pick", SLICE,
    note="the two champions of a stage come at its first round and half a stage later; their cost is 1 in the first "
    "augment stage and one more in every later stage, whenever the augment was picked",
)  # fmt: skip
def slice_of_life(g, p, aug, n, **info):
    _slice_of_life(g, p, aug, n)


@game_hook("round_start", SLICE)
def slice_of_life_round(g, p, aug, n, **info):
    _slice_of_life(g, p, aug, n)


@game_hook(
    "combat_end", "克隆",
    note="which champion is copied follows the TFT Set 19 rules (augments_1.yaml); with fewer distinct champions "
    "than the text says, the gold is the cost of the champion it would have copied",
)  # fmt: skip
def cloning(g, p, aug, n, **info):
    # n = (copies, distinct champions needed)
    rules = g.gd.tables.get("克隆")
    if not info.get("pvp") or not rules:
        return
    stars: dict[str, int] = {}
    for _slot, u in p.board():
        stars[u.key] = max(stars.get(u.key, 0), u.star)
    if not stars:
        return
    cap = g.rules.star_cap
    unfinished = sum(1 for _slot, u in p.board() if u.star < cap)
    pool = sorted(stars)
    if unfinished > rules["spare_three_stars"]:
        pool = [k for k in pool if stars[k] < cap] or pool
    copies = lambda k: sum(COPIES[u.star - 1] for _slot, u in p.units() if u.key == k)  # noqa: E731
    open_ = [k for k in pool if g.cost[k] < rules["capped_cost"] or copies(k) < rules["capped_copies"]] or pool
    total = sum(w for w, _how in rules["draws"])
    x = g.rng.random() * total
    how = rules["draws"][-1][1]
    for weight, name in rules["draws"]:
        x -= weight
        if x <= 0:
            how = name
            break
    if how == "random" or (len(stars) == n[1] and p.level >= rules["even_from_level"]):
        key = g.rng.choice(pool)
    else:
        two = g.rng.sample(open_, min(2, len(open_)))
        key = (min if how == "cheapest" else max)(two, key=lambda k: g.cost[k])
    for _ in range(int(n[0])):
        if len(stars) < n[1]:
            g.give_gold(p, g.cost[key])
        else:
            g.give_unit(p, key, 1)


# ---------------------------------------------------------------------------------- 作弊码
CHEAT = "作弊码"
CHEAT_NAMES = ("作弊码", "作弊码 II", "作弊码 III")
CHEAT_NOTE = (
    "codes and payouts are the TFT Set 19 table (augments_1.yaml); a new code replaces an unfinished one; buying "
    "experience has no game event, so those steps are read off the experience total at the next tracked action or "
    "round boundary"
)


def _xp_total(g, p) -> float:
    """All experience the player has gathered, whatever the level."""
    last = g.gd.economy.get("xp_to_reach_level_11_with_item", 0)
    return sum(g.gd.xp_to_next(lv) or last for lv in range(1, p.level)) + p.xp


def _xp_buys(g, p, k: str, passive: float = 0.0) -> int:
    """Experience purchases since the last look (and remember the new total)."""
    now = _xp_total(g, p)
    gained = now - p.ctx.get(k + "_xp", now) - passive
    p.ctx[k + "_xp"] = now
    per = g.gd.economy["xp_purchase"]["xp"] + p.mod("xp_per_buy")
    if per <= 0 or gained < per:
        return 0
    times = round(gained / per)
    return int(times) if abs(gained - times * per) < 1e-6 else 0  # anything else was not bought


def _cheat_issue(g, p, aug) -> None:
    k = CHEAT + aug.key
    codes = (g.gd.tables.get(CHEAT) or {}).get("codes")
    if not codes:
        return
    row = max((s for s in codes if s <= g.stage), default=min(codes))
    options = [c for c in codes[row] if c != p.ctx.get(k + "_code")] or list(codes[row])
    p.ctx[k + "_code"] = g.rng.choice(options)
    p.ctx[k + "_row"] = row
    p.ctx[k + "_阶段"] = g.stage
    p.ctx[k + "_hist"] = ""
    p.ctx[k + "_done"] = 0


def _cheat_step(g, p, aug, action: str = "", passive: float = 0.0) -> None:
    """Add what the player did (B buy, X experience, R refresh, S sell) and pay if the code is complete."""
    k = CHEAT + aug.key
    steps = "X" * _xp_buys(g, p, k, passive) + action
    code = p.ctx.get(k + "_code")
    if not code or p.ctx.get(k + "_done") or not steps:
        return
    capped = g.xp_needed(p) is None  # at the level cap the experience steps are skipped
    want = code.replace("X", "") if capped else code
    hist = p.ctx.get(k + "_hist", "")
    for step in steps[-len(code) :]:
        hist = (hist + step)[-len(code) :]
        seen = hist.replace("X", "") if capped else hist
        if seen.endswith(want):  # a wrong step only costs the steps that no longer line up
            p.ctx[k + "_done"] = 1
            g.grant(p, g.gd.tables[CHEAT]["rewards"][aug.key][p.ctx[k + "_row"]])
            break
    p.ctx[k + "_hist"] = hist


@game_hook("pick", *CHEAT_NAMES, note=CHEAT_NOTE)
def cheat_pick(g, p, aug, n, **info):
    p.ctx[CHEAT + aug.key + "_xp"] = _xp_total(g, p)
    _cheat_issue(g, p, aug)


@game_hook("buy", *CHEAT_NAMES)
def cheat_buy(g, p, aug, n, **info):
    _cheat_step(g, p, aug, "B")


@game_hook("sell", *CHEAT_NAMES)
def cheat_sell(g, p, aug, n, **info):
    _cheat_step(g, p, aug, "S")


@game_hook("reroll", *CHEAT_NAMES)
def cheat_reroll(g, p, aug, n, **info):
    _cheat_step(g, p, aug, "R")


@game_hook("combat_start", *CHEAT_NAMES)
@game_hook("income", *CHEAT_NAMES)
def cheat_flush(g, p, aug, n, **info):
    _cheat_step(g, p, aug)  # experience bought since the last tracked action


@game_hook("combat_end", *CHEAT_NAMES)
def cheat_after_fight(g, p, aug, n, **info):
    _xp_buys(g, p, CHEAT + aug.key)  # experience a fight paid was not bought


@game_hook("round_start", *CHEAT_NAMES)
def cheat_round(g, p, aug, n, **info):
    _cheat_step(g, p, aug, passive=g.gd.economy.get("passive_xp_per_round", 0) + p.mod("passive_xp"))
    if g.stage > p.ctx.get(CHEAT + aug.key + "_阶段", g.stage):
        _cheat_issue(g, p, aug)


# ---------------------------------------------------------------------------------- team-wide combat bonuses
@augment("乐队之战", note="the bands are the five band origins: K/DA, 五杀乐队, 真实伤害, 离子火花 and 心之钢")
def battle_of_the_bands(sim, team, aug, n):
    # n = (active bands needed, 物理加成 and 法术加成 %)
    if sum(1 for band in BANDS if sim.trait_tier[team].get(band, -1) >= 0) >= n[0]:
        for u in sim.alive[team]:
            sim.add(u, "ad_pct", n[1])
            sim.add(u, "ap", n[1])


@augment("冲进舞池")
def dance_floor(sim, team, aug, n):
    # n = (front rows of each board, seconds, 物理加成 and 法术加成 % per period)
    rows = int(n[0])

    def tick():
        for u in sim.alive[team]:
            if -rows <= hg.own_row(u.hex, team) < rows:  # the own front rows and the opponent's
                sim.add(u, "ad_pct", n[2])
                sim.add(u, "ap", n[2])

    sim.every(n[1], tick)


@augment("双城赢家")
def twin_city_winner(sim, team, aug, n):
    # n = (seconds, stun seconds, seconds of the repeat, year)
    def stun_all():
        for e in list(sim.alive[1 - team]):
            sim.stun(None, e, n[1])

    sim.after(n[0], stun_all)
    sim.after(n[2], stun_all)


@augment("双子守护神")
def twin_guardians(sim, team, aug, n):
    # n = (units in the front row, health, armor, magic resist)
    front = [u for u in _fielded(sim, team) if own_row(u) == 0]
    if len(front) == n[0]:
        for u in front:
            sim.add(u, "hp", n[1])
            sim.add(u, "armor", n[2])
            sim.add(u, "mr", n[3])


@game_hook("level_up", "利落保镖")
def bodyguards_level(g, p, aug, n, **info):
    p.ctx["利落保镖"] = p.ctx.get("利落保镖", 0) + 1  # level-ups since the pick


@augment("利落保镖")
def bodyguards(sim, team, aug, n):
    # n = (armor and magic resist, more per level-up, year)
    bonus = n[0] + n[1] * sim.ctx[team].get("利落保镖", 0)
    for u in sim.alive[team]:
        sim.add(u, "armor", bonus)
        sim.add(u, "mr", bonus)


@game_hook(
    "combat_end", "不侦察，不变阵",
    note="the bonus grows after every player combat; the ban on benching or selling units that fought is not "
    "enforced (no hook can restrict a player's actions)",
)  # fmt: skip
def no_scout_round(g, p, aug, n, **info):
    if info.get("pvp"):
        p.ctx["不侦察，不变阵"] = p.ctx.get("不侦察，不变阵", 0) + 1


@augment("不侦察，不变阵")
def no_scout(sim, team, aug, n):
    # n = (health % per player combat, 物理加成 and 法术加成 % per player combat, counters shown in the text)
    fights = sim.ctx[team].get("不侦察，不变阵", 0)
    if fights:
        for u in sim.alive[team]:
            sim.add(u, "hp_pct", n[0] * fights)
            sim.add(u, "ad_pct", n[1] * fights)
            sim.add(u, "ap", n[1] * fights)


# ---------------------------------------------------------------------------------- item augments
@game_hook("pick", "三幻神")
def trifecta_pick(g, p, aug, n, **info):
    g.give_random_item(p, "emblem", int(n[0]))


@augment("三幻神")
def trifecta(sim, team, aug, n):
    # n = (emblems given, cost, health, attack speed %, year)
    for u in sim.alive[team]:
        if u.cost == n[1] or any(i.category == "emblem" for i in u.items):
            sim.add(u, "hp", n[2])
            sim.add(u, "as_pct", n[3])


def _trinity_due(g, p, n) -> None:
    if (g.stage, g.round) >= (n[1], n[2]) and _once(p, "三相庇护"):
        for _ in range(int(n[3])):
            g.give_item(p, "三相之力")


@game_hook("pick", "三相庇护")
def trinity_pick(g, p, aug, n, **info):
    # n = (gold, stage, round, 三相之力 given, shield as % of health, year)
    g.give_gold(p, n[0])
    _trinity_due(g, p, n)


@game_hook("round_start", "三相庇护")
def trinity_round(g, p, aug, n, **info):
    _trinity_due(g, p, n)


@augment(
    "三相庇护",
    note="each 三相之力 shields its carrier and the allies in the carrier's row as the fight starts, for 15% of "
    "their own maximum health, until the shield is broken",
)
def trinity_shelter(sim, team, aug, n):
    def start():
        for carrier in list(sim.alive[team]):
            for _ in (i for i in carrier.items if i.name == "三相之力"):
                for ally in sim.alive[team]:
                    if ally.hex // hg.COLS == carrier.hex // hg.COLS:
                        sim.shield(carrier, ally, ally.max_hp * n[4] / 100.0)

    sim.after(0.0, start)  # once items and passives have set every unit's health


@game_hook("pick", "单身板甲")
def lone_plate_pick(g, p, aug, n, **info):
    _gain_named(g, p, aug)


@augment("单身板甲")
def lone_plate(sim, team, aug, n):
    # n = (石像鬼石板甲 given, maximum health %)
    plate = names_in(aug.desc)[0]
    units = _fielded(sim, team)
    for u in units:
        carries = any(plate in (i.name, i.base_item) for i in u.items)
        if carries and sum(1 for a in units if own_row(a) == own_row(u)) == 1:
            sim.add(u, "hp_pct", n[1])


@game_hook("pick", "厨神阿福")
def chef_pick(g, p, aug, n, **info):
    _gain_named(g, p, aug)


@augment("厨神阿福", note="系装备 are the two components themselves and every item whose recipe contains one of them")
def chef(sim, team, aug, n):
    # n = (金铲铲 given, attack speed %, mana regeneration)
    family = set(names_in(aug.desc))  # 金铲铲, 金锅锅
    for u in sim.alive[team]:
        if any(i.name in family or (i.recipe and family & set(i.recipe)) for i in u.items):
            sim.add(u, "as_pct", n[1])
            sim.add(u, "mana_regen", n[2])


# ---------------------------------------------------------------------------------- 训练假人
DUMMY = "假人化"


@game_hook(
    "pick", DUMMY,
    note="the dummy takes no board slot and stands on the free front-row hex nearest the middle; a lost unit counts "
    "with its own maximum health without items; the items of the lost units return to the item bench",
)  # fmt: skip
def dummify(g, p, aug, n, **info):
    # n = (dummies, % of the lost health, health per stage, champions, their star, their cost)
    lost = 0.0
    for slot, u in p.units():
        health = g.gd.champion(u.key).hp[u.star - 1] + u.perm.get("hp", 0.0)
        lost += health * (1.0 + u.perm.get("hp_pct", 0.0) / 100.0)
        g.pool.give(u.key, COPIES[u.star - 1])
        p.items.extend(u.items)
        p.slots[slot] = None
    p.ctx[DUMMY] = p.ctx.get(DUMMY, 0.0) + lost * n[1] / 100.0
    p.ctx[DUMMY + "_阶段"] = g.stage
    pool = [k for k in g.available(p, int(n[5])) if g.gd.champion(k).role != "tank"]
    for _ in range(int(n[3]) if pool else 0):
        g.give_unit(p, g.rng.choice(pool), int(n[4]), from_pool=True)


@game_hook("round_start", DUMMY)
def dummify_round(g, p, aug, n, **info):
    stages = g.stage - p.ctx.get(DUMMY + "_阶段", g.stage)
    if stages > 0:
        p.ctx[DUMMY + "_阶段"] = g.stage
        p.ctx[DUMMY] = p.ctx.get(DUMMY, 0.0) + n[2] * stages


@augment(DUMMY)
def dummify_fight(sim, team, aug, n):
    health = sim.ctx[team].get(DUMMY, 0.0)
    if health > 0:
        sim.spawn_dummy(team, _dummy_hex(sim, team), health)


@augment(
    "假人祭品",
    note="the text gives the dummy no health: it has the health 假人化 prints for one stage of dummy growth, times "
    "the current stage (sim.assumed.dummy_hp_per_stage overrides it); it stands on the free front-row hex nearest the "
    "middle; the damage moved to it is what the unit would have lost after its own resistances; units summoned during the fight "
    "are covered from the next second on",
)
def dummy_offering(sim, team, aug, n):
    # n = (dummies, damage reduction %)
    growth = next((a.desc_nums()[2] for a in sim.gd.augments if a.name == DUMMY), 0.0)
    health = sim.cfg.assumed.get("dummy_hp_per_stage", growth) * max(1, stage(sim, team))
    if health <= 0:
        return
    dummy = sim.spawn_dummy(team, _dummy_hex(sim, team), health, dr=n[1])
    covered: set[int] = set()

    def redirect(sim, u, src, amount, kind, attack, skill):
        if not dummy.alive or amount <= 0:
            return amount
        sim.damage(None, dummy, amount, kind)
        return 0.0

    def cover():
        for u in sim.alive[team]:
            if u is not dummy and u.uid not in covered:
                covered.add(u.uid)
                u.h_in.append(redirect)

    cover()
    sim.every(1.0, cover, owner=dummy, first=0.0)


# ---------------------------------------------------------------------------------- trait augments
@game_hook("pick", "一枝独秀")
def one_and_only_pick(g, p, aug, n, **info):
    _gain_named(g, p, aug)


@augment("一枝独秀", note="the 150% is counted on the plain bonuses and added to what the 本命 already gets, also at 心之钢 (7)")
def one_and_only(sim, team, aug, n):
    # n = (extra % of every active 心之钢 bonus, champions given ...)
    if sim.trait_tier[team].get("心之钢", -1) < 0:
        return
    from jccgym.content.traits import origins  # the trait's own table of who gives what

    amounts = {
        name: float(v)
        for name, v in re.findall(r"([^\s：|]+)：(\d+(?:\.\d+)?)", sim.gd.trait("心之钢").desc)
        if name in origins._HEARTSTEEL
    }
    members = [u for u in sim.alive[team] if "心之钢" in u.traits]
    chosen = [u for u in members if flag(u, "本命") or any(i.name.startswith("本命选择器") for i in u.items)]
    for giver in origins._distinct(members):
        key = giver.name if giver.name in amounts else "纹章"
        for u in chosen:
            for stat in origins._HEARTSTEEL[key]:
                sim.add(u, stat, amounts[key] * n[0] / 100.0)


HIGH_ROLL = "丶掷骰犭王人灬"


@game_hook("pick", HIGH_ROLL)
def high_rolling_pick(g, p, aug, n, **info):
    _gain_named(g, p, aug)


@augment(
    HIGH_ROLL,
    note="thresholds, drop values and their contents are the TFT Set 19 table (augments_1.yaml); the kill counter "
    "restarts at 0 after a drop; a champion dropped is a random one of that cost that needs no unlocking",
)
def high_rolling(sim, team, aug, n):
    table = sim.gd.tables.get(HIGH_ROLL)
    members = [u for u in sim.alive[team] if "非主流" in u.traits]
    if not table or not members:
        return
    ctx, cfg, rng = sim.ctx[team], sim.cfg, sim.rng
    kills, need, drops, carry, parts = (HIGH_ROLL + s for s in ("_击杀", "_门槛", "_掉落", "_零头", "_基础装备"))
    values = table["value_by_stage"]
    odds = values[max((s for s in values if s <= stage(sim, team)), default=min(values))]
    top = max(table["gives"])

    def weighted(rows):
        x = rng.random() * sum(w for w, _what in rows)
        for w, what in rows:
            x -= w
            if x <= 0:
                return what
        return rows[-1][1]

    def pay(value, mult):
        rows = [list(r) for r in table["gives"][value]]
        with_part = [r for r in rows if any("component" in e for e in r[1])]
        if with_part:  # a component's odds follow the crit damage; the rest share what is left
            others = [r for r in rows if r not in with_part]
            share = min(100.0, table["component_base_pct"] * mult) if ctx.get(parts, 0) < table["max_components"] else 0.0
            listed = sum(r[0] for r in others) or 1.0
            for r in with_part:
                r[0] = share / len(with_part)
            for r in others:
                r[0] = (100.0 - share) * r[0] / listed
        for e in weighted(rows):
            if "gold" in e:
                sim.give_gold(team, e["gold"])
            elif "unit" in e:
                pool = [c.key for c in sim.gd.roster_by_cost(int(e["unit"]["cost"])) if not c.unlockable]
                for _ in range(int(e["unit"].get("n", 1)) if pool else 0):
                    sim.give_unit(team, rng.choice(pool), int(e["unit"].get("star", 1)))
            elif "component" in e:
                for _ in range(int(e["component"])):
                    sim.give_item(team, "component")
                sim.bump_ctx(team, parts, int(e["component"]))
        sim.bump_ctx(team, HIGH_ROLL + "_价值", value)  # "已赚取价值"

    def kill(sim, u, victim):
        mult = cfg.crit_multiplier + u.crit_dmg / 100.0 + max(0.0, u.crit - 100.0) / 100.0 * cfg.excess_crit_to_crit_damage
        crit = rng.random() * 100.0 < u.crit  # a "crit kill" counts for the crit damage multiplier
        if ctx.get(need, 0) <= 0:
            low, high = table["later_threshold"] if ctx.get(drops, 0) else table["first_threshold"]
            sim.bump_ctx(team, need, rng.randint(int(low), int(high)))
        sim.bump_ctx(team, kills, mult if crit else 1.0)
        if ctx[kills] < ctx[need]:
            return
        sim.bump_ctx(team, kills, -ctx[kills])
        sim.bump_ctx(team, need, -ctx[need])
        sim.bump_ctx(team, drops, 1)
        value = weighted([(w, v) for v, w in odds.items()]) * (mult if crit else 1.0) + ctx.get(carry, 0.0)
        whole = int(value)
        sim.bump_ctx(team, carry, (value - whole) - ctx.get(carry, 0.0))  # the decimals go to the next drop
        pay(max(1, min(whole, top)), mult)

    for u in members:
        u.h_kill.append(kill)


CUTS = "千刀万剐"


@game_hook("pick", CUTS)
def thousand_cuts_pick(g, p, aug, n, **info):
    _gain_named(g, p, aug, skip=("成装锻造器",))


@augment(CUTS)
def thousand_cuts(sim, team, aug, n):
    def end(sim):
        attacks = sum(u.attack_count for u in sim.units if u.team == team and "迅击鼓手" in u.traits)
        if attacks:
            sim.bump_ctx(team, CUTS, attacks)  # "已攻击次数"; the game hook pays at the two marks

    sim.on_end.append(end)


@game_hook("combat_end", CUTS)
def thousand_cuts_paid(g, p, aug, n, **info):
    # n = (first mark, second mark, anvils, gold, ...)
    marks = n[:2]
    paid = int(p.ctx.get(CUTS + "_已领", 0))
    while paid < len(marks) and p.ctx.get(CUTS, 0) >= marks[paid]:
        paid += 1
        g.grant(p, [{"anvil": "completed", "n": int(n[2])}, {"gold": n[3]}])
    p.ctx[CUTS + "_已领"] = paid


SHINE = "各绽异彩，光芒万丈"


@game_hook("pick", SHINE)
def shine_pick(g, p, aug, n, **info):
    _gain_named(g, p, aug)


@game_hook("combat_end", SHINE)
def shine_gifts(g, p, aug, n, **info):
    gifts = info["result"].events[info["side"]].get("礼物", 0)
    if gifts:
        p.ctx[SHINE] = p.ctx.get(SHINE, 0) + gifts  # "已收到礼物", counted from the pick


@augment(SHINE, note="gifts are counted between fights: one received during a fight raises the bonus from the next fight on")
def shine(sim, team, aug, n):
    # n = (物理加成 and 法术加成 %, gifts per step, % per step, ...)
    bonus = n[0] + n[2] * (sim.ctx[team].get(SHINE, 0) // n[1])
    for u in sim.alive[team]:
        if "离子火花" in u.traits:
            sim.add(u, "ad_pct", bonus)
            sim.add(u, "ap", bonus)


PAIN = "化痛苦为激情"


@game_hook("pick", PAIN)
def pain_pick(g, p, aug, n, **info):
    _gain_named(g, p, aug)


@game_hook(
    "combat_end", PAIN,
    note="珠光贵气 counts from the pick and only when it is earned on the A side; the stats it has bought stay on "
    "either side; the B-side gold needs 真实伤害 to be active",
)  # fmt: skip
def pain_after_fight(g, p, aug, n, **info):
    # n = (珠光贵气 per step, attack speed % per step, health per step, gold for a B-side loss, ...)
    if not info.get("pvp"):
        return
    side_a = p.ctx.get("真实伤害面", "A") == "A"
    earned = info["result"].rewards[info["side"]].get("ctx", {}).get("珠光贵气", 0)
    if side_a and earned > 0:
        p.ctx[PAIN] = p.ctx.get(PAIN, 0) + earned
    if not side_a and info.get("lost") and g.trait_tiers(p).get("真实伤害", -1) >= 0:
        g.give_gold(p, n[3])


@augment(PAIN)
def pain(sim, team, aug, n):
    steps = sim.ctx[team].get(PAIN, 0) // n[0]
    if steps:
        for u in sim.alive[team]:
            if "真实伤害" in u.traits:
                sim.add(u, "as_pct", n[1] * steps)
                sim.add(u, "hp", n[2] * steps)


FRENZY = "叫嚣着狂乱的极致"


@game_hook("pick", FRENZY)
def frenzy_pick(g, p, aug, n, **info):
    _gain_named(g, p, aug)


@game_hook(
    "combat_start", FRENZY,
    note="the recommended item is a random completed item (the data has no recommended lists); the two strongest "
    "K/DA units among those with a free item slot get it: highest star first, then most items, then highest cost",
)  # fmt: skip
def frenzy(g, p, aug, n, **info):
    # n = (units, item slots, temporary items, health, ...)
    gd = g.gd
    band = names_in(aug.desc)[0]  # K/DA

    def member(us) -> bool:
        if band in gd.champion(us.champ).traits or band in us.extra_traits:
            return True
        return any(gd.item_by_name[i].grants_trait == band for i in us.items if i in gd.item_by_name)

    open_ = [us for us in info["team"].units if member(us) and len(us.items) < n[1]]
    open_.sort(key=lambda us: (-us.star, -len(us.items), -g.cost.get(us.champ, 0), us.uid))
    for us in open_[: int(n[0])]:
        for _ in range(int(n[2])):
            pool = [x for x in g.item_pool("completed") if "装备格" not in gd.item(x).desc and not (gd.item(x).unique and x in us.items)]
            if pool and len(us.items) < n[1]:
                us.items = (*us.items, g.rng.choice(pool))
        us.perm["hp"] = us.perm.get("hp", 0.0) + n[3]


# ---------------------------------------------------------------------------------- hero augments
@game_hook("pick", "举高点，提伯斯！我看不到舞台")
def annie_pick(g, p, aug, n, **info):
    _gain_named(g, p, aug)
    for name in re.findall(r"解锁【([^】]+)】", aug.desc):
        g.unlock_champion(p, name)


@augment(
    "举高点，提伯斯！我看不到舞台",
    note="as a 魔法术师 安妮 follows the mana rules of the caster role and gets the attack range every caster of the "
    "roster has; riding 提伯斯 puts her on the hex next to him and makes her untargetable while he lives",
)
def annie_rides_tibbers(sim, team, aug, n):
    annie = _strongest_named(sim, team, "安妮")
    if annie is None:
        return
    cfg = sim.cfg
    annie.role = "caster"
    annie.mana_on_attack = cfg.mana_on_attack.get("caster", 0.0)
    annie.mana_regen += cfg.caster_mana_regen
    annie.range = max(annie.range, min(c.attack_range for c in sim.gd.roster if c.role == "caster"))
    tibbers = _strongest_named(sim, team, "提伯斯")
    if tibbers is None:
        return

    def mount():
        if annie.alive and tibbers.alive:
            sim.move_unit(annie, sim.free_hex_near(tibbers.hex))
            annie.untargetable_until = float("inf")

    def dismount(sim, dead, killer):
        if dead is tibbers and annie.alive:
            annie.untargetable_until = sim.now

    sim.after(0.0, mount)
    sim.team_death[team].append(dismount)


KENNEN = "他是电 他是光"


@game_hook("pick", KENNEN)
def kennen_pick(g, p, aug, n, **info):
    _gain_named(g, p, aug)


@augment(
    KENNEN,
    note="the true damage gained per kill is not published: sim.assumed.kennen_true_damage_per_kill, 1 by default; "
    "it is added to every hit of his skill; as a 魔法刺客 he only takes the assassin role's targeting and damage rules",
)
def electric_kennen(sim, team, aug, n):
    kennen = _strongest_named(sim, team, "凯南")
    if kennen is None:
        return
    kennen.role = "assassin"
    kennen.mana_on_attack = sim.cfg.mana_on_attack.get("assassin", 0.0)
    gain = sim.cfg.assumed.get("kennen_true_damage_per_kill", 1.0)
    key = KENNEN + "_真实伤害"  # "额外真实伤害", kept on the unit between rounds

    def shock(sim, u, target, dealt, kind, attack, skill, crit):
        extra = flag(u, key)
        if skill and extra > 0 and target.alive:
            sim.damage(u, target, extra, TRUE)

    kennen.h_deal.append(shock)
    kennen.h_kill.append(lambda sim, u, victim: sim.bump_flag(u, key, gain))
