"""Skills of the 5-cost champions.

Numbers come from ``c.v(label)`` (the official per-star formulas) and ``c.nums`` (the numbers
printed in the description); nothing here is copied from another game.

State shared with the unique traits of these champions: ``u.state["骑乘"]`` is truthy while 芮尔 is
mounted (set by the 节奏大师 trait, read here). 奈德丽's forms (the 马里亚奇 text) are handled here in
full; ``u.state["美洲狮"]`` is truthy while she is a cougar.
"""

import math

from jccgym.content.common import flag, trait_active
from jccgym.content.registry import passive, skill
from jccgym.sim import hexgrid as hg
from jccgym.sim.unit import MAGIC, PHYS

CARD_RANKS = 13  # 崔斯特's deck: assumed to be a standard one, the game does not publish it


def _free_cast(sim, u):
    """Book a cast that does not go through the mana bar: counters and cast hooks as for a normal one."""
    u.cast_count += 1
    sim.count(u.team, "casts")
    for fn in u.h_cast:
        fn(sim, u)
    for fn in sim.team_cast[u.team]:
        fn(sim, u)


def _target(c):
    """The cast's target while it lives, then the nearest enemy."""
    return c.t if c.t is not None and c.t.alive else next(iter(c.nearest(1)), None)


def _longest_line(pool):
    """The units of ``pool`` on the straight line that crosses the most of them, in order along it."""
    best = pool[:1]
    by_hex = {e.hex: e for e in pool}
    for a in pool:
        for b in pool:
            if a is not b:
                row = [a] + [by_hex[h] for h in hg.line(a.hex, b.hex) if h in by_hex]
                if len(row) > len(best):
                    best = row
    return best


def _group(c, radius):
    """The enemy with the most enemies within ``radius`` hexes (the nearest such one), and that group."""
    best = None
    for e in c.enemies():
        members = c.around(e, radius)
        key = (len(members), -hg.DIST[c.u.hex][e.hex], -e.uid)
        if best is None or key > best[0]:
            best = (key, e, members)
    return (best[1], best[2]) if best else (None, [])


def _land_beyond(sim, u, spot, origin):
    """Move ``u`` to the free hex next to ``spot`` that is farthest from ``origin`` (a dash through a unit)."""
    free = [h for h in hg.NEIGHBORS[spot] if sim.grid[h] is None or sim.grid[h] is u]
    if free:
        sim.move_unit(u, max(free, key=lambda h: (hg.DIST[origin][h], -h)))


@skill("阿卡丽(K/DA)", note="she ends on the free hex behind the last enemy of the line; igniting the paint removes it; 易损 is renewed twice a second while an enemy is painted or stands on a painted hex")
def akali_kda(c):
    u, sim, n, st = c.u, c.sim, c.nums, c.u.state
    if "颜料" not in st:
        st["颜料"] = (set(), set())  # ids of the painted enemies, painted hexes
        sim.every(0.5, lambda: [sim.vulnerable(e, n[1], 1.0) for e in soaked()], owner=u)
    painted, hexes = st["颜料"]

    def soaked():
        return [e for e in sim.enemies(u) if e.uid in painted or e.hex in hexes]

    pool = [e for e in c.enemies() if e.uid not in painted] or c.enemies()
    if not pool:
        return
    row = _longest_line(pool)
    if hg.DIST[u.hex][row[0].hex] > hg.DIST[u.hex][row[-1].hex]:
        row.reverse()
    start, end = row[0].hex, row[-1].hex
    track = [start] + hg.line(start, end)
    hexes.update(track[: track.index(end) + 1])
    for e in row:
        c.phys(e, c.v("伤害"))
        painted.add(e.uid)
        sim.vulnerable(e, n[1], 1.0)
    _land_beyond(sim, u, end, u.hex)
    if u.cast_count % int(n[2]) == 0:
        for e in soaked():
            c.phys(e, c.v("引燃伤害"))
        painted.clear()
        hexes.clear()


@passive("阿卡丽(真实伤害)")
def akali_true_damage_passive(sim, u):
    n = u.cdef.desc_nums(u.star)

    def takedown(sim, u, victim):
        sim.bump_flag(u, "参与击败")
        if u.spec is None or flag(u, "参与击败") % n[0]:
            return
        if sim.ctx[u.team].get("真实伤害面", "A") == "A":
            sim.give_gold(u.team, n[1])
        else:
            sim.reward(u.team, "player_heal", n[5])

    def casting(sim, u):
        sim.buff(u, "dr", n[10], sim.cfg.cast_time)
        sim.stealth(u, sim.cfg.cast_time)

    u.h_takedown.append(takedown)
    u.h_cast.append(casting)


@skill("阿卡丽(真实伤害)", note="the damage reduction and the immunity to being attacked last for the cast time; the takedown counter is the unit flag 参与击败 and carries over between rounds; the bomb lands on the slashed target's hex")
def akali_true_damage(c):
    if c.t is None:
        return
    u, t, n, spot = c.u, c.t, c.nums, c.t.hex
    c.magic(t, c.v("伤害") * (1.0 + n[9] / 100.0 if t.role == "tank" else 1.0))
    _land_beyond(c.sim, u, spot, u.hex)
    c.split(c.around(spot, int(n[12])), c.v("爆炸伤害"))


@passive("厄斐琉斯")
def aphelios_passive(sim, u):
    n = u.cdef.desc_nums(u.star)
    u.state["飞轮刃"] = 0

    def equip(count):
        had = u.state["飞轮刃"]
        u.state["飞轮刃"] = min(n[1], had + count)
        if had < n[1] <= u.state["飞轮刃"]:
            sim.add(u, "ad_pct", n[4])
            u.range = 99

    def chakrams(sim, u, t):
        if u.attack_count % int(n[0]) == 0:
            equip(1)
        sim.damage(u, t, sim.skill_value(u, "飞轮刃伤害") * u.state["飞轮刃"], PHYS, skill=True)

    u.h_attack.append(chakrams)
    if flag(u, "本命"):
        equip(n[11])


@skill("厄斐琉斯", note="the 16 bolts are not tracked one by one: every enemy in the 2-hex cone behind a target is hit by one; a bolt deals the share of the main damage that the description prints for the unit's star level (56 of 375 at 1 star), because the formula table only has the 4-star 100%")
def aphelios(c):
    u, n = c.u, c.nums
    for t in c.nearest(int(n[5])):
        ray = hg.line(u.hex, t.hex)
        behind = c.sim.units_on(hg.cone(t.hex, ray[-1], 2), 1 - u.team) if ray and ray[-1] != t.hex else []
        c.phys(t, c.v("伤害"))
        for e in behind:
            c.phys(e, c.v("伤害") * n[8] / n[6])
    c.buff(u, "as_pct", n[10], n[9])


@passive("蒙多医生", note="the 3000 maximum health is checked once a second; mana is locked during the 5 seconds of the skill")
def mundo_passive(sim, u):
    n = u.cdef.desc_nums(u.star)

    def check():
        if u.max_hp >= n[0]:
            watch[0] = False
            sim.add(u, "hp_pct", n[1])
            u.h_attack.append(lambda sim, u, t: sim.damage(u, t, sim.skill_value(u, "【斗志满满】伤害"), MAGIC, skill=True))

    watch = sim.every(1.0, check, owner=u, first=0.0)


@skill("蒙多医生")
def mundo(c):
    u, sim, n = c.u, c.sim, c.nums
    ticks = int(n[3])
    c.lock_mana(n[3])

    def tick():
        sim.heal(u, u, sim.skill_value(u, "治疗") / ticks)
        for e in sim.enemies_within(u, int(n[5])):
            sim.damage(u, e, sim.skill_value(u, "伤害"), MAGIC, skill=True)

    sim.every(1.0, tick, owner=u, times=ticks)


@passive("格温")
def gwen_passive(sim, u):
    def snip(sim, u, t):
        others = [e for e in sim.units_on(hg.cone(u.hex, t.hex, 2), 1 - u.team) if e is not t]
        sim.damage(u, t, sim.skill_value(u, "额外伤害"), MAGIC, skill=True)
        for e in others:
            sim.damage(u, e, sim.skill_value(u, "锥形伤害"), MAGIC, skill=True)

    def chase(sim, u, victim):
        nxt = sim.acquire(u)
        if nxt is not None and sim.dist(u, nxt) > u.range:
            sim.dash_next_to(u, nxt)

    u.h_attack.append(snip)
    u.h_takedown.append(chase)


@skill("格温", note="the cone of her attacks is 2 hexes deep; she dashes when a takedown leaves her without an enemy in range; the scissors cut the target's whole row at once")
def gwen(c):
    if c.t is None:
        return
    row = [e for e in c.enemies() if e.hex // hg.COLS == c.t.hex // hg.COLS]
    for e in row:
        c.magic(e, c.v("同排伤害"))
    c.split(row, c.v("分摊伤害"))
    if len(row) <= c.nums[4]:
        c.sim.gain_mana(c.u, c.nums[5])


def _lee_hit(c, t, amount, radius, share):
    others = c.around(t, radius, include_center=False)
    c.phys(t, amount)
    for e in others:
        c.phys(e, amount * share / 100.0)


@skill("李青", note="every cast after the first adds one move to the combo, cycling 神龙猛击, 风回雷转, 天穹重拳; the whole combo lands at once; the mark stays on the target for the fight")
def lee_sin(c):
    u, sim, n = c.u, c.sim, c.nums
    for i in range(int(n[0]) + u.cast_count - 1):
        t = _target(c)
        if t is None:
            return
        if i % 3 == 0:  # 神龙猛击
            _lee_hit(c, t, c.v("伤害"), int(n[2]), n[3])
        elif i % 3 == 1:  # 风回雷转
            _lee_hit(c, t, c.v("旋转伤害"), int(n[6]), n[7])
            c.stun(t, n[5])
        else:  # 天穹重拳
            marked = t.marked("天穹重拳", sim.now)
            sim.mark(t, "天穹重拳", 9999.0, u)
            c.phys(t, c.v("拳击伤害"))
            if marked:
                c.true_dmg(t, c.v("拳击伤害") * n[9] / 100.0)


@skill("厄运小姐", note="each hit deals 30% less than the one before, down to the 20% floor; the ball bounces to the nearest enemy it has not hit yet, starts over once it has hit them all, and keeps hitting the last one standing")
def miss_fortune(c):
    t, n = c.t, c.nums
    k, hit = 1.0, []
    for _ in range(int(n[1])):
        if t is None:
            return
        c.phys(t, c.v("伤害") * k)
        k = max(n[3] / 100.0, k * (1.0 - n[2] / 100.0))
        hit.append(t)
        nxt = c.nearest(1, origin=t, exclude=hit)
        if not nxt:
            hit = [t]
            nxt = c.nearest(1, origin=t, exclude=hit)
        t = nxt[0] if nxt else (t if t.alive else None)


@passive("莫德凯撒")
def mordekaiser_passive(sim, u):
    n = u.cdef.desc_nums(u.star)
    u.h_cast.append(lambda sim, u: sim.buff(u, "dr", n[0], sim.cfg.cast_time))


@skill("莫德凯撒", note="the damage reduction lasts for the cast time; the claw is a line about 3 hexes wide through the target, and the 4 nearest enemies it hits are the ones empowered and pulled; later casts repeat the claw only")
def mordekaiser(c):
    u, sim, n = c.u, c.sim, c.nums
    if c.t is not None:
        hit = sim.units_on(hg.line(u.hex, c.t.hex, width=1.0), 1 - u.team)
        near = sim.nearest(u, hit, int(n[2]))
        for e in hit:
            c.magic(e, c.v("爪击伤害") * (1.0 + n[3] / 100.0 if e in near else 1.0))
        for e in near:
            sim.pull(e, u.hex)
    if u.state.get("猛击"):
        return
    u.state["猛击"] = True
    sim.add(u, "omnivamp", n[4])
    u.range += int(n[5])

    def slam(sim, u, t):
        others = [e for e in sim.enemies_within(u, int(n[7]), t.hex) if e is not t]
        sim.damage(u, t, sim.skill_value(u, "猛击目标伤害"), MAGIC, skill=True)
        for e in others:
            sim.damage(u, e, sim.skill_value(u, "猛击圆形伤害"), MAGIC, skill=True)
        u.next_attacks.append(slam)

    u.next_attacks.append(slam)


@passive("奈德丽")
def nidalee_passive(sim, u):
    low = sim.gd.trait("马里亚奇").tier_nums(0)[1] / 100.0

    def leap_away(sim, u, src, dealt, kind, attack, skill):
        if u.state.get("美洲狮") and 0.0 < u.hp < low * u.max_hp:
            u.state["美洲狮"] = False
            sim.move_unit(u, sim.free_hex_near(u.state["人类位置"]))

    u.h_hurt.append(leap_away)


@skill(
    "奈德丽",
    note="the 马里亚奇 forms are handled here: above 75% health she casts 猛扑派对 as a cougar, otherwise 生命之舞 as a human, and a cougar under 50% health "
    "leaps back to the hex she transformed on; the forms differ in nothing else (no attack range is printed for the cougar); each pounce deals 40% more than "
    "the one before and lands next to the current target; 生命之舞 heals herself, and the 3 flowers fall on random hexes next to the target and go off at once",
)
def nidalee(c):
    u, sim, n, st = c.u, c.sim, c.nums, c.u.state
    if u.hp_frac * 100.0 > sim.gd.trait("马里亚奇").tier_nums(0)[0]:  # 猛扑派对
        if not st.get("美洲狮"):
            st["美洲狮"], st["人类位置"] = True, u.hex
        amount = c.v("猛扑伤害")
        for _ in range(int(n[0])):
            t = _target(c)
            if t is None:
                return
            sim.dash_next_to(u, t)
            c.magic(t, amount)
            amount *= 1.0 + n[2] / 100.0
        return
    st["美洲狮"] = False  # 生命之舞
    c.heal(u, c.v("治疗"))
    if c.t is None:
        return
    spot = c.t.hex
    c.magic(c.t, c.v("长矛伤害"))
    for h in sim.rng.sample(hg.NEIGHBORS[spot], min(int(n[5]), len(hg.NEIGHBORS[spot]))):
        for e in c.around(h, int(n[6])):
            c.magic(e, c.v("花朵伤害"))


@passive("努努和威朗普", note="the ball circles 努努 one adjacent hex per second and hits the enemies on its hex; a cast adds 30% to its damage and size, and a ball k times as large reaches (k - 1) / 2 hexes farther, rounded; the movement speed has no number and is ignored")
def nunu_passive(sim, u):
    n = u.cdef.desc_nums(u.star)
    sim.add(u, "mana_regen", n[0])
    step = [0]

    def roll():
        grown = u.state.get("迪斯科球", 0.0)
        x, y = hg.XY[u.hex]
        ring = sorted(hg.NEIGHBORS[u.hex], key=lambda h: math.atan2(hg.XY[h][1] - y, hg.XY[h][0] - x))
        step[0] += 1
        for e in sim.enemies_within(u, int(grown / 2.0 + 0.5), ring[step[0] % len(ring)]):
            sim.damage(u, e, sim.skill_value(u, "伤害") * (1.0 + grown), MAGIC, skill=True)

    sim.every(1.0, roll, owner=u)


@skill("努努和威朗普")
def nunu(c):
    c.u.state["迪斯科球"] = c.u.state.get("迪斯科球", 0.0) + c.nums[2] / 100.0


def _pyke_strike(sim, u, t):
    row = t.hex // hg.COLS
    cross = [e for e in sim.enemies_within(u, 1, t.hex) if e.hex // hg.COLS != row]
    sim.damage(u, t, sim.skill_value(u, "主要伤害"), PHYS, skill=True)
    for e in cross:
        sim.damage(u, e, sim.skill_value(u, "次要伤害"), PHYS, skill=True)
    limit = sim.skill_value(u, "处决阈值") / 100.0
    for e in [t, *cross]:
        if e.alive and e.hp < limit * e.max_hp:
            sim.execute(u, e)


@passive("派克", note="the X is the 4 hexes diagonally next to the target; enemies' health is checked 4 times a second, the free cast costs no mana and 派克 does not leave his hex for it")
def pyke_passive(sim, u):
    seen = set()

    def watch():
        if u.stun_until > sim.now:
            return
        limit = sim.skill_value(u, "处决阈值") / 100.0
        for e in sim.targetable(sim.enemies(u)):
            if not e.alive or e.hp >= limit * e.max_hp:
                seen.discard(e.uid)
            elif e.uid not in seen:
                seen.add(e.uid)
                _free_cast(sim, u)
                _pyke_strike(sim, u, e)

    sim.every(0.25, watch, owner=u)


@skill("派克")
def pyke(c):
    if c.t is not None:
        _pyke_strike(c.sim, c.u, c.t)


@skill("芮尔", note="mounted is state['骑乘'], set by the 节奏大师 trait; each second every speaker sends one wave along the line from 芮尔 through one of the 3 nearest enemies, and mana is locked for the 4 seconds; mounted, she charges next to the centre of the largest enemy group")
def rell(c):
    u, sim, n = c.u, c.sim, c.nums
    if u.state.get("骑乘"):  # 金属小马俱乐部
        center, group = _group(c, int(n[5]))
        if center is not None:
            sim.dash_next_to(u, center)
            c.magic(center, c.v("猛击中心伤害"))
            c.split(group, c.v("猛击分摊伤害"))
        return
    c.shield(u, c.v("护盾"), n[0])  # 韵律爆音
    c.lock_mana(n[0])

    def waves():
        for t in sim.nearest(u, sim.targetable(sim.enemies(u)), int(n[2])):
            for e in sim.units_on(hg.line(u.hex, t.hex), 1 - u.team):
                sim.damage(u, e, sim.skill_value(u, "音波伤害"), MAGIC, skill=True)

    sim.every(1.0, waves, owner=u, times=int(n[0]))


@skill("塔莉垭", note="a rock whose target is dead flies to the nearest enemy; the surf follows the straight line that crosses the most enemies and she stays on her hex; the brief knock-up lasts one cast time")
def taliyah(c):
    u, n = c.u, c.nums
    if u.cast_count % int(n[2]) == 0:
        for e in _longest_line(c.enemies()):
            c.magic(e, c.v("音波伤害") + c.v("最大生命值伤害") / 100.0 * e.max_hp)
            c.stun(e, c.sim.cfg.cast_time)
        return
    for k in [1.0] * int(n[0]) + [c.encore]:
        t = _target(c)
        if t is not None and k > 0:
            c.magic(t, c.v("伤害") * k)


@passive("崔斯特")
def twisted_fate_passive(sim, u):
    ctx, n = sim.ctx[u.team], u.cdef.desc_nums(u.star)
    cards = [sim.rng.randrange(CARD_RANKS) for _ in range(int(ctx.get("商店弈子", 0)))]
    if not cards or not ctx.get("商店已刷新"):
        return
    best = max(cards.count(rank) for rank in cards)
    if best >= 5:
        sim.give_item(u.team, "皇家神秘宝箱")
    elif best == 4:
        sim.give_item(u.team, "神秘宝箱")
    elif best == 3:
        sim.give_item(u.team, "崔斯特三条")  # "随机弈子": resolved by the game from configs/game/tables.yaml
    else:
        sim.give_gold(u.team, n[0])


@skill("崔斯特", note="the loot needs ctx['商店弈子'] (number of champions in the shop) and ctx['商店已刷新'] from the game loop; a card is one of 13 equally likely ranks, the chests and the random champion are handed out by name (神秘宝箱, 皇家神秘宝箱, 崔斯特三条) and resolved from configs/game/tables.yaml; a cast while cards are left adds 5 more without stacking the attack speed")
def twisted_fate(c):
    u, n = c.u, c.nums
    if not u.state.get("卡牌"):
        c.sim.add(u, "as_pct", n[2])
    u.state["卡牌"] = u.state.get("卡牌", 0) + int(n[1])

    def card(sim, u, t):
        others = sim.nearest(t, sim.targetable(sim.enemies(u)), int(n[4]))
        sim.damage(u, t, sim.skill_value(u, "伤害"), MAGIC, skill=True)
        for e in others:
            sim.damage(u, e, sim.skill_value(u, "次要伤害"), MAGIC, skill=True)
        u.state["卡牌"] -= 1
        if not u.state["卡牌"]:
            sim.add(u, "as_pct", -n[2])

    c.empower(int(n[1]), card)


@skill("蔚", note="all slams land at once; once the target is dead the remaining slams go to the nearest enemy; the allies' shields last as long as her own")
def vi(c):
    u, sim, n = c.u, c.sim, c.nums
    edm = trait_active(sim, u, "电子舞曲")
    c.shield(u, c.v("护盾"), n[1])
    for a in sim.nearest(u, c.allies(False), int(n[3])):
        c.shield(a, c.v("友军护盾"), n[1])
    dealt = 0.0
    for _ in range(int(n[5] + (n[9] if edm else 0))):
        t = _target(c)
        if t is None:
            break
        others = c.around(t, int(n[7]), include_center=False)
        dealt += c.phys(t, c.v("伤害"))
        dealt += sum(c.phys(e, c.v("次要伤害")) for e in others)
    if edm:
        c.heal(u, dealt * n[10] / 100.0)


@passive("弗拉基米尔")
def vladimir_passive(sim, u):
    sim.add(u, "omnivamp", u.cdef.desc_nums(u.star)[0])
    sim.every(1.0, lambda: [sim.mark(e, "沉醉", 1.0, u) for e in list(sim.enemies(u)) if e.has_debuff(sim.now)], owner=u)


@skill("弗拉基米尔", note="沉醉 on debuffed enemies is renewed once a second; the chandelier comes with every 5th cast, on top of it, and falls on the centre of the largest enemy group")
def vladimir(c):
    u, sim, n = c.u, c.sim, c.nums
    for e in c.nearest(int(n[1])):
        sim.mark(e, "沉醉", n[3], u)
        c.magic(e, c.v("伤害"))
    if u.cast_count % int(n[4]) == 0:
        center, _ = _group(c, int(n[6]))
        if center is not None:
            spot = center.hex
            for e in c.enemies():
                c.magic(e, c.v("烛台伤害") * max(0.0, 1.0 - n[7] / 100.0 * hg.DIST[spot][e.hex]))


@skill("泽丽", note="her dashes are not simulated: the 6 lasers all run from her hex through the target to the edge of the board")
def zeri(c):
    n = c.nums
    for _ in range(int(n[0])):
        t = _target(c)
        if t is None:
            return
        for e in c.line(t):
            c.phys(e, c.v("伤害"), pen=n[2] / 100.0)


@skill("迦娜", note="the storm starts once, with the 4th cast, and deals its damage in 45 one-second ticks while she lives")
def janna(c):
    u, sim, n = c.u, c.sim, c.nums
    for e in c.nearest(int(n[0])):
        c.magic(e, c.v("伤害"))
    if u.cast_count == int(n[2]):
        ticks = int(n[3])
        sim.every(1.0, lambda: [sim.damage(u, e, sim.skill_value(u, "风暴伤害") / ticks, MAGIC, skill=True) for e in list(sim.enemies(u))], owner=u, times=ticks)


@passive("提莫", note="the virus ticks once a second and a new dose only renews its 15 seconds; it outlives 提莫; a zombie walks at unit speed to the nearest uninfected enemy and bursts on that enemy's hex; the mushroom lands on the current target")
def teemo_passive(sim, u):
    n = u.cdef.desc_nums(u.star)
    sick = u.state["病毒"] = {}  # id of an infected enemy -> when its virus wears off

    def tick():
        for e in list(sim.enemies(u)):
            if sick.get(e.uid, 0.0) > sim.now:
                sim.damage(u, e, sim.skill_value(u, "病毒伤害") / n[0], MAGIC, skill=True)

    def zombie(sim, dead, killer):
        if sick.pop(dead.uid, 0.0) <= sim.now:
            return
        clean = [e for e in sim.targetable(sim.enemies(u)) if sick.get(e.uid, 0.0) <= sim.now]
        for prey in sim.nearest(dead, clean, 1):
            sim.after(sim.cfg.move_time * sim.dist(dead, prey), burst, prey)

    def burst(prey):
        for e in sim.enemies_within(u, 1, prey.hex):
            sick[e.uid] = sim.now + n[0]
            sim.damage(u, e, sim.skill_value(u, "丧尸伤害"), MAGIC, skill=True)

    u.h_attack.append(lambda sim, u, t: sick.__setitem__(t.uid, sim.now + n[0]))
    sim.every(1.0, tick)
    sim.team_death[1 - u.team].append(zombie)


@skill("提莫")
def teemo(c):
    if c.t is None:
        return
    n, spot, sick = c.nums, c.t.hex, c.u.state.setdefault("病毒", {})
    for e in c.around(spot, int(n[3])):
        sick[e.uid] = c.sim.now + n[0]
        c.magic(e, c.v("蘑菇伤害") * max(0.0, 1.0 - n[5] / 100.0 * hg.DIST[spot][e.hex]))
