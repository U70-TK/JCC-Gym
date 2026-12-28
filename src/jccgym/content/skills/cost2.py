"""Skills of the 2-cost champions.

Numbers come from ``c.v(label)`` (the official per-star formulas) and ``c.nums`` (the numbers
printed in the description); nothing here is copied from another game.
"""

from jccgym.content.common import flag, trait_active
from jccgym.content.registry import passive, skill
from jccgym.sim import hexgrid as hg
from jccgym.sim.unit import MAGIC, PHYS


def _refund(sim, u, amount):
    """Mana a skill gives back: ``gain_mana`` drops it during the cast's mana lock, so grant it when the lock ends."""
    sim.at(max(sim.now, u.mana_lock_until), sim.gain_mana, u, amount)


@skill("安妮", note="the cone is 2 hexes deep; the skill text gives no 重伤 percentage, so the one printed on 红霸符 is used")
def annie(c):
    n = c.nums
    c.shield(c.u, c.v("护盾"), n[0])
    wound = c.sim.gd.item("红霸符").desc_nums()[2]
    for e in c.cone():
        c.magic(e, c.v("伤害"))
        c.sim.burn(c.u, e, n[4], n[3])
        c.sim.wound(e, wound, n[3])


@skill("艾希", note="the arrows are skill damage, not basic attacks; a cast during a volley adds 6 attacks without stacking the attack speed")
def ashe(c):
    u, n = c.u, c.nums
    if not u.state.get("volleys"):
        u.state["volley_as"] = c.v("攻击速度")
        c.sim.add(u, "as_pct", u.state["volley_as"])
    u.state["volleys"] = u.state.get("volleys", 0) + int(n[0])

    def volley(sim, u, t):
        for _ in range(int(n[2])):
            sim.damage(u, t, sim.skill_value(u, "每支箭矢的伤害"), PHYS, skill=True)
        u.state["volleys"] -= 1
        if not u.state["volleys"]:
            sim.add(u, "as_pct", -u.state["volley_as"])

    c.empower(int(n[0]), volley)


@passive("卡蜜尔", note="the hookshot only deals its damage (she is not pulled to the new target); the sweep is a cone 2 hexes deep")
def camille_passive(sim, u):
    def hookshot(sim, dead, killer):
        if u.alive and u.target is dead:
            nxt = sim._acquire(u)
            if nxt is not None:
                sim.damage(u, nxt, sim.skill_value(u, "被动伤害"), PHYS, skill=True)

    sim.team_death[1 - u.team].append(hookshot)


@skill("卡蜜尔")
def camille(c):
    for e in c.cone():
        c.phys(e, c.v("伤害"))


@skill("伊泽瑞尔", note="every 3rd cast of a 本命 unit widens the splash from 1 to 2 hexes; the 安可 missile detonates on the same target")
def ezreal(c):
    if c.t is None:
        return
    u, t, n = c.u, c.t, c.nums
    bias = flag(u, "本命")
    mult = 1.0 + n[3] / 100.0 if bias else 1.0
    radius = int(n[5] if bias and u.cast_count % int(n[4]) == 0 else n[1])
    for k in (1.0, c.encore):
        if k <= 0:
            continue
        others = c.around(t, radius, include_center=False)
        c.phys(t, c.v("伤害") * mult * k)
        for e in others:
            c.phys(e, c.v("二段伤害") * mult * k)


@skill("古拉加斯", note="a 3-star 古拉加斯 counts himself among the 3-star K/DA allies; a new cast restarts the 5 seconds")
def gragas(c):
    u, sim, n = c.u, c.sim, c.nums
    stars = sum(1 for a in c.allies() if a.star >= n[3] and "K/DA" in a.traits)
    mult = 1.0 + stars * n[4] / 100.0
    old = u.state.get("party")
    if old is None:
        u.h_attack.append(lambda sim, u, t: sim.damage(u, t, sim.skill_value(u, "额外伤害") * u.state["party"][1], MAGIC, skill=True) if sim.now < u.state["party"][0] else None)
    else:
        old[2][0] = False
    ticker = sim.every(1.0, lambda: sim.heal(u, u, sim.skill_value(u, "治疗") * mult), owner=u, times=int(n[0]))
    u.state["party"] = (sim.now + n[0], mult, ticker)


@passive("俄洛伊")
def illaoi_passive(sim, u):
    n = u.cdef.desc_nums(u.star)
    if flag(u, "名望") >= n[7]:
        sim.add(u, "dr", n[8])


@skill("俄洛伊", note="名望 is kept per unit in the 名望 flag; the gold of a 白金认证 unit also drops only in player combat")
def illaoi(c):
    u, sim, n = c.u, c.sim, c.nums
    c.heal(u, c.v("治疗"))
    for e in c.line(length=int(n[1])):
        c.magic(e, c.v("伤害"))
    if not sim.pvp:
        return
    if flag(u, "名望") >= n[7]:
        sim.give_gold(u.team, n[9])
        return
    sim.bump_flag(u, "名望", n[3] + min(sim.specs[u.team].gold, n[6]) // n[4] * n[5])
    if flag(u, "名望") >= n[7]:
        sim.add(u, "dr", n[8])


@skill("贾克斯", note="each beam runs from 贾克斯 through its target to the edge of the board")
def jax(c):
    u, n = c.u, c.nums
    if c.t is not None:
        c.heal(u, c.magic(c.t, c.v("伤害")) * n[1] / 100.0)
    c.sim.add(u, "as_pct", n[2])
    if trait_active(c.sim, u, "电子舞曲"):
        for t in c.nearest(int(n[3])):
            amount = c.v("激光伤害")
            for e in c.line(t):
                c.magic(e, amount)
                amount *= 1.0 - n[5] / 100.0


@skill("卡尔萨斯", note="the delay is the cast time; every recast hits the nearest enemy at 70% of the full damage (not compounding)")
def karthus(c):
    t, k = c.t, 1.0
    while t is not None:
        c.magic(t, c.v("伤害") * k)
        if t.alive:
            break
        k = c.nums[1] / 100.0
        t = next(iter(c.nearest(1)), None)


@skill("卢锡安", note="dashes to the free adjacent hex farthest from the target that still has it in range")
def lucian(c):
    if c.t is None:
        return
    u, t, sim = c.u, c.t, c.sim
    free = [h for h in hg.NEIGHBORS[u.hex] if sim.grid[h] is None and hg.DIST[h][t.hex] <= u.range]
    if free:
        sim.move_unit(u, max(free, key=lambda h: (hg.DIST[h][t.hex], -h)))
    for k in (1.0, 1.0, c.encore):
        if k > 0:
            c.phys(t, c.v("伤害") * k)


@skill("璐璐", note="奇思妙想 goes to the other ally that has dealt the most damage, 狂野生长 to the one with the lowest health share (herself when alone)")
def lulu(c):
    u, sim, n = c.u, c.sim, c.nums
    pool = c.allies(False) or [u]
    if u.cast_count % 2:  # 奇思妙想！
        a = max(pool, key=lambda x: (x.damage_dealt, -x.uid))
        sim.decay_buff(a, "as_pct", c.v("攻击速度"), n[2])
        if "whimsy" not in a.state:
            a.h_attack.append(lambda sim, a, t: sim.damage(a, t, a.state["whimsy"][1], MAGIC) if sim.now < a.state["whimsy"][0] else None)
        a.state["whimsy"] = (sim.now + n[2], c.v("奇思妙想额外伤害"))
    else:  # 狂野生长
        a = min(pool, key=lambda x: (x.hp / x.max_hp, x.uid))
        sim.buff(a, "hp", c.v("生命值"), n[3])
        amount = c.v("狂野生长伤害")

        def thorns():
            for e in sim.enemies_within(a, 1):
                sim.damage(u, e, amount, MAGIC, skill=True)

        sim.every(1.0, thorns, owner=a, times=int(n[3]))


@skill("拉克丝", note="the second beam hits the enemy nearest to the target")
def lux(c):
    if c.t is None:
        return
    hits = [(c.t, c.v("伤害"))] + [(e, c.v("次要伤害")) for e in c.nearest(1, origin=c.t)]
    for e, amount in hits:
        c.magic(e, amount)
        if not e.alive:
            _refund(c.sim, c.u, c.nums[2])


@skill("内瑟斯", note="the field stays on the hex it was cast from; enemies inside take the damage every second and 沉醉 lasts while they are inside (1 s, renewed every tick)")
def nasus(c):
    u, sim, n = c.u, c.sim, c.nums
    center, radius = u.hex, int(n[0])

    def tick():
        sim.heal(u, u, sim.skill_value(u, "治疗"))
        for a in sim.within(center, radius, u.team):
            if a is not u:
                sim.heal(u, a, sim.skill_value(u, "友军治疗"))
        for e in sim.within(center, radius, 1 - u.team):
            if e.max_hp < u.max_hp:
                sim.mark(e, "沉醉", 1.0, u)
            sim.damage(u, e, sim.skill_value(u, "伤害"), MAGIC, skill=True)

    sim.every(1.0, tick, owner=u, times=int(n[1]))


@skill(
    "奇亚娜",
    note="the colour is drawn at random with equal odds on every cast (the text gives neither the period nor the odds, so 金色 comes up 1 cast in 4); "
    "the line is the whole ray through the target and the dash only closes the gap to it",
)
def qiyana(c):
    if c.t is None:
        return
    u, t, sim, n = c.u, c.t, c.sim, c.nums
    color = sim.rng.randrange(4)  # 红, 绿, 蓝, 金
    if color == 3:
        sim.give_gold(u.team, n[5])
        color = sim.rng.randrange(3)
    mult = 1.0 + n[2] / 100.0 if color == 0 else 1.0
    sim.dash_next_to(u, t)
    dealt = c.phys(t, c.v("伤害") * mult)
    for e in c.line(t):
        if e is not t:
            dealt += c.phys(e, c.v("次要伤害") * mult)
    if color == 1:
        c.heal(u, dealt * n[3] / 100.0)
    elif color == 2:
        _refund(sim, u, n[4])


@skill("烈娜塔·戈拉斯克", note="each layer ticks once a second for 15 s with the damage fixed at the cast; the 2 extra enemies are those nearest to the target")
def renata(c):
    if c.t is None:
        return
    u, t, sim, n = c.u, c.t, c.sim, c.nums
    per_second = c.v("伤害") / n[1]

    def poison(e, layers):
        e.state["毒素"] = sim.now + n[1]
        sim.mark(e, "沉醉", n[6] if e.star < u.star else n[5], u)
        sim.every(1.0, lambda: sim.damage(u, e, per_second * layers, MAGIC, skill=True), owner=e, times=int(n[1]))

    others = sorted((e for e in c.enemies() if e is not t), key=lambda e: (e.state.get("毒素", -1.0) > sim.now, sim.dist(t, e), e.uid))
    poison(t, n[0])
    for e in others[: int(n[3])]:
        poison(e, n[4])


@skill("雷克顿")
def renekton(c):
    c.sim.add(c.u, "hp", c.v("治疗"))
    for e in c.adjacent():
        c.phys(e, c.v("伤害"))


@passive("莎弥拉")
def samira_passive(sim, u):
    seconds = u.cdef.desc_nums(u.star)[0]

    def charm(sim, u, t, dealt, kind, attack, skill, crit):
        if crit and t.alive and t.marks.get("沉醉", -1.0) < sim.now + seconds:  # the bullets of one cast mark once
            sim.mark(t, "沉醉", seconds, u)

    u.h_deal.append(charm)


@skill("莎弥拉", note="bullets left over when the target falls go to the nearest enemy")
def samira(c):
    t = c.t
    for _ in range(int(c.nums[1])):
        if t is None or not t.alive:
            t = next(iter(c.nearest(1)), None)
            if t is None:
                break
        c.dmg(t, c.v("伤害"))


@skill("崔丝塔娜", note="always 3 bombs, nearest enemy first; with fewer than 3 enemies they are thrown at the same ones again")
def tristana(c):
    count = int(c.nums[0])
    targets = c.nearest(count)
    for i in range(count if targets else 0):
        t = targets[i % len(targets)]
        if not t.alive:  # a second bomb for an enemy the first one killed
            t = next((e for e in targets if e.alive), None)
            if t is None:
                break
        c.phys(t, c.v("最终伤害") if i == count - 1 else c.v("伤害"))


@skill(
    "萨勒芬妮",
    note="the stream lands in 5 equal ticks over the 2.5 s pose; of the two note counts printed, 明日新星 fires 6 and 超级巨星 8, "
    "spread over the pose and aimed at the nearest enemies in turn",
)
def seraphine(c):
    u, n = c.u, c.nums
    superstar = "超级巨星" in u.traits
    ticks = 5
    c.channel(n[0])

    def stream(i):
        t = c.t if c.t is not None and c.t.alive else next(iter(c.nearest(1)), None)
        if t is not None:
            c.magic(t, c.v("伤害") / ticks)

    c.repeat(ticks, n[0] / ticks, stream, first=n[0] / ticks)
    extra = int(n[4] if superstar else n[2] if "明日新星" in u.traits else 0)

    def extra_note(i):
        pool = c.nearest(extra)
        if pool:
            c.magic(pool[i % len(pool)], c.v("额外音符伤害"))

    if extra:
        c.repeat(extra, n[0] / extra, extra_note)
    if superstar:
        for e in c.enemies():
            c.magic(e, c.v("高音符伤害"))
