"""Skills of the 1-cost champions.

Numbers come from ``c.v(label)`` (the official per-star formulas) and ``c.nums`` (the numbers
printed in the description); nothing here is copied from another game.
"""

from jccgym.content.common import flag, strongest
from jccgym.content.registry import passive, skill
from jccgym.sim.unit import MAGIC, PHYS, TRUE


@skill("伊莉丝", note="the web hits the top damage dealer directly; no projectile that a nearer enemy could block")
def elise(c):
    u = c.u
    if not u.state.get("spider"):
        u.state["spider"] = True
        c.sim.add(u, "hp", c.v("额外生命值"))
    else:
        c.heal(u, c.v("治疗"))
    pool = c.enemies()
    if pool:
        t = max(pool, key=lambda e: (e.damage_dealt, -e.uid))
        c.stun(t, c.nums[1])
        c.magic(t, c.v("伤害"))


@passive("纳尔")
def gnar(sim, u):
    u.max_mana = 0  # the 0/3 bar is an attack counter, not mana

    def rock(sim, u, t):
        sim.damage(u, t, sim.skill_value(u, "伤害"), PHYS, skill=True)
        sim.add(u, "as_pct", sim.skill_value(u, "攻击速度"))

    def count(sim, u, t):
        if u.attack_count % 3 == 2:
            u.next_attacks.append(rock)

    u.h_attack.append(count)


@skill("卡特琳娜")
def katarina(c):
    hit = c.adjacent()
    for e in hit:
        c.magic(e, c.v("旋转伤害"))
    if c.t is not None and c.t.alive:
        c.magic(c.t, c.v("伤害"))
        if c.t not in hit:
            hit.append(c.t)
    for e in hit:
        c.sim.mark(e, "沉醉", c.nums[2], c.u)


@skill("凯隐", note="the dash is not simulated; the sweep hits a 2-hex line toward the target")
def kayn(c):
    for e in c.line(length=int(c.nums[0])):
        c.phys(e, c.v("伤害"))


@passive("凯隐")
def kayn_bias(sim, u):
    if not flag(u, "本命"):
        return
    n = u.cdef.desc_nums(u.star)

    def transform(sim, u):
        sim.untargetable(u, 1.0)
        bonus = n[3] / 100.0
        u.h_deal.append(lambda sim, u, t, dealt, kind, attack, skill, crit: sim.damage(u, t, dealt * bonus, MAGIC) if (attack or skill) else None)

    sim.at_hp_below(u, n[2] / 100.0, transform)


@passive("凯南")
def kennen(sim, u):
    u.flat_dr += sim.skill_value(u, "伤害减免")

    def zap():
        for e in sim.enemies_within(u, 1):
            sim.damage(u, e, sim.skill_value(u, "伤害"), MAGIC, skill=True)

    sim.every(1.0, zap, owner=u)


@passive("可酷伯")
def kobuko_passive(sim, u):
    if strongest(sim, u):
        heat = sim.ctx[u.team].get("热度", 0)
        sim.add(u, "hp", heat * u.cdef.desc_nums(u.star)[0] / 100.0)


@skill("可酷伯")
def kobuko(c):
    u, sim = c.u, c.sim
    sim.every(1.0, lambda: sim.heal(u, u, sim.skill_value(u, "治疗")), owner=u, times=int(c.nums[2]))


@skill("莉莉娅")
def lillia(c):
    c.heal(c.u, c.v("治疗"))
    if c.t is None:
        return
    for e in c.around(c.t, int(c.nums[1])):
        c.magic(e, c.v("伤害"))
        c.sim.weaken(e, c.nums[4], c.nums[3])


@skill("妮蔻")
def neeko(c):
    if c.t is None:
        return
    t = c.t
    for _ in range(int(c.nums[0])):
        if not t.alive:
            break
        c.magic(t, c.v("伤害"))
        if not t.alive:
            c.sim.grant_perm(c.u, "ap", c.nums[2])


@passive("奥拉夫")
def olaf(sim, u):
    n = u.cdef.desc_nums(u.star)
    u.h_attack.append(lambda sim, u, t: sim.heal(u, u, sim.skill_value(u, "治疗")))

    def undying(sim, u, killer):
        if u.state.get("undying"):
            return False
        u.state["undying"] = True
        u.hp = u.max_hp
        sim.add(u, "as_pct", n[1])
        sim.every(1.0, lambda: sim.damage(None, u, u.max_hp * n[2] / 100.0, TRUE), owner=u)
        return True

    u.h_death.append(undying)


@passive("瑟提")
def sett_passive(sim, u):
    n = u.cdef.desc_nums(u.star)
    sim.add(u, "hp_pct", n[0])
    if flag(u, "本命"):
        sim.every(n[3], lambda: sim.heal(u, u, u.max_hp * n[4] / 100.0 * (1.0 + (1.0 - u.hp / u.max_hp))), owner=u)


@skill("瑟提")
def sett(c):
    c.heal(c.u, c.v("治疗量"))
    for _ in range(2):
        if c.t is not None and c.t.alive:
            c.phys(c.t, c.v("伤害"))


@skill("塔里克")
def taric(c):
    amount, dur = c.v("护盾"), c.nums[0]
    c.shield(c.u, amount, dur)
    hurt = [a for a in c.sim.nearest(c.u, c.allies(False), 6) if a.hp < a.max_hp]
    other = hurt[0] if hurt else next(iter(c.sim.nearest(c.u, c.allies(False), 1)), None)
    if other is not None:
        c.shield(other, amount, dur)


@skill("韦鲁斯")
def varus(c):
    if c.t is None:
        return
    t = c.t
    others = c.around(t, 1, include_center=False)
    c.phys(t, c.v("伤害"))
    for e in others:
        c.phys(e, c.v("次要伤害"))
    for e in [t, *others]:
        c.sim.chill(e, c.nums[3], c.nums[2])


@skill("芸阿娜", note="each cast adds one more orb per attack; the text does not say whether casts stack")
def yunara(c):
    u = c.u
    if not u.state.get("orbs"):
        u.h_attack.append(lambda sim, u, t: sim.damage(u, t, sim.skill_value(u, "伤害") * u.state["orbs"], PHYS, skill=True))
    u.state["orbs"] = u.state.get("orbs", 0) + 1


@passive("吉格斯")
def ziggs_passive(sim, u):
    u.h_attack.append(lambda sim, u, t: sim.damage(u, t, sim.skill_value(u, "攻击附加的伤害"), MAGIC))


@skill("吉格斯")
def ziggs(c):
    if c.t is None:
        return
    t = c.t
    others = c.around(t, 1, include_center=False)
    c.magic(t, c.v("主要伤害"))
    for e in others:
        c.magic(e, c.v("次要伤害"))


@skill("佐伊", note="the ball flies from the caster toward the farthest enemy and hits the first unit on that line")
def zoe(c):
    far = c.farthest(1)
    if not far:
        return
    path = c.line(far[0]) or far
    amount = c.v("伤害")
    for e in path:
        before = e.hp + e.shield_total(c.sim.now)
        c.magic(e, amount)
        if e.alive:
            break
        amount -= before  # the overflow carries on to the next enemy on the path
        if amount <= 0:
            break
