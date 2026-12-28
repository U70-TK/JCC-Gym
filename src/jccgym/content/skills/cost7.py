"""Skills of the 7-cost champions.

Numbers come from ``c.v(label)`` (the official per-star formulas) and ``c.nums`` (the numbers
printed in the description); nothing here is copied from another game.
"""

from jccgym.content.registry import passive, skill
from jccgym.sim import hexgrid as hg
from jccgym.sim.unit import MAGIC, PHYS


@skill("纳什男爵", note="the band and the herald are not put on the board: each of the 8 minions picks a random enemy and its 4 attacks land at once, as skill damage of 纳什男爵")
def baron_nashor(c):
    sim, n = c.sim, c.nums
    pool = c.enemies()
    for e in pool:
        c.stun(e, n[1])
    c.split(pool, c.v("猛击物理伤害"), PHYS)
    c.split(pool, c.v("猛击魔法伤害"), MAGIC)
    for _ in range(int(n[0])):
        t = None
        for _ in range(int(n[4])):
            if t is None or not t.alive:
                pool = c.enemies()
                if not pool:
                    return
                t = sim.rng.choice(pool)
            c.phys(t, c.v("小兵伤害"))


@passive("史密奇", note="an attack gives 1 to 4 beats with equal chances; the timed cast runs the cast hooks itself and waits out a stun; the beats it releases are added to the unit flag 已释放节拍值, but the emblem threshold is not in the data, so no emblem is granted")
def smeech_passive(sim, u):
    n = u.cdef.desc_nums(u.star)
    u.state["节拍值"] = 0

    def beat(sim, u, t):
        u.state["节拍值"] += sim.rng.randint(int(n[0]), int(n[1]))

    def cast():
        if not u.alive:
            return
        if u.stun_until > sim.now:
            sim.at(u.stun_until, cast)
            return
        beats, u.state["节拍值"] = u.state["节拍值"], 0
        u.cast_count += 1
        sim.count(u.team, "casts")
        for fn in u.h_cast:
            fn(sim, u)
        for fn in sim.team_cast[u.team]:
            fn(sim, u)
        sim.shield(u, u, sim.skill_value(u, "护盾"), n[3])
        for e in sim.enemies_within(u, int(n[5])):
            sim.damage(u, e, sim.skill_value(u, "圆形伤害"), PHYS, skill=True)
        for _ in range(int(n[7])):
            t = sim.acquire(u)
            if t is None:
                break
            sim.damage(u, t, sim.skill_value(u, "打击伤害") + sim.skill_value(u, "每节拍伤害") * beats, PHYS, skill=True)
        if beats:
            sim.bump_flag(u, "已释放节拍值", beats)

    u.h_attack.append(beat)
    sim.every(n[2], cast, owner=u)


@passive("娑娜", note="the 2 allies shielded every 3 seconds are the ones with the lowest share of health, herself included; the wave's shield is shared by the whole team, herself included")
def sona_passive(sim, u):
    n = u.cdef.desc_nums(u.star)
    u.can_attack = False
    u.cc_immune_until = float("inf")

    def chord():
        sim.gain_mana(u, n[1])
        for e in sim.nearest(u, sim.targetable(sim.enemies(u)), int(n[2])):
            sim.damage(u, e, sim.skill_value(u, "被动伤害"), MAGIC, skill=True)
        for a in sorted(sim.allies(u), key=lambda a: (a.hp / a.max_hp, a.uid))[: int(n[4])]:
            sim.shield(u, a, sim.skill_value(u, "被动护盾"), n[5])

    sim.every(n[0], chord, owner=u)


@skill("娑娜")
def sona(c):
    n = c.nums
    pool = c.enemies()
    c.split(pool, c.v("音波伤害"))
    for e in pool:
        c.stun(e, n[8])
    team = c.allies()
    for a in team:
        c.shield(a, c.v("音波护盾") / len(team), n[9])


@skill("洛", note="he dashes next to the enemy with the most enemies around it (the nearest such one); the feathers are shared by the enemies within 1 hex of that enemy, 2 hexes for the real 洛 (a unit that is not summoned), whose brief knock-up lasts one cast time")
def rakan(c):
    u, sim, n = c.u, c.sim, c.nums
    radius = int(n[1] if u.summoned else n[3])
    best = None
    for e in c.enemies():
        key = (len(c.around(e, radius)), -hg.DIST[u.hex][e.hex], -e.uid)
        if best is None or key > best[0]:
            best = (key, e)
    if best is None:
        return
    group = c.around(best[1], radius)
    sim.dash_next_to(u, best[1])
    c.split(group, n[0] * c.v("伤害"))
    if not u.summoned:
        for e in group:
            c.stun(e, sim.cfg.cast_time)
