"""Skills of summoned units."""

from jccgym.content.registry import passive, skill
from jccgym.sim import hexgrid as hg
from jccgym.sim.unit import PHYS


@skill("召唤:雕纹魔像", "召唤:雕纹魔像#3")
def golem(c):
    if c.t is not None:
        c.magic(c.t, c.v("伤害"))


@passive("召唤:地狱偶像")
def idol(sim, u):
    n = u.cdef.desc_nums(u.star)  # (every Nth attack, slam damage x attack damage, heal x ability power)
    every = int(n[0])

    def slam(sim, u, t):
        amount = n[1] * (1.0 + u.ad_pct / 100.0)
        hit = sim.units_on(hg.line(u.hex, t.hex), 1 - u.team) or [t]
        if u.state.get("idol_blast"):
            _centre, group = sim.best_cluster(1 - u.team, 1)
            hit = list({e.uid: e for e in [*hit, *group]}.values())
        for e in hit:
            sim.damage(u, e, amount, PHYS, skill=True)
        sim.heal(u, u, n[2] * u.ap / 100.0)

    def count(sim, u, t):
        if u.attack_count % every == every - 1:
            u.next_attacks.append(slam)

    u.h_attack.append(count)
