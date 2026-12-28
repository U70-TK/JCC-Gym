"""Class traits (职业).

A trait function receives a :class:`~jccgym.sim.engine.TraitCtx`: ``tc.members`` are the team's
units that have the trait, ``tc.units`` the whole team, ``tc.tier`` the index of the breakpoint
reached and ``tc.n`` the numbers of that breakpoint's official text.
"""

from jccgym.content.common import front_two_rows
from jccgym.content.registry import trait
from jccgym.data.text import nums
from jccgym.sim.hexgrid import DIST
from jccgym.sim.unit import TRUE


@trait("法师")
def mage(sim, tc):
    # n = (team ability power, member ability power)
    for u in tc.units:
        sim.add(u, "ap", tc.n[1] if u in tc.members else tc.n[0])


@trait("护卫")
def bastion(sim, tc):
    base = nums(tc.tdef.desc)[0]  # team bonus while at least one 护卫 lives
    others = [u for u in tc.units if u not in tc.members]
    for u in tc.members:
        sim.add(u, "armor", tc.n[0])
        sim.add(u, "mr", tc.n[0])
    for u in others:
        sim.add(u, "armor", base)
        sim.add(u, "mr", base)
    state = {"on": True}

    def lost(sim, dead, killer):
        if state["on"] and not any(m.alive for m in tc.members):
            state["on"] = False
            for u in others:
                if u.alive:
                    sim.add(u, "armor", -base)
                    sim.add(u, "mr", -base)

    sim.team_death[tc.team].append(lost)


@trait("编舞师")
def choreographer(sim, tc):
    # n = (shield for the front two rows, damage amp for the others); members get double
    for u in tc.units:
        mult = 2.0 if u in tc.members else 1.0
        if front_two_rows(sim, u):
            sim.shield(None, u, tc.n[0] * mult)
        else:
            sim.add(u, "amp", tc.n[1] * mult)


@trait("合奏")  # a unit is inspired at most once per fight (JCC 19.1a notice)
def collab(sim, tc):
    need = int(nums(tc.tdef.desc)[0])  # damage instances dealt or taken per 灵光一闪

    def bump(u):
        st = u.state
        if st.get("灵光"):
            return
        st["合奏次数"] = st.get("合奏次数", 0) + 1
        if st["合奏次数"] >= need:
            st["灵光"] = True
            sim.add(u, "ad_pct", tc.n[0])
            sim.add(u, "ap", tc.n[0])
            if sim.pvp:
                sim.bump_ctx(tc.team, "合奏灵光", 1)  # every 7 pay out copies; the game loop cashes it

    for u in tc.members:
        u.h_deal.append(lambda sim, u, t, dealt, kind, attack, skill, crit: bump(u))
        u.h_hurt.append(lambda sim, u, src, dealt, kind, attack, skill: bump(u))


@trait("安可")
def encore(sim, tc):
    for u in tc.members:
        u.state["encore"] = tc.n[0] / 100.0  # read by missile skills through ``c.encore``


@trait("主宰")
def juggernaut(sim, tc):
    # n = (damage reduction at full health, damage reduction at zero health)
    low, high = tc.n[0], tc.n[1]
    for u in tc.members:
        u.h_in.append(
            lambda sim, u, src, amount, kind, attack, skill: amount * (1.0 - (low + (high - low) * (1.0 - u.hp / u.max_hp)) / 100.0)
        )


@trait("音乐制作人", note="a 金曲制作人 gets the tier's value in place of the base 12%, not on top of it")
def hitmaker(sim, tc):
    base = nums(tc.tdef.desc)[0]
    ranked = sorted(tc.members, key=lambda u: (-len(u.items), -u.cost, -u.star, u.uid))
    top = ranked[: int(tc.n[0])]
    for u in tc.members:
        sim.add(u, "ad_pct", tc.n[1] if u in top else base)


@trait("经纪人", note="without a chosen 聚光灯格 the unit carrying the most items stands in it")
def manager(sim, tc):
    t = tc.tdef
    period = nums(t.desc)[1]
    stat = t.tier_nums(0)[0]
    mana = t.tier_nums(1)[0] if tc.tier >= 1 else 0.0
    gold = t.tier_nums(2)[0] if tc.tier >= 2 else 0.0
    if "聚光灯" in tc.ctx:
        star = next((u for u in tc.units if u.spec is not None and u.spec.hex == tc.ctx["聚光灯"]), None)
    else:
        star = max(tc.units, key=lambda u: (len(u.items), u.cost, u.star, -u.uid), default=None)
    if star is None:
        return

    def proc():
        sim.add(star, "ad_pct", stat)
        sim.add(star, "ap", stat)
        if mana:
            sim.gain_mana(star, mana)
        if gold:
            sim.give_gold(tc.team, gold)

    proc()
    sim.every(period, proc, owner=star)


@trait("非主流")
def outsider(sim, tc):
    # n = (crit chance, crit damage[, damage reduction])
    for u in tc.members:
        u.ability_crit += 1
        sim.add(u, "crit", tc.n[0])
        sim.add(u, "crit_dmg", tc.n[1])
        if len(tc.n) > 2:
            sim.add(u, "dr", tc.n[2])


@trait("舞者", note="the missing-health scaling is refreshed twice a second")
def dancer(sim, tc):
    # n = (attack speed, omnivamp); both grow by up to 100% with missing health
    def refresh(u):
        scale = 2.0 - u.hp / u.max_hp
        st = u.state
        d_as = tc.n[0] * scale - st.get("舞者攻速", 0.0)
        d_ov = tc.n[1] * scale - st.get("舞者吸血", 0.0)
        st["舞者攻速"] = tc.n[0] * scale
        st["舞者吸血"] = tc.n[1] * scale
        u.as_pct += d_as
        u.omnivamp += d_ov

    for u in tc.members:
        refresh(u)
        sim.every(0.5, lambda u=u: refresh(u), owner=u)


@trait("迅击鼓手")
def rapidfire(sim, tc):
    d = nums(tc.tdef.desc)  # (team attack speed %, seconds per stack, stacks per gain, max stacks)
    for u in tc.units:
        sim.add(u, "as_pct", d[0])
    for u in tc.members:
        sim.every(d[1], lambda u=u: sim.add(u, "as_pct", tc.n[0] * d[2]), owner=u, times=int(d[3] / d[2]))


@trait("主唱")
def frontman(sim, tc):
    flat = nums(tc.tdef.desc)[0]
    for u in tc.units:
        sim.add(u, "hp", flat)

    def first_cast(sim, u):
        if not u.state.get("主唱"):
            u.state["主唱"] = True
            sim.add(u, "hp_pct", tc.n[1] - tc.n[0])

    for u in tc.members:
        sim.add(u, "hp_pct", tc.n[0])
        u.h_cast.append(first_cast)


@trait("花式射手", note="a bounce deals its share of the previous hit as a fixed amount (true damage) to the nearest other enemy")
def trickshot(sim, tc):
    bounces, share = int(tc.n[0]), tc.n[1] / 100.0

    def bounce(sim, u, t, dealt, kind, attack, skill, crit):
        if not (attack or skill):
            return
        prev, last, hit, now = dealt, t, {t.uid}, sim.now
        for _ in range(bounces):
            row = DIST[last.hex]
            pool = [e for e in sim.alive[1 - u.team] if e.uid not in hit and e.untargetable_until <= now]
            if not pool:
                return
            last = min(pool, key=lambda e: (row[e.hex], e.uid))
            hit.add(last.uid)
            prev = sim.damage(u, last, prev * share, TRUE)

    for u in tc.members:
        u.h_deal.append(bounce)


@trait("天才")
def prodigy(sim, tc):
    base = nums(tc.tdef.desc)[0]
    for u in tc.units:
        sim.add(u, "mana_regen", tc.n[0] if u in tc.members else base)
    if len(tc.n) > 1:
        share = tc.n[1] / 100.0

        def mend(sim, u, t, dealt, kind, attack, skill, crit):
            pool = sim.alive[u.team]
            if pool:
                sim.heal(u, min(pool, key=lambda a: (a.hp / a.max_hp, a.uid)), dealt * share)

        for u in tc.members:
            u.h_deal.append(mend)
