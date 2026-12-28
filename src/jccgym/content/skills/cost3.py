"""Skills of the 3-cost champions.

Numbers come from ``c.v(label)`` (the official per-star formulas) and ``c.nums`` (the numbers
printed in the description); nothing here is copied from another game.
"""

from jccgym.content.common import flag, strongest
from jccgym.content.registry import passive, skill
from jccgym.sim import hexgrid as hg
from jccgym.sim.unit import PHYS, TRUE

HORN = "巴德的旅者号角"
ECHO = "毁灭回响"  # 赛娜's mark


@skill("阿木木")
def amumu(c):
    c.heal(c.u, c.v("治疗"))
    for e in c.nearest(int(c.nums[1])):
        c.magic(e, c.v("伤害"))
        c.stun(e, c.v("晕眩时长"))


@skill("布隆")
def braum(c):
    c.shield(c.u, c.v("护盾"), c.nums[0])
    for e in c.adjacent():
        c.magic(e, c.v("伤害"))
        c.stun(e, c.nums[3])


@skill("贝蕾亚")
def briar(c):
    u, sim, n = c.u, c.sim, c.nums
    c.heal(u, c.v("治疗"))
    t = next(iter(c.farthest(1, within=int(n[1]))), c.t)
    if t is None:
        return
    sim.dash_next_to(u, t)
    u.target = t
    for e in c.around(t, int(n[2])):
        c.phys(e, c.v("范围伤害"))

    def slash(sim, u, t):
        sim.damage(u, t, sim.skill_value(u, "斩击伤害"), PHYS, skill=True)
        u.state["slashes"] -= 1
        if not u.state["slashes"]:
            sim.add(u, "as_pct", -n[5])

    if not u.state.get("slashes"):
        sim.add(u, "as_pct", n[5])
    u.state["slashes"] = u.state.get("slashes", 0) + int(n[4])
    c.empower(int(n[4]), slash)


@passive("巴德")
def bard_passive(sim, u):
    if any(i.name == HORN for i in u.items):
        u.h_cast.append(lambda sim, u: sim.count(u.team, "木灵"))
    elif u.spec is not None and not flag(u, "旅者号角"):
        sim.give_item(u.team, HORN)
        sim.bump_flag(u, "旅者号角")


@skill(
    "巴德",
    note="the wave is a one-hex-wide line through the target and the 30% loss per enemy compounds; the horn is handed out once per unit "
    "(flag 旅者号角); with it equipped each cast only counts a 木灵 in the team events, because the experience per 木灵 and the extra mana "
    "per attack are not in the dataset (the +130 mana cost is the item's own text)",
)
def bard(c):
    keep, floor = 1.0 - c.nums[1] / 100.0, c.nums[2] / 100.0
    scale = 1.0
    for e in c.line():
        c.magic(e, c.v("伤害") * max(scale, floor))
        scale *= keep


@passive("艾克")
def ekko_passive(sim, u):
    n = u.cdef.desc_nums(u.star)
    secs = int(n[0])
    owed = u.state["rewind"] = [0.0] * secs  # healing still to come, one slot per second

    def hurt(sim, u, src, dealt, kind, attack, skill):
        part = dealt * n[1] / 100.0 / secs
        for i in range(secs):
            owed[i] += part

    def tick():
        sim.heal(u, u, owed.pop(0))
        owed.append(0.0)

    u.h_hurt.append(hurt)
    sim.every(1.0, tick, owner=u)


@skill("艾克", note="read as: 35% of each hit taken is healed back over the next 4 seconds (once a second), and the cast pays out at once what is still owed")
def ekko(c):
    owed = c.u.state["rewind"]
    c.heal(c.u, sum(owed) + c.v("治疗"))
    owed[:] = [0.0] * len(owed)
    if c.t is not None:
        c.magic(c.t, c.v("伤害"))


@passive("伊芙琳")
def evelynn_passive(sim, u):
    n = u.cdef.desc_nums(u.star)
    t = sim._acquire(u)
    if t is not None:
        free = [h for h in hg.NEIGHBORS[t.hex] if sim.grid[h] is None]
        if free:  # the free hex next to the target that is farthest from where she stood
            sim.move_unit(u, max(free, key=lambda h: (hg.DIST[u.hex][h], -h if u.team else h)))
    sim.stealth(u, n[0])
    until = sim.now + n[0]
    cut = 1.0 - n[2] / 100.0
    u.h_in.append(lambda sim, u, src, amount, kind, attack, skill: amount * cut if sim.now < until and kind != TRUE and len(sim.alive[u.team]) > n[1] else amount)


@skill(
    "伊芙琳",
    note="the half circle is the hexes next to her on the target's side",
)
def evelynn(c):
    t = c.t
    if t is None:
        return
    pen = c.nums[5] / 100.0
    others = [e for e in c.sim.units_on(hg.cone(c.u.hex, t.hex, 1, 0.1), 1 - c.u.team) if e is not t]
    c.magic(t, c.v("伤害"), pen=pen)
    for e in others:
        c.magic(e, c.v("次要伤害"), pen=pen)


@skill("加里奥")
def galio(c):
    c.shield(c.u, c.v("护盾"), c.nums[0])
    for t in c.highest(lambda e: e.damage_dealt):
        c.stun(t, c.nums[2])
        c.magic(t, c.v("伤害"))


@passive("奎桑提")
def ksante_bias(sim, u):
    if not flag(u, "本命"):
        return
    n = u.cdef.desc_nums(u.star)
    sim.add(u, "armor", n[4])
    sim.add(u, "mr", n[4])
    u.h_attack.append(lambda sim, u, t: sim.damage(u, t, sim.skill_value(u, "全盛姿态"), PHYS))


@skill(
    "奎桑提",
    note="the charge knocks the target one hex back and follows it, hitting the enemies on that line up to one hex behind the target; "
    "the taunt has no stated radius or duration: every enemy that has him in attack range switches its target to him",
)
def ksante(c):
    u, sim, n = c.u, c.sim, c.nums
    c.shield(u, c.v("护盾"), n[0])
    t = c.t
    if t is None:
        return
    hit = c.line(t, length=hg.DIST[u.hex][t.hex] + 1)
    sim.push(t, u.hex)
    sim.dash_next_to(u, t)
    for e in hit:
        c.stun(e, n[2])
    c.phys(t, c.v("伤害"))
    for e in c.enemies():
        if hg.DIST[e.hex][u.hex] <= e.range and e.cc_immune_until <= sim.now:
            e.target = u


@passive("卡莎")
def kaisa_passive(sim, u):
    n = u.cdef.desc_nums(u.star)

    def volley(sim, u, t):
        if u.attack_count % int(n[0]):
            return
        for _ in range(int(n[1])):
            if not t.alive:
                t = next(iter(sim.nearest(u, sim.targetable(sim.enemies(u)), 1)), None)
                if t is None:
                    return
            sim.damage(u, t, sim.skill_value(u, "伤害"), PHYS, skill=True)

    u.h_attack.append(volley)


@skill("卡莎", note="the 3 missiles all go to the attack target (to the nearest enemy once it is dead); the text does not say whom they hit")
def kaisa(c):
    c.sim.add(c.u, "as_pct", c.nums[3])


@skill("玛尔扎哈", note="the beam's damage is dealt in equal parts at the 4 explosions, which are centred on the target; if the target dies the beam moves to the enemy nearest to it")
def malzahar(c):
    if c.t is None:
        return
    n, sim = c.nums, c.sim
    beats = int(n[2])
    part = c.v("伤害") / beats
    aim = [c.t]

    def beat(i):
        if not aim[0].alive:
            aim[0] = next(iter(c.nearest(1, origin=aim[0])), aim[0])
        spot = aim[0].hex
        c.magic(aim[0], part)
        for e in c.around(spot, int(n[3])):
            sim.shred(e, n[5], n[4])
            c.magic(e, c.v("范围伤害"))

    c.channel(n[0])
    c.repeat(beats, n[0] / beats, beat, first=n[0] / beats)


@passive("赛娜")
def senna_passive(sim, u):
    n = u.cdef.desc_nums(u.star)

    def reap(sim, u, victim):
        if victim.marks.pop(ECHO, None) is not None:
            sim.add(u, "amp", n[2])

    u.h_kill.append(reap)


@skill("赛娜", note="the detonation, whose damage type is not stated, is physical; the mark lasts for the whole fight")
def senna(c):
    t = c.t
    if t is None:
        return
    if t.marks.pop(ECHO, None) is not None:
        c.phys(t, c.v("爆炸伤害"))
        c.sim.add(c.u, "amp", c.nums[2])
    else:
        c.phys(t, c.v("伤害"))
        if t.alive:
            c.sim.mark(t, ECHO, 9999.0, c.u)


@skill("斯维因")
def swain(c):
    u, sim = c.u, c.sim
    if "demon" in u.state:
        c.heal(u, c.v("治疗"))
        u.state["demon"] += 1
        return
    u.state["demon"] = 0  # number of later casts, each of which raises the aura's damage
    sim.add(u, "hp", c.v("最大生命值"))

    def aura():
        amount = sim.skill_value(u, "伤害") + u.state["demon"] * sim.skill_value(u, "伤害提升")
        for e in sim.enemies_within(u, 1):
            c.magic(e, amount)

    sim.every(1.0, aura, owner=u)


@skill("辛德拉", note="'behind the target' is every enemy farther along the caster-to-target direction than the target; with nobody there the ball does not bounce")
def syndra(c):
    t = c.t
    if t is None:
        return
    (ux, uy), (tx, ty) = hg.XY[c.u.hex], hg.XY[t.hex]
    behind = [e for e in c.enemies() if e is not t and (hg.XY[e.hex][0] - tx) * (tx - ux) + (hg.XY[e.hex][1] - ty) * (ty - uy) > 0]
    c.magic(t, c.v("伤害"))
    if behind:
        c.magic(min(behind, key=lambda e: (len(e.items), hg.DIST[t.hex][e.hex], e.uid)), c.v("次要伤害"))


def _tibbers_frenzy(sim, u) -> None:
    """Start, or restart, the attack speed that fades to nothing over the stated time."""
    n = u.cdef.desc_nums(u.star)
    st = u.state
    st["frenzy_run"] = run = st.get("frenzy_run", 0) + 1
    steps = int(n[3] * 2)

    def set_bonus(i):
        if st["frenzy_run"] == run and u.alive:
            bonus = n[4] * (steps - i) / steps
            sim.add(u, "as_pct", bonus - st.get("frenzy", 0.0))
            st["frenzy"] = bonus

    set_bonus(0)
    for i in range(1, steps + 1):
        sim.after(n[3] * i / steps, set_bonus, i)


@passive("提伯斯")
def tibbers_passive(sim, u):
    n = u.cdef.desc_nums(u.star)

    def enrage(sim, u):
        if u.state.get("enraged") or not u.alive:
            return
        u.state["enraged"] = True
        sim.add(u, "hp", sim.skill_value(u, "生命值"))
        sim.add(u, "ad_pct", n[2])
        _tibbers_frenzy(sim, u)

    sim.at_hp_below(u, n[0] / 100.0, enrage)
    u.h_ally_death.append(lambda sim, u, dead: enrage(sim, u) if dead.name == "安妮" and strongest(sim, dead) else None)


@skill("提伯斯")
def tibbers(c):
    c.shield(c.u, c.v("护盾"), c.nums[5])
    if c.u.state.get("enraged"):
        _tibbers_frenzy(c.sim, c.u)


@passive("佛耶戈")
def viego_passive(sim, u):
    u.h_takedown.append(lambda sim, u, victim: sim.bump_flag(u, "参与击败"))


@skill("佛耶戈", note="takedowns are counted in the per-unit flag 参与击败, one more sword per 8 of them; all swords hit the target, with no delay")
def viego(c):
    t = c.t
    if t is None:
        return
    for _ in range(int(c.nums[0] + flag(c.u, "参与击败") // c.nums[2])):
        if not t.alive:
            break
        c.phys(t, c.v("伤害"))


@skill("德莱文")
def draven(c):
    if c.t is None:
        return
    n = c.nums
    spot = c.t.hex
    c.phys(c.t, c.v("伤害"))
    c.repeat(int(n[1]), 1.0, lambda i: c.split(c.around(spot, int(n[2])), c.v("漩涡伤害"), PHYS), first=1.0)
