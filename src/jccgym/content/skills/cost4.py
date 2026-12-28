"""Skills of the 4-cost champions.

Numbers come from ``c.v(label)`` (the official per-star formulas) and ``c.nums`` (the numbers
printed in the description); nothing here is copied from another game.
"""

from functools import cache

from jccgym.content.common import flag
from jccgym.content.registry import passive, skill
from jccgym.sim import hexgrid as hg
from jccgym.sim.unit import MAGIC, PHYS, TRUE

FAR = hg.ROWS + hg.COLS  # 无限距离: more than the distance between any two hexes


def _in_turn(pool, count):
    """Yield ``count`` targets taken in turn from ``pool``, skipping the ones that have died."""
    for i in range(count):
        alive = [e for e in pool if e.alive]
        if not alive:
            return
        yield alive[i % len(alive)]


def _volley(c, count, hit):
    """Call ``hit(enemy)`` ``count`` times on the target; if it dies the rest goes to the nearest enemy."""
    t = c.t
    for _ in range(count):
        if t is None or not t.alive:
            t = next(iter(c.nearest(1)), None)
            if t is None:
                return
        hit(t)


def _spill(c, t, amount):
    """Deal magic damage and return the share of ``amount`` left unused if it killed the target."""
    need = t.hp + t.shield_total(c.sim.now)
    dealt = c.magic(t, amount)
    return amount * (dealt - need) / dealt if not t.alive and dealt > need else 0.0


@cache
def _through(a: int, b: int) -> frozenset:
    """Hexes of the straight line through two hexes, from edge to edge of the board."""
    return frozenset((a, *hg.line(a, b), *hg.line(b, a)))


@skill("拉露恩", note="溢出伤害 is the unused share of the hit that killed the target, dealt again as magic damage; each 心之钢 shock wave hits only the target")
def lalune(c):
    t, n = c.t, c.nums
    if t is None:
        return
    spot = t.hex
    spill = _spill(c, t, c.v("魔法伤害"))
    area = c.around(spot, int(n[1]))
    share = c.v("范围伤害") / len(area) if area else 0.0
    for e in area:
        if e is t:
            spill += _spill(c, e, share)
        else:
            c.magic(e, share)
    if spill > 0:
        c.split(c.sim.nearest(t, c.enemies(), int(n[3])), spill)
    if flag(c.u, "本命"):
        _volley(c, int(n[4]), lambda e: c.magic(e, c.v("心之钢升级伤害")))


def _stack_discs(sim, u, e, amounts, n):
    """Put discs on an enemy; a full stack collapses on it and on the enemies around it."""
    discs = u.state["discs"]
    stack = discs.setdefault(e, [])
    stack.extend(amounts)
    if len(stack) < n[2] or not u.alive:
        return
    del discs[e]
    total = sum(stack)
    others = sim.nearest(e, sim.enemies(u), int(n[5]))
    sim.damage(u, e, total * n[3] / 100.0, MAGIC, skill=True)
    for o in others:
        sim.damage(u, o, total * n[4] / 100.0 / len(others), MAGIC, skill=True)


@skill(
    "悠米",
    note="each stacked disc lowers magic resist by 1 per second; the collapse uses the summed pre-mitigation damage of the stacked discs; "
    "the 安可 disc stacks with its reduced damage; the discs of a dead enemy move to the enemy nearest to it",
)
def yuumi(c):
    u, sim, n = c.u, c.sim, c.nums
    if c.t is None:
        return
    if "discs" not in u.state:
        discs = u.state["discs"] = {}

        def spin():
            for e, stack in discs.items():
                sim.add(e, "mr", -n[1] * len(stack))

        def inherit(sim, dead, killer):
            stack = discs.pop(dead, None)
            heir = sim.nearest(dead, sim.enemies(u), 1)
            if stack and heir:
                _stack_discs(sim, u, heir[0], stack, n)

        sim.every(1.0, spin, owner=u)
        sim.team_death[1 - u.team].append(inherit)

    def throw(t):
        c.magic(t, amount)
        holder = t if t.alive else next(iter(sim.nearest(t, c.enemies(), 1)), None)
        if holder is not None:
            _stack_discs(sim, u, holder, [amount], n)

    amount = c.v("伤害")
    _volley(c, 1, throw)
    if c.encore > 0:
        amount *= c.encore
        _volley(c, 1, throw)


@passive("阿狸")
def ahri_passive(sim, u):
    u.state["狐火"] = u.cdef.desc_nums(u.star)[0]


@skill(
    "阿狸",
    note="心流 starts once the 狐火 reach their maximum; its movement speed has no printed number and is left out; "
    "狐火 left when the target dies go to the nearest enemy",
)
def ahri(c):
    u, t, n = c.u, c.t, c.nums
    fires, amount = int(u.state["狐火"]), c.v("伤害")
    if t is not None and u.state.get("心流"):
        c.magic(t, c.v("次要伤害"))
        c.split(c.around(t.hex, int(n[5])), fires * amount)
    elif t is not None:
        _volley(c, fires, lambda e: c.magic(e, amount))
    u.state["狐火"] = min(fires + n[1], n[2])
    u.state["心流"] = u.state["狐火"] >= n[2]


@skill("阿利斯塔", note="周围3格内 is read as every enemy within 3 hexes of the target")
def alistar(c):
    u, n = c.u, c.nums
    c.heal(u, c.v("治疗") * (1.0 + n[1] / 100.0 * u.missing_hp / u.max_hp))
    if c.t is None:
        return
    for e in c.around(c.t, int(n[2])):
        c.stun(e, c.v("晕眩时长"))
        c.magic(e, c.v("伤害"))


@skill("阿萝拉", note="最佳直线 is the straight line through two enemies that crosses the most enemies; the blink away and back is not simulated")
def aurora(c):
    pool = c.enemies()
    best = pool[:1]
    for i, a in enumerate(pool):
        for b in pool[i + 1 :]:
            hexes = _through(a.hex, b.hex)
            hit = [e for e in pool if e.hex in hexes]
            if len(hit) > len(best):
                best = hit
    top = c.highest(lambda e: e.hp, 2, best)
    for e in best:
        c.magic(e, c.v("伤害") if e in top else c.v("次要伤害"))


@skill("盖伦", note="the ripple hits every enemy on the line from him through the target")
def garen(c):
    c.heal(c.u, c.v("治疗"))
    for e in c.line():
        c.phys(e, c.v("伤害"))
        c.sim.weaken(e, c.nums[3], c.nums[2])


@skill("格雷福斯", note="the 5 bullets go in turn to the enemies in a cone as deep as his attack range, target first; a kill while attacks are empowered adds one more")
def graves(c):
    u, sim, n = c.u, c.sim, c.nums

    def shot(sim, u, t):
        cone = sim.units_on(hg.cone(u.hex, t.hex, u.range), 1 - u.team)
        for e in _in_turn([t, *(e for e in cone if e is not t)], int(n[2])):
            sim.damage(u, e, sim.skill_value(u, "伤害"), PHYS, skill=True)
        u.state["shots"] -= 1
        sim.after(0.0, slow)  # after the engine has timed the attack that follows this one

    def slow():
        if u.state["shots"] == 0 and u.state["fast"] and u.alive:
            u.state["fast"] = False
            sim.add(u, "as_pct", -n[1])

    def load(count):
        if not u.state["fast"]:
            u.state["fast"] = True
            sim.add(u, "as_pct", n[1])
        u.state["shots"] += count
        c.empower(count, shot)

    if "shots" not in u.state:
        u.state["shots"], u.state["fast"] = 0, False
        u.h_kill.append(lambda sim, u, victim: load(1) if u.state["shots"] > 0 else None)
    if c.t is not None:
        sim.dash_next_to(u, c.t)
    load(int(n[0]))


@passive(
    "烬",
    note="violins are counters, not units: the k-th attack of a sequence is joined by k violins and from the 4th sequence by 4; "
    "the empowered attack fires the 安可 missile; only his own shots pierce, the target first, then the other enemies on the line through it",
)
def jhin(sim, u):
    n = u.cdef.desc_nums(u.star)
    every = int(n[4])
    lasting = every * (int(n[6]) - 1)  # attacks made before the 4th sequence starts
    u.state["fixed_as"] = u.base_as
    converted = [0.0]

    def convert():
        gain = u.as_pct * n[1] / n[0]
        u.ad_pct += gain - converted[0]
        converted[0] = gain

    def pierced(t):
        """Once shots pierce: the other enemies on the line through the target, nearest first."""
        if u.attack_count <= lasting:
            return []
        return [e for e in sim.units_on(hg.line(u.hex, t.hex), 1 - u.team) if e is not t]

    def fourth(sim, u, t):
        hit = [t, *pierced(t)]
        for power in (1.0, u.state.get("encore", 0.0)):  # a missile of strength 0 deals nothing
            amount = sim.skill_value(u, "伤害") * power
            for e in hit:
                sim.damage(u, e, amount, PHYS, skill=True)
                amount *= 1.0 - n[7] / 100.0

    def on_attack(sim, u, t):
        convert()
        done = u.attack_count
        k = done % every  # 0: the empowered attack has just been made
        if k:
            amount = u.ad
            for e in pierced(t):
                amount *= 1.0 - n[7] / 100.0
                sim.damage(u, e, amount, PHYS, attack=True)
        for _ in range(min(done - lasting, every) if done > lasting else (k or every)):
            sim.damage(u, t, sim.skill_value(u, "小提琴伤害"), PHYS, skill=True)
        if t.alive:
            sim.mark(t, "沉醉", n[3], u)
        if k == every - 1:
            u.next_attacks.append(fourth)
        if done == lasting:
            u.range = FAR

    u.h_attack.append(on_attack)
    sim.after(0.0, convert)


@skill("金克丝", note="each rocket goes to a random enemy within her attack range, or to the nearest enemy if none is in range")
def jinx(c):
    u, sim = c.u, c.sim
    amount = c.v("伤害")
    for _ in range(int(c.v("飞弹数量"))):
        pool = [e for e in c.enemies() if sim.dist(u, e) <= u.range] or c.nearest(1)
        if not pool:
            return
        c.phys(sim.rng.choice(pool), amount)


@passive("凯尔")
def kayle_passive(sim, u):
    u.h_attack.append(lambda sim, u, t: sim.damage(u, t, sim.skill_value(u, "被动伤害"), MAGIC))


@skill("凯尔", note="the sword rain falls on her target when the 4 seconds end; mana is locked during the 4 seconds")
def kayle(c):
    u, sim, n = c.u, c.sim, c.nums
    start = u.attack_count
    c.lock_mana(n[1])
    sim.buff(u, "as_pct", n[2], n[1])
    u.range += FAR

    def rain():
        t = sim.acquire(u)
        u.range -= FAR
        if t is None:
            return
        for e in c.around(t, int(n[3])):
            c.magic(e, c.v("范围伤害"))
        c.magic(t, c.v("圣剑伤害") * (u.attack_count - start))

    c.after(n[1], rain)


@skill("蕾欧娜", note="the 7 beams go in turn to the 7 nearest enemies")
def leona(c):
    n = c.nums
    c.shield(c.u, c.v("护盾"), n[0])
    amount = c.v("伤害")
    for e in _in_turn(c.nearest(int(n[2])), int(n[2])):
        c.magic(e, amount)
        c.sim.add(e, "mr", -n[4])


@passive("洛克")
def rook_passive(sim, u):
    n = u.cdef.desc_nums(u.star)
    u.h_attack.append(lambda sim, u, t: sim.damage(u, t, sim.skill_value(u, "攻击附加伤害"), MAGIC))
    u.h_out.append(lambda sim, u, t, amount, kind, attack, skill: amount * (1.0 + t.state.get("魂钉", 0) * n[1] / 100.0))


@skill("洛克", note="marks last for the whole fight; each nail hits and marks every enemy on the line up to the farthest enemy within 4 hexes")
def rook(c):
    u, sim, n = c.u, c.sim, c.nums
    far = next(iter(c.farthest(1, within=int(n[2]))), c.t)
    if far is None:
        return
    path = c.line(far, length=sim.dist(u, far))
    if far not in path:
        path.append(far)
    amount = c.v("大钉伤害")
    for _ in range(int(n[3])):
        for e in path:
            c.magic(e, amount)
            e.state["魂钉"] = e.state.get("魂钉", 0) + 1
    sim.dash_next_to(u, far)
    if far.alive:
        u.target = far
        c.magic(far, c.v("最终伤害"))


@skill("梅尔")
def mel(c):
    n = c.nums
    amount = c.v("伤害")
    for e in _in_turn(c.nearest(int(n[1])), int(c.v("飞弹数"))):
        stacks = e.state.get("蓝调", 0)
        c.magic(e, amount * (1.0 + stacks // int(n[3]) * n[4] / 100.0))
        e.state["蓝调"] = stacks + 1


@passive("希瓦娜")
def shyvana_passive(sim, u):
    n = u.cdef.desc_nums(u.star)
    attacks = [0]

    def breath(sim, u, t):
        attacks[0] += 1
        if attacks[0] % int(n[3]) == 0:
            for e in sim.enemies_within(u, int(n[4]), t.hex):
                sim.damage(u, e, sim.skill_value(u, "伤害"), MAGIC, skill=True)

    def transform(sim, u):
        sim.add(u, "hp", sim.skill_value(u, "生命值"))
        sim.add(u, "as_pct", n[2])
        u.h_attack.append(breath)

    sim.at_hp_below(u, n[0] / 100.0, transform)


@skill("希瓦娜", note="the dragon's every third attack hits the enemies within 1 hex of its target")
def shyvana(c):
    c.shield(c.u, c.v("护盾"), c.nums[6])


@passive("锤石")
def thresh_passive(sim, u):
    n = u.cdef.desc_nums(u.star)

    def lantern():
        sober = [e for e in sim.targetable(sim.enemies(u)) if not e.marked("沉醉", sim.now)]
        for e in sim.farthest(u, sober, 1):
            sim.mark(e, "沉醉", n[1], u)

    sim.every(n[0], lantern, owner=u)


@skill("锤石", note="the 3 nearest enemies are drained in 3 equal parts, one per second, with mana locked meanwhile; drained enemies lose maximum health, not current health")
def thresh(c):
    u, sim, n = c.u, c.sim, c.nums
    c.heal(u, c.v("治疗"))
    c.lock_mana(n[3])
    sim.buff(u, "dr", n[6], n[3])
    prey, ticks = c.nearest(int(n[4])), int(n[3])

    def drain(i):
        part = c.v("生命值吸取") / ticks
        for e in prey:
            if e.alive:
                sim.add(e, "hp", -part)
                sim.add(u, "hp", part)

    c.repeat(ticks, 1.0, drain, first=1.0)


@passive("薇恩")
def vayne_passive(sim, u):
    n = u.cdef.desc_nums(u.star)

    def tumble(sim, u):
        if sim.now >= u.state.get("tumble", -1.0):
            u.state["tumble"] = sim.now + n[2]
            sim.buff(u, "dr", sim.skill_value(u, "伤害减免"), n[0])

    u.h_cast.append(tumble)
    u.h_hurt.append(lambda sim, u, src, dealt, kind, attack, skill: tumble(sim, u) if attack or skill else None)


@skill("薇恩", note="the tumble does not move her; 被命中 is any basic attack or skill hit")
def vayne(c):
    def bolt(sim, u, t):
        sim.damage(u, t, sim.skill_value(u, "伤害"), PHYS, skill=True)
        sim.damage(u, t, t.max_hp * sim.skill_value(u, "最大生命值伤害") / 100.0, TRUE)

    c.empower(int(c.nums[3]), bolt)


@skill("孙悟空", note="the clones cross every enemy within 2 hexes once; the stolen armor and magic resist are gained at once")
def wukong(c):
    u, sim, n = c.u, c.sim, c.nums
    c.heal(u, c.v("治疗"))
    for e in c.around(u, int(n[1])):
        for stat in ("armor", "mr"):
            sim.add(e, stat, -n[3])
            sim.add(u, stat, n[3])
        c.phys(e, c.v("伤害"))


@skill("霞", note="feathers left when the target dies go to the nearest enemy")
def xayah(c):
    amount = c.v("伤害")

    def feather(e):
        c.phys(e, amount)
        c.sim.add(e, "armor", -c.nums[2])

    _volley(c, int(c.nums[0]), feather)


@skill(
    "亚索",
    note="the dash is not simulated; the thrust hits every enemy on the line through the target; every third cast adds the knock-up to the thrust; "
    "the knock-up has no printed duration and lasts one cast time",
)
def yasuo(c):
    u, t, n = c.u, c.t, c.nums
    for e in c.line():
        c.phys(e, c.v("伤害"))
    if t is not None and t.alive and u.cast_count % int(n[1]) == 0:
        c.stun(t, c.sim.cfg.cast_time)
        c.phys(t, c.v("击飞伤害"))
        for e in c.around(t.hex, int(n[3])):
            c.phys(e, c.v("猛击伤害"))


def _yone_magic(u):
    return u.ap / 100.0 > u.ad_mult


@passive("永恩")
def yone_passive(sim, u):
    def swing(sim, u, t):
        sim.damage(u, t, sim.skill_value(u, "被动伤害"), MAGIC, attack=True)

    def plan(sim, u, t):
        if _yone_magic(u) and not u.next_attacks:
            u.next_attacks.append(swing)

    u.h_attack.append(plan)
    sim.after(0.0, plan, sim, u, None)


@skill("永恩", note="each strike hits the target and the 2 enemies nearest to it; 物理/魔法 is chosen at each attack and each cast")
def yone(c):
    u, t, n = c.u, c.t, c.nums
    if t is None:
        return
    magic, bias = _yone_magic(u), flag(u, "本命")
    hit = c.magic if magic else c.phys
    pen = (n[15] if magic else n[11]) / 100.0 if bias else 0.0
    victims, amount = [t, *c.nearest(int(n[2]), origin=t, exclude=(t,))], c.v("打击伤害")
    for _ in range(int(n[3] + (n[10] if bias else 0))):
        for e in victims:
            hit(e, amount, pen=pen)
    hit(t, c.v("最终伤害"), pen=pen)


@skill(
    "约里克",
    note="the solo has no printed length: the zone ticks once per second for the 4 seconds printed for the slow, and the last tick is the final note; "
    "the zone is centred on the hex he cast from and mana is locked while it lasts",
)
def yorick(c):
    u, n = c.u, c.nums
    c.heal(u, c.v("治疗"))
    c.lock_mana(n[5])
    spot, notes = u.hex, int(n[5])

    def play(i):
        last = i == notes - 1
        for e in c.around(spot, int(n[1])):
            c.magic(e, c.v("最终伤害" if last else "伤害"))
            if last:
                c.sim.chill(e, n[4], n[5])

    c.repeat(notes, 1.0, play, first=1.0)


@skill("扎克", note="the heal lands when the charge starts; 短暂击飞 has no printed duration and lasts one cast time")
def zac(c):
    u, sim, n = c.u, c.sim, c.nums
    c.channel(n[0])
    c.lock_mana(n[0])
    sim.buff(u, "dr", n[1], n[0])
    c.heal(u, c.v("治疗"))

    def slam():
        t = sim.acquire(u)
        if t is None:
            return
        sim.dash_next_to(u, t)
        for e in c.around(t):
            c.magic(e, c.v("伤害"))
            c.stun(e, sim.cfg.cast_time)

    c.after(n[0], slam)
