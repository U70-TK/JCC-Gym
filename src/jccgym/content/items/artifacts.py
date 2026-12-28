"""Artifact items (神器).

The stat line of an item is applied by the engine before these functions run; they add the text
effect, with the numbers of the item's own description in ``n``. A function may run in the middle
of a fight (a summoned copy of a unit carries its items), so nothing here assumes time zero.
"""

from collections import deque

from jccgym.content.common import flag
from jccgym.content.registry import item, no_effect, on_stun
from jccgym.sim.unit import MAGIC, PHYS

BASE_AP = 100.0  # every unit starts at 100 法术加成 (Unit.__init__); "额外法术加成" is what exceeds it
ONE_VALUE = "the text prints one value and no per-stage table, so the printed value is used at every stage"
HATS = "帽子饮品_帽子数"

no_effect("item", 'the official entry has no stat line and no numbers ("成吨的一切！"), so there is nothing to apply', "三相之力")


@item("大亨之铠")
def moguls_mail(sim, u, it, n):
    # n = (armor, magic resist, health per stack, max stacks, gold at full stacks, seconds, gold per period, unique tag)
    stacks = 0

    def harden(sim, u, src, dealt, kind, attack, skill):
        nonlocal stacks
        if stacks >= n[3] or u.hp <= 0:
            return
        stacks += 1
        sim.add(u, "armor", n[0])
        sim.add(u, "mr", n[1])
        sim.add(u, "hp", n[2])
        if stacks >= n[3]:
            sim.give_gold(u.team, n[4])
            sim.every(n[5], lambda: sim.give_gold(u.team, n[6]), owner=u)

    u.h_hurt.append(harden)


@item("死亡之蔑", note="the delayed share leaves health directly in one-second parts (shields do not absorb it) and stops at 1 health")
def deaths_defiance(sim, u, it, n):
    # n = (share of damage delayed %, seconds, unique tag)
    steps = int(n[1])
    due = deque([0.0] * steps)  # what the coming seconds will take

    def delay(sim, u, src, amount, kind, attack, skill):
        held = amount * n[0] / 100.0
        for i in range(steps):
            due[i] += held / steps
        return amount - held

    def bleed():
        part = due.popleft()
        due.append(0.0)
        lost = min(part, max(0.0, u.hp - 1.0))
        u.hp -= lost
        u.dmg_taken += lost

    u.h_in.append(delay)
    sim.every(1.0, bleed, owner=u)


@item("魔蕴", note="paid in equal parts, one a second")
def manazane(sim, u, it, n):
    # n = (seconds, total mana)
    def first_cast(sim, u):
        if u.cast_count == 1:
            sim.every(1.0, lambda: sim.gain_mana(u, n[1] / n[0]), owner=u, times=int(n[0]))

    u.h_cast.append(first_cast)


@item("金币收集者")
def gold_collector(sim, u, it, n):
    # n = (max-health % threshold, gold chance %, gold, unique tag)
    def reap(sim, u, t, dealt, kind, attack, skill, crit):
        if (attack or skill) and t.alive and 0 < t.hp < t.max_hp * n[0] / 100.0:
            sim.execute(u, t)
            if not t.alive and sim.rng.random() * 100.0 < n[1]:
                sim.give_gold(u.team, n[2])

    u.h_deal.append(reap)


@item("中娅悖论", note="the carrier keeps acting during the effect: the text does not say it is frozen")
def zhonyas_paradox(sim, u, it, n):
    # n = (health % threshold, seconds, unique tag)
    def stasis(sim, u):
        until = sim.now + n[1]
        u.invuln_until = max(u.invuln_until, until)
        u.cc_immune_until = max(u.cc_immune_until, until)
        sim.untargetable(u, n[1])

    sim.at_hp_below(u, n[0] / 100.0, stasis)


@item("碎舰者")
def hullcrusher(sim, u, it, n):
    # n = (health, 物理加成 %, 法术加成 %)
    if not sim.allies_within(u, 1, include_self=False):
        sim.add(u, "hp", n[0])
        sim.add(u, "ad_pct", n[1])
        sim.add(u, "ap", n[2])


@item("投机者之刃")
def gamblers_blade(sim, u, it, n):
    # n = (attack speed % per gold banked, gold cap, drop chance %, gold dropped, unique tag)
    sim.add(u, "as_pct", n[0] * max(0, min(sim.specs[u.team].gold, n[1])))

    def drop(sim, u, t):
        if sim.rng.random() * 100.0 < n[2]:
            sim.give_gold(u.team, n[3])

    u.h_attack.append(drop)


@item("飞升护符")
def talisman_of_ascension(sim, u, it, n):
    # n = (seconds into the fight, max-health %, mana regen, damage amp %)
    def ascend():
        if u.alive:
            sim.add(u, "hp_pct", n[1])
            sim.add(u, "mana_regen", n[2])
            sim.add(u, "amp", n[3])

    sim.after(max(0.0, n[0] - sim.now), ascend)


@item("鱼骨头")
def fishbones(sim, u, it, n):
    # n = (extra range,)
    u.state["random_target"] = True  # the engine then picks any enemy in range when the unit needs a target
    u.range += int(n[0])

    def reroll(sim, u, t):  # ... which the engine only does when the old target is gone, so drop it after every attack
        u.target = None
        sim._acquire(u)

    u.h_attack.append(reroll)


@item("连指手套", note="the movement speed bonus has no number in the text and is not applied; shrinking has no effect in the model")
def mittens(sim, u, it, n):
    u.state["burn_immune"] = True  # the engine's key for immunity to burn, wound and chill


@item("卢登的激荡", note="only a kill by an attack or a skill hit triggers it (not a burn or another item's damage)")
def ludens_tempest(sim, u, it, n):
    # n = (enemies hit, % of the excess damage, flat damage)
    hit = None  # (victim uid, time) of the latest attack or skill hit
    excess = 0.0

    def track(sim, u, t, dealt, kind, attack, skill, crit):
        nonlocal hit, excess
        if attack or skill:
            hit, excess = (t.uid, sim.now), max(0.0, -t.hp)

    def burst(sim, u, victim):
        if hit == (victim.uid, sim.now):
            amount = excess * n[1] / 100.0 + n[2]
            for e in sim.nearest(victim, sim.enemies(u), int(n[0])):
                sim.damage(u, e, amount, MAGIC)

    u.h_deal.insert(0, track)  # before any hook that may finish the target off
    u.h_kill.append(burst)


@item("密银黎明", note="stun immunity is the engine's crowd-control immunity, which also stops taunts and displacement")
def silvermere_dawn(sim, u, it, n):
    # n = (stun seconds, locked attack speed)
    u.state["fixed_as"] = n[1]  # read by the engine in attack_speed
    u.cc_immune_until = float("inf")
    u.h_attack.append(lambda sim, u, t: sim.stun(u, t, n[0]))


@item("智慧末刃", note=ONE_VALUE)
def wits_end(sim, u, it, n):
    # n = (magic damage per attack, heal as % of magic damage dealt)
    u.h_attack.append(lambda sim, u, t: sim.damage(u, t, n[0], MAGIC))

    def drain(sim, u, t, dealt, kind, attack, skill, crit):
        if kind == MAGIC:
            sim.heal(u, u, dealt * n[1] / 100.0)

    u.h_deal.append(drain)


@item("禁忌雕像", note="applies to every shield the carrier receives; the health gained stays for the fight")
def forbidden_idol(sim, u, it, n):
    # n = (share of a shield turned into max health %,)
    def convert(sim, u, src, amount):
        if u.shields:
            newest = u.shields[-1]
            part = newest[0] * n[0] / 100.0
            newest[0] -= part
            u.shielded -= part
            sim.add(u, "hp", part)

    u.h_shield.append(convert)


@item("视界专注")
def horizon_focus(sim, u, it, n):
    # n = (target's max health % as magic damage,)
    u.state.setdefault("视界专注", []).append(n[0])


@on_stun
def _horizon_strike(sim, src, tgt, duration):
    if src is not None and src.team != tgt.team:
        for pct in src.state.get("视界专注", ()):
            sim.damage(src, tgt, tgt.max_hp * pct / 100.0, MAGIC)


@item("疾射火炮")
def rapid_firecannon(sim, u, it, n):
    # n = (extra range, range per kill)
    u.range += int(n[0])

    def reach(sim, u, victim):
        u.range += int(n[1])

    u.h_kill.append(reach)


@item("枯萎珠宝")
def blighting_jewel(sim, u, it, n):
    # n = (magic resist removed, floor, mana given at the floor, seconds between triggers of skill damage per enemy)
    ready = {}

    def wither(sim, u, t, dealt, kind, attack, skill, crit):
        if kind != MAGIC:
            return
        if skill:
            if sim.now < ready.get(t.uid, 0.0):
                return
            ready[t.uid] = sim.now + n[3]
        if t.mr > n[1]:
            sim.add(t, "mr", -min(n[0], t.mr - n[1]))
        else:
            sim.gain_mana(u, n[2])

    u.h_deal.append(wither)


@item("探索者的护臂")
def seekers_armguard(sim, u, it, n):
    # n = (armor, magic resist and 法术加成 per takedown,)
    def grow(sim, u, victim):
        for stat in ("armor", "mr", "ap"):
            sim.add(u, stat, n[0])

    u.h_takedown.append(grow)


@item("光盾徽章", note="the carrier itself can be the lowest-health ally that is shielded")
def lightshield_crest(sim, u, it, n):
    # n = (seconds, % of armor + magic resist, shield seconds)
    def protect(ally):
        sim.shield(u, ally, (u.armor + u.mr) * n[1] / 100.0, n[2])

    def fall(sim, dead, killer):
        if dead is u:
            for ally in list(sim.allies(u)):
                protect(ally)

    sim.every(n[0], lambda: protect(min(sim.allies(u), key=lambda a: (a.hp / a.max_hp, a.uid))), owner=u)
    sim.team_death[u.team].append(fall)


@item("巫妖之祸", note=ONE_VALUE)
def lich_bane(sim, u, it, n):
    # n = (magic damage of the first attack after a cast,)
    armed = False

    def arm(sim, u):
        nonlocal armed
        armed = True

    def strike(sim, u, t):
        nonlocal armed
        if armed:
            armed = False
            sim.damage(u, t, n[0], MAGIC)

    u.h_cast.append(arm)
    u.h_attack.append(strike)


@item("纳沃利烁刃")
def navori_flickerblade(sim, u, it, n):
    # n = (attack speed % per attack, attacks per bonus, 物理加成 %, 法术加成 %)
    def quicken(sim, u, t):
        sim.add(u, "as_pct", n[0])
        if u.attack_count % n[1] == 0:
            sim.add(u, "ad_pct", n[2])
            sim.add(u, "ap", n[3])

    u.h_attack.append(quicken)


@item("斯塔缇克电刃", note="the enemies hit are the attack target and the ones nearest to it")
def statikk_shiv(sim, u, it, n):
    # n = (every n-th attack, enemies hit, flat damage, % of bonus 法术加成)
    def zap(sim, u, t):
        if u.attack_count % n[0] == 0:
            amount = n[2] + (u.ap - BASE_AP) * n[3] / 100.0
            chain = ([t] if t.alive else []) + sim.nearest(t, sim.enemies(u), int(n[1]))
            for e in chain[: int(n[1])]:
                sim.damage(u, e, amount, MAGIC)

    u.h_attack.append(zap)


@item(
    "顽强不屈",
    note="twice a second the carrier's current target is pulled next to it if it is farther away; "
    "the movement speed penalty has no number in the text and is not applied",
)
def the_indomitable(sim, u, it, n):
    # n = (max-health %, unique tag)
    sim.add(u, "hp_pct", n[0])
    u.cc_immune_until = float("inf")

    def drag():
        t = u.target
        if t is not None and t.alive and t.team != u.team and sim.dist(u, t) > 1:
            sim.pull(t, u.hex)

    sim.every(0.5, drag, owner=u)


@item("巨型九头蛇", note='"4%物理加成" is read as 4% of the carrier\'s attack damage')
def titanic_hydra(sim, u, it, n):
    # n = (max-health %, attack-damage %)
    def cleave(sim, u, t):
        amount = u.max_hp * n[0] / 100.0 + u.ad * n[1] / 100.0
        for e in sim.enemies_within(u, 1, center=t.hex):
            sim.damage(u, e, amount, PHYS)

    u.h_attack.append(cleave)


def _aegis_period(u, n, other):
    """Seconds between pulses of 黎明圣盾 / 黄昏圣盾: the short one when the carrier has both."""
    return n[4] if any(i.name == other for i in u.items) else n[0]


def _steal(sim, u, stat, amount, radius):
    """Move up to ``amount`` of a resistance from every enemy in reach to the carrier; return those enemies."""
    foes = sim.enemies_within(u, radius)
    for e in foes:
        taken = min(amount, max(0.0, getattr(e, stat)))
        sim.add(e, stat, -taken)
        sim.add(u, stat, taken)
    return foes


@item("黎明圣盾", note=ONE_VALUE + "; the heal happens on every pulse, an enemy cannot be taken below 0 armor")
def aegis_of_dawn(sim, u, it, n):
    # n = (seconds, radius, armor taken per enemy, heal as % of armor, seconds when 黄昏圣盾 is carried too)
    def pulse():
        _steal(sim, u, "armor", n[2], int(n[1]))
        sim.heal(u, u, u.armor * n[3] / 100.0)

    sim.every(_aegis_period(u, n, "黄昏圣盾"), pulse, owner=u)


@item("黄昏圣盾", note=ONE_VALUE + "; the damage goes to the enemies in reach, an enemy cannot be taken below 0 magic resist")
def aegis_of_dusk(sim, u, it, n):
    # n = (seconds, radius, magic resist taken per enemy, damage as % of magic resist, seconds when 黎明圣盾 is carried too)
    def pulse():
        for e in _steal(sim, u, "mr", n[2], int(n[1])):
            sim.damage(u, e, u.mr * n[3] / 100.0, MAGIC)

    sim.every(_aegis_period(u, n, "黎明圣盾"), pulse, owner=u)


@item("虚空护手", note="the store is a counter (the carrier gives up no health) that grows once a second, measured on max health at death")
def void_gauntlet(sim, u, it, n):
    # n = (max-health % stored at the start, % stored per second, radius)
    start = sim.now

    def release(sim, dead, killer):
        if dead is u:
            stored = u.max_hp * (n[0] + n[1] * int(sim.now - start)) / 100.0
            foes = sim.enemies_within(u, int(n[2]))
            for e in foes:
                sim.damage(u, e, stored / len(foes), MAGIC)

    sim.team_death[u.team].append(release)


@item("帽子饮品", note="the hats are a per-unit counter kept between rounds; the hats lost on death are rounded down")
def cappa_juice(sim, u, it, n):
    # n = (物理加成 and 法术加成 % per hat, % of the hats lost on death, the hat count printed in the text)
    def wear(hats):
        sim.add(u, "ad_pct", hats * n[0])
        sim.add(u, "ap", hats * n[0])

    def takedown(sim, u, victim):
        sim.bump_flag(u, HATS, 1)
        wear(1)

    def fall(sim, dead, killer):
        lost = int(flag(u, HATS) * n[1] / 100.0) if dead is u else 0
        if lost:
            sim.bump_flag(u, HATS, -lost)

    wear(flag(u, HATS))
    u.h_takedown.append(takedown)
    sim.team_death[u.team].append(fall)


@item("恶火小斧")
def hellfire_hatchet(sim, u, it, n):
    # n = (max-health % as damage, missing-health % per step, attack speed % per step)
    bonus = 0.0

    def rage(sim, u, *_):
        nonlocal bonus
        missing = min(100.0, max(0.0, (1.0 - u.hp / u.max_hp) * 100.0))
        want = int(missing / n[1]) * n[2]
        if want != bonus:
            sim.add(u, "as_pct", want - bonus)
            bonus = want

    u.h_attack.append(lambda sim, u, t: sim.damage(u, t, u.max_hp * n[0] / 100.0, PHYS))
    u.h_hurt.append(rage)
    u.h_heal.append(rage)


@item("永恒契约", note="the bond is made as the fight starts, with the highest max-health ally other than the carrier; its shields do not expire")
def eternal_pact(sim, u, it, n):
    # n = (once per fight, mana regen if the ally falls, 法术加成 % if it falls, mana per ally cast, seconds, shield as % of 法术加成)
    def bind():
        pool = [a for a in sim.allies(u, include_self=False) if not a.summoned]
        if not u.alive or not pool:
            return
        ally = max(pool, key=lambda a: (a.max_hp, -a.uid))

        def fall(sim, dead, killer):
            if dead is ally and u.alive:
                sim.add(u, "mana_regen", n[1])
                sim.add(u, "ap", n[2])

        ally.h_cast.append(lambda sim, a: sim.gain_mana(u, n[3]))
        sim.every(n[4], lambda: sim.shield(u, ally, u.ap * n[5] / 100.0), owner=u)
        sim.team_death[u.team].append(fall)

    sim.after(0.0, bind)  # once every unit's items and passives have set its health
