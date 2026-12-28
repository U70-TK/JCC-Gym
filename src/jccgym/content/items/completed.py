"""Completed items (成型装备) and, through ``ItemDef.base_item``, their radiant versions.

Each function receives ``n``, the numbers of the carried item's own description, so the radiant
version runs the same code with its own values. The stat line of an item (``+35物理加成`` ...)
is applied by the engine before these functions run. A radiant item whose text lays its numbers
out differently from its base item is registered under its own name.
"""

from jccgym.content.registry import item, no_effect
from jccgym.sim.unit import MAGIC

REST_OF_FIGHT = 9999.0  # "持续至战斗结束"; the horizon the engine uses for shields without a duration
REFRESH = 0.5  # seconds between re-evaluations of auras and of bonuses that follow another value
AURA_HOLD = REFRESH + 0.05  # an aura debuff outlives one refresh, so it has no gaps while in range
BRIEF = 1.0  # assumed: 夜之锋刃 only says "短暂" (briefly)
DECAY_STEPS = 8  # a decaying shield loses its value in this many equal steps
BASE_AP = 100.0  # Unit.ap before any bonus; a unit's own value is not a "source"
SPATULAS = ("金铲铲", "金锅锅")

no_effect("item", "components only add their stat line", "暴风之剑", "反曲之弓", "无用大棒", "女神之泪", "锁子甲", "负极斗篷", "巨人腰带", "拳套")
no_effect("item", "no combat effect; crafting material", "金铲铲", "金锅锅")


# ---------------------------------------------------------------------------------- helpers
def _at_start(sim, fn) -> None:
    """Run ``fn()`` when the fight starts: after every item, trait and passive has been set up."""
    sim.after(0.0, fn)


def _aura(sim, u, radius, apply) -> None:
    """Keep ``apply(enemy, seconds)`` on the enemies within ``radius`` hexes while ``u`` lives."""

    def tick():
        for e in sim.enemies_within(u, radius):
            apply(e, AURA_HOLD)

    sim.every(REFRESH, tick, owner=u, first=0.0)


def _on_hp_change(u, refresh) -> None:
    """Call ``refresh()`` whenever damage or healing moves the unit's health."""
    u.h_hurt.append(lambda sim, u, src, dealt, kind, attack, skill: refresh())
    u.h_heal.append(lambda sim, u, src, healed, overheal: refresh())


def _from_all_sources(sim, u, stat, pct, base) -> None:
    """从所有来源中获得 pct% 额外 <stat>: a bonus worth ``pct`` percent of what the unit gained elsewhere.

    The engine has no multiplier on stat gains, so the bonus follows the stat with a short delay.
    Copies add their percentages. ``base`` is the value of a unit without any bonus.
    """
    key = "all_sources_" + stat
    st = u.state.get(key)
    if st is not None:
        st[0] += pct
        return
    st = u.state[key] = [pct, 0.0]  # [percent, bonus currently granted]

    def refresh():
        want = max(0.0, getattr(u, stat) - st[1] - base) * st[0] / 100.0
        if abs(want - st[1]) > 1e-6:
            sim.add(u, stat, want - st[1])
            st[1] = want

    sim.every(REFRESH, refresh, owner=u, first=0.0)


def _decaying_shield(sim, u, amount, seconds) -> None:
    """A shield that loses its value linearly over ``seconds`` (and is gone at the end)."""

    def tag(sim, u):  # nothing happens when it breaks; the tag finds this shield among the unit's shields
        pass

    given = sim.shield(u, u, amount, seconds, on_break=tag)
    entry = next((s for s in u.shields if s[2] is tag), None)
    if entry is None:
        return
    part = given / DECAY_STEPS

    def decay():
        entry[0] = max(0.0, entry[0] - part)

    sim.every(seconds / DECAY_STEPS, decay, owner=u, times=DECAY_STEPS)


# ---------------------------------------------------------------------------------- 暴风之剑
@item("无尽之刃", "珠光护手")
def ability_crit(sim, u, it, n):
    # the crit damage of further sources (n[0]) is SimConfig.ability_crit_extra
    u.ability_crit += 1


@item("海克斯科技枪刃")
def gunblade(sim, u, it, n):
    def share(sim, u, t, dealt, kind, attack, skill, crit):
        pool = sim.allies(u, include_self=False)
        if pool:
            ally = min(pool, key=lambda a: (a.hp / a.max_hp, a.uid))
            sim.heal(u, ally, dealt * n[0] / 100.0)

    u.h_deal.append(share)


@item("朔极之矛")
def shojin(sim, u, it, n):
    u.h_attack.append(lambda sim, u, t: sim.gain_mana(u, n[0]))


def _edge_of_night(sim, u, health_pct, heal_pct) -> None:
    def save(sim, u):
        sim.untargetable(u, BRIEF)
        sim.cleanse(u)
        sim.heal(u, u, u.missing_hp * heal_pct / 100.0)

    sim.at_hp_below(u, health_pct / 100.0, save)


@item("夜之锋刃", note=f'"短暂" is taken as {BRIEF:g} s of untargetability (the text gives no number); triggers once per fight')
def edge_of_night(sim, u, it, n):
    # n = (health %, % of missing health healed)
    _edge_of_night(sim, u, n[0], n[1])


@item("光明版夜之锋刃", note=f'"短暂" is taken as {BRIEF:g} s of untargetability (the text gives no number); triggers once per fight')
def radiant_edge_of_night(sim, u, it, n):
    # n = (health %,); "治疗所有已损失生命值"
    _edge_of_night(sim, u, n[0], 100.0)


@item("汲取剑", note="the shield has no stated duration and lasts until it is broken")
def bloodthirster(sim, u, it, n):
    # n = (times per fight, health %, shield % of max health, omnivamp %)
    def trigger(sim, u):
        sim.shield(u, u, u.max_hp * n[2] / 100.0)
        sim.add(u, "omnivamp", n[3])

    sim.at_hp_below(u, n[1] / 100.0, trigger)


@item("斯特拉克的挑战护手", note=f'"快速衰减" is a linear decay to zero over the stated seconds, in {DECAY_STEPS} steps; triggers once per fight')
def steraks_gage(sim, u, it, n):
    # n = (health %, shield % of max health, decay seconds)
    sim.at_hp_below(u, n[0] / 100.0, lambda sim, u: _decaying_shield(sim, u, u.max_hp * n[1] / 100.0, n[2]))


@item("锐利之刃", note="the bonus follows the unit's 物理加成 from every other source with up to 0.5 s delay; copies add their percentages")
def deathblade(sim, u, it, n):
    # n = (extra %, the tooltip's running total)
    _from_all_sources(sim, u, "ad_pct", n[0], 0.0)


@item("巨人捕手")
def giant_slayer(sim, u, it, n):
    def against_tanks(sim, u, t, amount, kind, attack, skill):
        if t.role != "tank":
            return amount
        # 伤害增幅 adds to the unit's own; the engine has already applied that one
        have = 100.0 + u.amp - (u.weak_pct if u.weak_until > sim.now else 0.0)
        return amount * (1.0 + n[0] / have) if have > 0 else amount

    u.h_out.append(against_tanks)


# ---------------------------------------------------------------------------------- 反曲之弓
@item("红霸符", "莫雷洛秘典")
def burn_on_damage(sim, u, it, n):
    # n = (duration, burn %, wound %)
    def apply(sim, u, t, dealt, kind, attack, skill, crit):
        if attack or skill:
            sim.burn(u, t, n[1], n[0])
            sim.wound(t, n[2], n[0])

    u.h_deal.append(apply)


@item("鬼索的狂暴之刃")
def guinsoo(sim, u, it, n):
    sim.every(1.0, lambda: sim.add(u, "as_pct", n[0]), owner=u)


@item("虚空之杖")
def void_staff(sim, u, it, n):
    # n = (seconds, magic resist shred %)
    u.h_deal.append(lambda sim, u, t, dealt, kind, attack, skill, crit: sim.shred(t, n[1], n[0]) if attack or skill else None)


@item("光明版虚空之杖")
def radiant_void_staff(sim, u, it, n):
    # n = (magic resist shred %,); "持续至战斗环节结束"
    u.h_deal.append(lambda sim, u, t, dealt, kind, attack, skill, crit: sim.shred(t, n[0], REST_OF_FIGHT) if attack or skill else None)


@item("最后的轻语")
def last_whisper(sim, u, it, n):
    # n = (seconds, armor sunder %)
    u.h_deal.append(lambda sim, u, t, dealt, kind, attack, skill, crit: sim.sunder(t, n[1], n[0]) if attack or skill else None)


@item("光明版最后的轻语")
def radiant_last_whisper(sim, u, it, n):
    # n = (armor sunder %,); "持续到战斗环节结束"
    u.h_deal.append(lambda sim, u, t, dealt, kind, attack, skill, crit: sim.sunder(t, n[0], REST_OF_FIGHT) if attack or skill else None)


def _titans(sim, u, ad, ap, cap, hp_pct) -> None:
    stacks = [0]

    def stack():
        if stacks[0] >= cap or u.hp <= 0:
            return
        stacks[0] += 1
        sim.add(u, "ad_pct", ad)
        sim.add(u, "ap", ap)
        if stacks[0] >= cap:
            sim.add(u, "hp_pct", hp_pct)
            u.cc_immune_until = max(u.cc_immune_until, sim.now + REST_OF_FIGHT)

    u.h_attack.append(lambda sim, u, t: stack())
    u.h_hurt.append(lambda sim, u, src, dealt, kind, attack, skill: stack())


@item("泰坦的坚决", note="every instance of damage taken counts as a stack, burn ticks included")
def titans_resolve(sim, u, it, n):
    # n = (attack damage % and ability power per stack, stacks, max-health % when full)
    _titans(sim, u, n[0], n[0], n[1], n[2])


@item("光明版泰坦的坚决", note="every instance of damage taken counts as a stack, burn ticks included")
def radiant_titans_resolve(sim, u, it, n):
    # n = (attack damage % per stack, ability power per stack, stacks, max-health % when full)
    _titans(sim, u, n[0], n[1], n[2], n[3])


@item("海妖之怒")
def krakens_fury(sim, u, it, n):
    # n = (attack damage % per attack, attacks that stack, attacks needed, attack speed %)
    attacks = [0]

    def on_attack(sim, u, t):
        attacks[0] += 1
        if attacks[0] <= n[1]:
            sim.add(u, "ad_pct", n[0])
        if attacks[0] == n[2]:
            sim.add(u, "as_pct", n[3])

    u.h_attack.append(on_attack)


@item("纳什之牙", note="a critical attack gives the second amount on top of the first")
def nashors_tooth(sim, u, it, n):
    # n = (mana per attack, further mana when the attack crits)
    crit_on = [0]  # attack_count of the last attack that crit

    def see_crit(sim, u, t, dealt, kind, attack, skill, crit):
        if attack and crit:
            crit_on[0] = u.attack_count

    def on_attack(sim, u, t):
        sim.gain_mana(u, n[0] + (n[1] if crit_on[0] == u.attack_count else 0.0))

    u.h_deal.append(see_crit)
    u.h_attack.append(on_attack)


# ---------------------------------------------------------------------------------- 无用大棒
@item("班克斯的魔法帽", note="the bonus follows the unit's 法术加成 from every other source (not its own base 100) with up to 0.5 s delay; copies add their percentages")
def deathcap(sim, u, it, n):
    # n = (extra %, the tooltip's running total)
    _from_all_sources(sim, u, "ap", n[0], BASE_AP)


@item("大天使之杖")
def archangels_staff(sim, u, it, n):
    # n = (seconds, ability power)
    sim.every(n[0], lambda: sim.add(u, "ap", n[1]), owner=u)


@item("冕卫")
def crownguard(sim, u, it, n):
    # n = (shield seconds, shield % of max health, healing and shielding %)
    sim.add(u, "heal_amp", n[2])
    sim.add(u, "shield_amp", n[2])
    _at_start(sim, lambda: sim.shield(u, u, u.max_hp * n[1] / 100.0, n[0]))


@item("离子火花", note="the aura is refreshed twice a second; only enemies inside the aura are zapped when they cast")
def ionic_spark(sim, u, it, n):
    # n = (hexes, magic resist shred %, damage as % of the caster's maximum mana)
    _aura(sim, u, n[0], lambda e, seconds: sim.shred(e, n[1], seconds))

    def zap(sim, caster):
        if u.alive and sim.dist(u, caster) <= n[0]:
            sim.damage(u, caster, caster.max_mana * n[2] / 100.0, MAGIC)

    sim.team_cast[1 - u.team].append(zap)


# ---------------------------------------------------------------------------------- 女神之泪
@item("蓝霸符")
def blue_buff(sim, u, it, n):
    _at_start(sim, lambda: sim.gain_mana(u, n[0]))


@item("圣盾使的誓约", note="the shield has no stated duration and lasts until it is broken; the health trigger fires once per fight")
def protectors_vow(sim, u, it, n):
    # n = (mana at the start, health %, mana, shield % of max health)
    _at_start(sim, lambda: sim.gain_mana(u, n[0]))

    def trigger(sim, u):
        sim.gain_mana(u, n[2])
        sim.shield(u, u, u.max_hp * n[3] / 100.0)

    sim.at_hp_below(u, n[1] / 100.0, trigger)


@item("适应性头盔")
def adaptive_helm(sim, u, it, n):
    # n = (extra mana %, armor and magic resist, attack damage % and ability power)
    sim.add(u, "mana_mult", n[0] / 100.0)
    if u.role in ("tank", "fighter"):
        sim.add(u, "armor", n[1])
        sim.add(u, "mr", n[1])
    else:
        sim.add(u, "ad_pct", n[2])
        sim.add(u, "ap", n[2])


@item("振奋盔甲")
def redemption(sim, u, it, n):
    sim.every(1.0, lambda: sim.heal(u, u, u.missing_hp * n[0] / 100.0), owner=u)


# ---------------------------------------------------------------------------------- 锁子甲
@item("棘刺背心")
def bramble(sim, u, it, n):
    # n = (max-health %, attack damage reduction %, magic damage, cooldown seconds)
    sim.add(u, "hp_pct", n[0])
    u.h_in.append(lambda sim, u, src, amount, kind, attack, skill: amount * (1.0 - n[1] / 100.0) if attack else amount)

    def thorns(sim, u, src, dealt, kind, attack, skill):
        if attack and sim.now >= u.state.get("bramble_ready", 0.0):
            u.state["bramble_ready"] = sim.now + n[3]
            for e in sim.enemies_within(u, 1):
                sim.damage(u, e, n[2], MAGIC)

    u.h_hurt.append(thorns)


@item("石像鬼石板甲", note="the bonus is refreshed twice a second rather than on every target change")
def gargoyle(sim, u, it, n):
    def refresh():
        watching = sum(1 for e in sim.enemies(u) if e.target is u)
        delta = watching - u.state.get("gargoyle", 0)
        if delta:
            u.state["gargoyle"] = watching
            sim.add(u, "armor", delta * n[0])
            sim.add(u, "mr", delta * n[1])

    sim.every(REFRESH, refresh, owner=u)


@item("日炎斗篷", note='"一名敌人" is the nearest enemy in range that is not burning yet, else the nearest')
def sunfire_cape(sim, u, it, n):
    # n = (max-health %, period, hexes, duration, burn %, wound %)
    sim.add(u, "hp_pct", n[0])

    def scorch():
        pool = sim.enemies_within(u, n[2])
        if pool:
            e = min(pool, key=lambda e: (e.burn_until > sim.now, sim.dist(u, e), e.uid))
            sim.burn(u, e, n[4], n[3])
            sim.wound(e, n[5], n[3])

    sim.every(n[1], scorch, owner=u)


@item("坚定之心")
def steadfast_heart(sim, u, it, n):
    # n = (damage reduction %, health %, damage reduction % above that health)
    given = [0.0]

    def refresh():
        want = n[2] if u.hp_frac * 100.0 > n[1] else n[0]
        if want != given[0]:
            sim.add(u, "dr", want - given[0])
            given[0] = want

    refresh()
    _on_hp_change(u, refresh)


# ---------------------------------------------------------------------------------- 负极斗篷
@item("巨龙之爪")
def dragons_claw(sim, u, it, n):
    # n = (max-health %, period, heal % of max health)
    sim.add(u, "hp_pct", n[0])
    sim.every(n[1], lambda: sim.heal(u, u, u.max_hp * n[2] / 100.0), owner=u)


@item("薄暮法袍", note="the aura is refreshed twice a second")
def evenshroud(sim, u, it, n):
    # n = (hexes, armor sunder %, seconds, armor and magic resist)
    _aura(sim, u, n[0], lambda e, seconds: sim.sunder(e, n[1], seconds))
    sim.buff(u, "armor", n[3], n[2])
    sim.buff(u, "mr", n[3], n[2])


@item("水银")
def quicksilver(sim, u, it, n):
    # n = (seconds of crowd-control immunity, attack speed % per second)
    u.cc_immune_until = max(u.cc_immune_until, sim.now + n[0])
    sim.every(1.0, lambda: sim.add(u, "as_pct", n[1]), owner=u)


# ---------------------------------------------------------------------------------- 巨人腰带, 拳套
@item("狂徒铠甲")
def warmog(sim, u, it, n):
    sim.add(u, "hp_pct", n[0])


@item("正义之手")
def hand_of_justice(sim, u, it, n):
    # n = (effects, attack damage %, ability power, omnivamp %, health % above, health % below)
    sim.add(u, "ad_pct", n[1])
    sim.add(u, "ap", n[2])
    sim.add(u, "omnivamp", n[3])
    doubled = [False, False]  # [attack damage and ability power, omnivamp]

    def refresh():
        health = u.hp_frac * 100.0
        high, low = health > n[4], health < n[5]
        if high != doubled[0]:
            doubled[0] = high
            sim.add(u, "ad_pct", n[1] if high else -n[1])
            sim.add(u, "ap", n[2] if high else -n[2])
        if low != doubled[1]:
            doubled[1] = low
            sim.add(u, "omnivamp", n[3] if low else -n[3])

    refresh()
    _on_hp_change(u, refresh)


@item("强袭者的链枷", note="every stack runs its own timer; a crit at the cap replaces the oldest stack")
def strikers_flail(sim, u, it, n):
    # n = (seconds, damage amp %, stacks)
    stacks: list[float] = []  # expiry times, oldest first

    def expire():
        while stacks and stacks[0] <= sim.now + 1e-9:
            stacks.pop(0)
            sim.add(u, "amp", -n[1])

    def on_crit(sim, u, t, dealt, kind, attack, skill, crit):
        if not crit:
            return
        if len(stacks) >= n[2]:
            stacks.pop(0)
        else:
            sim.add(u, "amp", n[1])
        stacks.append(sim.now + n[0])
        sim.after(n[0], expire)

    u.h_deal.append(on_crit)


@item("秘法手套", note="rolled when the fight starts, uniformly and without repeats, from the items craftable out of two components (their radiant versions for the radiant glove); the rolled items act but are not added to u.items; the 3-slot rule belongs to the game loop")
def thiefs_gloves(sim, u, it, n):
    # n = (items, slots used)
    gd, reg = sim.gd, sim.reg
    own = it.base_item or it.name
    pool = [i for i in gd.items_of("completed") if i.recipe and not set(i.recipe) & set(SPATULAS) and i.name != own]
    if it.category == "radiant":
        bases = {i.name for i in pool}
        pool = [i for i in gd.items_of("radiant") if i.base_item in bases]
    rolled = sim.rng.sample(pool, min(int(n[0]), len(pool)))
    u.state.setdefault("glove_items", []).extend(i.name for i in rolled)
    for extra in rolled:
        for stat, amount in extra.stats.items():
            sim.add(u, stat, amount)
        fn = reg.items.get(extra.name) or (reg.items.get(extra.base_item) if extra.base_item else None)
        if fn is not None:
            fn(sim, u, extra, extra.desc_nums())


# ---------------------------------------------------------------------------------- 冠冕
# The +1 team size of the three crowns is a rule of the game loop; only the gold is a fight effect.
@item("金铲铲冠冕", note="+1 team size is left to the game loop; the gold is rolled when the last enemy falls (a timeout is not a win)")
def spatula_crown(sim, u, it, n):
    # n = (team size, chance %, gold)
    done = [False]

    def enemy_fell(sim, dead, killer):
        if done[0] or sim.alive[1 - u.team] or not sim.alive[u.team]:
            return
        done[0] = True
        if sim.rng.random() * 100.0 < n[1]:
            sim.give_gold(u.team, int(n[2]))

    sim.team_death[1 - u.team].append(enemy_fell)


@item("金锅锅冠冕", note="+1 team size is left to the game loop")
def pan_crown(sim, u, it, n):
    # n = (team size, chance %, gold)
    def fell(sim, dead, killer):
        if dead is u and sim.rng.random() * 100.0 < n[1]:
            sim.give_gold(u.team, int(n[2]))

    sim.team_death[u.team].append(fell)


@item("金锅铲冠冕", note="+1 team size is left to the game loop; the gold is rolled once the fight has lasted the stated seconds, whether or not the carrier still lives")
def pan_spatula_crown(sim, u, it, n):
    # n = (team size, seconds, chance %, gold)
    def roll():
        if sim.rng.random() * 100.0 < n[2]:
            sim.give_gold(u.team, int(n[3]))

    sim.after(n[1], roll)
