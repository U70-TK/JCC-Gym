"""Origin traits (羁绊) shared by several champions.

Progress that outlives a fight (热度, 珠光贵气, 高分 ...) is written with ``sim.bump_ctx`` from an
end-of-fight hook; the game loop keeps the counters and pays the rewards
(:mod:`jccgym.game.trait_meta`).
"""

import re

from jccgym.content.common import strongest
from jccgym.content.registry import no_effect, on_mark, trait, trait_counter
from jccgym.data.text import nums
from jccgym.sim import hexgrid as hg
from jccgym.sim.unit import MAGIC, TRUE

DIST = hg.DIST


def _distinct(units):
    """One unit per champion name, the highest star first."""
    best = {}
    for u in units:
        if u.name not in best or u.star > best[u.name].star:
            best[u.name] = u
    return list(best.values())


# ----------------------------------------------------------------------------------------------
@trait("大触打击乐", note="per-decibel values are the TFT Set 19 table (JCC shows 0% placeholders); default mix splits the decibels evenly over health, attack damage and ability power")
def illbeats(sim, tc):
    table = sim.gd.tables.get("illbeats")
    if not table:
        return
    t = tc.tdef
    budget = int(t.tier_nums(tc.tier)[0])
    boost = 1.0 + (t.tier_nums(2)[1] / 100.0 if tc.tier >= 2 else 0.0)
    share = nums(t.desc)[0] / 100.0  # what the rest of the team gets
    cap = len(table["per_db"]["hp"])
    mix = dict(tc.ctx.get("混音") or {})
    if not mix:
        mix = {"hp": budget - 2 * (budget // 3), "ad": budget // 3, "ap": budget // 3, "gold": 0}
    left = budget
    value = {}
    for key in ("hp", "ad", "ap", "gold"):
        db = max(0, min(int(mix.get(key, 0)), cap, left))
        left -= db
        value[key] = table["per_db"][key][db - 1] * boost if db else 0.0
    for u in tc.units:
        f = 1.0 if u in tc.members else share
        sim.add(u, "hp_pct", value["hp"] * f)
        sim.add(u, "ad_pct", value["ad"] * f)
        sim.add(u, "ap", value["ap"] * f)
        if value["gold"]:
            chance = value["gold"] * f / 100.0
            gold = table["gold_by_stage"][max(0, min(len(table["gold_by_stage"]) - 1, sim.specs[tc.team].stage - 1))]
            u.h_kill.append(lambda sim, u, victim, chance=chance, gold=gold: sim.give_gold(u.team, gold) if sim.rng.random() < chance else None)


# ----------------------------------------------------------------------------------------------
@on_mark("沉醉")
def _drunk(sim, src, tgt, duration):
    st = sim.scratch[1 - tgt.team].get("古典乐")
    if st is None:
        return
    now = sim.now
    until = tgt.marks["沉醉"]
    added = until - max(st["until"].get(tgt.uid, now), now)
    st["until"][tgt.uid] = until
    if added > 0:
        sim.count(1 - tgt.team, "沉醉秒", added)
        st["seconds"] += added
        steps = int(st["seconds"] // st["per"]) - st["given"]
        if steps > 0:
            st["given"] += steps
            for m in st["members"]:
                if m.alive:
                    sim.add(m, "amp", steps * st["gain"])
    if st["weak"]:
        sim.weaken(tgt, st["weak"], duration)


@trait("古典乐", note="higher tiers keep the lower tiers' 沉醉 effects; 沉醉 seconds are counted when applied, not as they elapse")
def classical(sim, tc):
    t = tc.tdef
    per, gain = nums(t.desc)[:2]
    for u in tc.members:
        sim.add(u, "amp", tc.n[0])
    sim.scratch[tc.team]["古典乐"] = {
        "until": {}, "seconds": 0.0, "given": 0, "per": per, "gain": gain,
        "members": tc.members, "weak": t.tier_nums(0)[1],
    }  # fmt: skip
    rose = t.tier_nums(1)[2] if tc.tier >= 1 else 0.0
    recruit = t.tier_nums(2)[1] if tc.tier >= 2 else 0.0
    if not (rose or recruit):
        return

    def fallen(sim, dead, killer):
        if not dead.marked("沉醉", sim.now):
            return
        pool = [m for m in tc.members if m.alive]
        if rose and pool:
            m = min(pool, key=lambda a: (a.hp / a.max_hp, a.uid))
            sim.heal(None, m, m.max_hp * rose / 100.0)
        if recruit and not dead.summoned and sim.rng.random() * 100.0 < recruit:
            sim.give_unit(tc.team, dead.key, 1)

    sim.team_death[1 - tc.team].append(fallen)


no_effect("trait", "the upgrade is part of the skills of 贾克斯 and 蔚, which test trait_active", "电子舞曲")


@trait("国风")
def gufeng(sim, tc):
    t = tc.tdef
    level = sim.specs[tc.team].level
    a = t.tier_nums(0)  # (% attack damage and ability power per level, armor and magic resist per level)
    hp = t.tier_nums(1)[0] if tc.tier >= 1 else 0.0
    for u in tc.members:
        sim.add(u, "ad_pct", a[0] * level)
        sim.add(u, "ap", a[0] * level)
        sim.add(u, "armor", a[1] * level)
        sim.add(u, "mr", a[1] * level)
        if hp:
            sim.add(u, "hp_pct", hp * level)


_HEARTSTEEL = {
    "瑟提": ("hp",), "凯隐": ("ad_pct",), "伊泽瑞尔": ("crit",), "奎桑提": ("armor", "mr"), "拉露恩": ("ap",),
    "永恩": ("omnivamp",), "厄斐琉斯": ("as_pct",), "纹章": ("dr",), "娑娜": ("heal_amp", "shield_amp"),
}  # fmt: skip


@trait("心之钢")
def heartsteel(sim, tc):
    t = tc.tdef
    amounts = {name: float(v) for name, v in re.findall(r"([^\s：|]+)：(\d+(?:\.\d+)?)", t.desc) if name in _HEARTSTEEL}
    extra = t.tier_nums(3)[0] / 100.0 if tc.tier >= 3 else 0.0
    for m in _distinct(tc.members):
        key = m.name if m.name in amounts else "纹章"
        for u in tc.units:
            mult = 1.0 + extra if (extra and u in tc.members) else 1.0
            for stat in _HEARTSTEEL[key]:
                sim.add(u, stat, amounts[key] * mult)


@trait("高能流行")
def hyperpop(sim, tc):
    d = nums(tc.tdef.desc)  # (heat per member at 1/2/3/4 stars, heat per takedown, ...)
    mult = tc.n[2] if len(tc.n) > 2 else 1.0
    state = {"takedowns": 0.0}

    def takedown(sim, u, victim):
        state["takedowns"] += d[4]

    for u in tc.members:
        sim.add(u, "hp", tc.n[0])
        sim.add(u, "as_pct", tc.n[1])
        u.h_takedown.append(takedown)

    def end(sim):
        if sim.pvp:
            heat = state["takedowns"] + sum(d[min(u.star, 4) - 1] for u in _distinct(tc.members))
            sim.bump_ctx(tc.team, "热度", heat * mult)

    sim.on_end.append(end)


@trait("爵士乐")
def jazz(sim, tc):
    t = tc.tdef
    base = t.tier_nums(min(tc.tier, 1))  # (% health, % damage amp) per active non-unique trait
    extra = t.tier_nums(2)[0] / 100.0 if tc.tier >= 2 else 0.0
    active = sum(1 for name, tier in sim.trait_tier[tc.team].items() if tier >= 0 and not sim.gd.trait(name).unique)
    for u in tc.units:
        mult = active * (1.0 + extra if (extra and u in tc.members) else 1.0)
        sim.add(u, "hp_pct", base[0] * mult)
        sim.add(u, "amp", base[1] * mult)


@trait_counter("K/DA")
def _kda_count(members):
    return sum(star for _name, star in members)  # K/DA counts total star levels, not champions


@trait("K/DA", note="each song is played at the start and again after 8 seconds, so the mana discount applies twice")
def kda(sim, tc):
    t = tc.tdef
    period = nums(t.desc)[0]
    boost = 1.0 + (t.tier_nums(3)[0] / 100.0 if tc.tier >= 3 else 0.0)

    def songs():
        for u in tc.members:
            if not u.alive:
                continue
            if u.max_mana > 0:
                u.max_mana *= 1.0 - t.tier_nums(0)[0] * boost / 100.0
            if tc.tier >= 1:
                a = t.tier_nums(1)  # (% max health shield, seconds)
                sim.shield(None, u, u.max_hp * a[0] * boost / 100.0, a[1])
            if tc.tier >= 2:
                a = t.tier_nums(2)  # (seconds, % attack speed)
                sim.decay_buff(u, "as_pct", a[1] * boost, a[0])
        if tc.tier >= 4:
            for e in list(sim.alive[1 - tc.team]):
                sim.stun(None, e, t.tier_nums(4)[0])
        if tc.tier >= 5:
            a = t.tier_nums(5)  # (seconds, % max health)
            ticks = int(a[0])
            for e in list(sim.alive[1 - tc.team]):
                sim.every(1.0, lambda e=e: sim.damage(None, e, e.max_hp * a[1] / 100.0 / ticks, MAGIC), owner=e, times=ticks)

    sim.after(0.0, songs)
    sim.after(period, songs)


@trait("海之歌", note="instruments do not block a hex; who is next to one is fixed at the start of the fight; unplaced instruments go where they touch the most 海之歌 units")
def beach(sim, tc):
    t = tc.tdef
    d = nums(t.desc)  # (seconds, % health restored, seconds)
    a = t.tier_nums(min(tc.tier, 1))  # (instruments, % attack speed, mana)
    count = int(a[0])
    spots = tc.ctx.get("海之歌乐器")
    if spots is None:
        own = {u.spec.hex: u for u in tc.units if u.spec is not None}
        score = lambda h: sum((10 if own[o] in tc.members else 1) for o in own if DIST[h][o] == 1)  # noqa: E731
        free = sorted((h for h in range(hg.OWN_HEXES) if h not in own), key=lambda h: (-score(h), h))
        spots = free[:count]
    hexes = [hg.to_combat(h, tc.team) for h in list(spots)[:count]]
    for u in tc.units:
        if not any(DIST[u.hex][h] <= 1 for h in hexes):
            continue
        member = u in tc.members
        sim.events[tc.team].setdefault("海之歌费用", set()).add(u.cost)  # read by 塔莉垭's unlock mission
        if member:
            sim.add(u, "as_pct", a[1])

        def tick(u=u, member=member):
            sim.heal(None, u, u.max_hp * d[1] / 100.0)
            if member:
                sim.gain_mana(u, a[2])

        sim.every(d[0], tick, owner=u)
    if tc.tier >= 2:
        b = t.tier_nums(2)  # (seconds, % health, mana)

        def breeze():
            for u in tc.members:
                if u.alive:
                    sim.heal(None, u, u.max_hp * b[1] / 100.0)
                    sim.gain_mana(u, b[2])

        sim.every(b[0], breeze)


@trait("五杀乐队", note="恶鬼 and 铁娘子 have no published stats: they use the bodies named in sim.assumed")
def pentakill(sim, tc):
    d = nums(tc.tdef.desc)  # (% health threshold, ...)
    for u in tc.members:
        sim.add(u, "ad_pct", tc.n[0])
        sim.add(u, "ap", tc.n[0])
    assumed = sim.cfg.assumed
    ghoul = assumed.get("pentakill_ghoul", {"unit": "召唤:雕纹魔像#2", "hp_mult": 1.0})
    maiden = assumed.get("pentakill_maiden", {"unit": "召唤:雕纹魔像#2", "hp_mult": 3.0})
    state = {"left": int(tc.n[1]), "maiden": len(tc.n) > 2}

    def summon(body, spot, bonus=0.0):
        cdef = sim.gd.champion(body["unit"])
        g = sim.spawn(tc.team, body["unit"], 1, spot, base_hp=cdef.hp[0] * body.get("hp_mult", 1.0))
        if bonus:
            sim.add(g, "ad_pct", bonus)
            sim.add(g, "ap", bonus)

    def reap(sim, e):
        if state["left"] > 0 and e.alive:
            state["left"] -= 1
            e.state["五杀终结"] = True
            sim.execute(None, e)

    def fallen(sim, dead, killer):
        if state["maiden"]:
            state["maiden"] = False
            summon(maiden, dead.hex, tc.n[2])
        elif dead.state.get("五杀终结"):
            summon(ghoul, dead.hex)

    for e in sim.alive[1 - tc.team]:
        sim.at_hp_below(e, d[0] / 100.0, reap)
    sim.team_death[1 - tc.team].append(fallen)


@trait("R&B", note="the share of 梅尔's damage moved to 芮尔 is the amount after 梅尔's own resistances and is not reduced again")
def rnb(sim, tc):
    t = tc.tdef
    cut = t.tier_nums(0)[0] / 100.0
    for u in tc.units:
        u.h_in.append(lambda sim, u, src, amount, kind, attack, skill: amount * (1.0 - cut) if skill else amount)
    if tc.tier < 1:
        return
    moved, healed = tc.n[0] / 100.0, tc.n[1] / 100.0
    mel = next((u for u in tc.units if u.name == "梅尔" and strongest(sim, u)), None)
    rell = next((u for u in tc.units if u.name == "芮尔" and strongest(sim, u)), None)
    if mel is None or rell is None:
        return

    def share(sim, u, src, amount, kind, attack, skill):
        if not rell.alive or amount <= 0:
            return amount
        sim.damage(None, rell, amount * moved, TRUE)
        return amount * (1.0 - moved)

    mel.h_in.append(share)
    mel.h_deal.append(lambda sim, u, tg, dealt, kind, attack, skill, crit: sim.heal(u, rell, dealt * healed) if rell.alive else None)


@trait("摇滚恶魔", note="地狱偶像's scaling with total star level is sim.assumed.idol_scale_per_star; at (5) his slam also hits the largest enemy group; at (7) each missile deals its share of the damage dealt since the last volley")
def rock_demon(sim, tc):
    t = tc.tdef
    stars = sum(u.star for u in _distinct(tc.members))
    scale = 1.0 + sim.cfg.assumed.get("idol_scale_per_star", 0.35) * stars
    cdef = sim.gd.champion("召唤:地狱偶像")
    front = [u for u in tc.units if u.alive]
    near = min(front, key=lambda u: (u.spec.hex // 7 if u.spec else 9, u.uid)).hex if front else hg.to_combat(3, tc.team)
    idol = sim.spawn(tc.team, "召唤:地狱偶像", 1, near, base_hp=cdef.hp[0] * scale, base_ad=cdef.ad[0] * scale)
    idol.state["idol_blast"] = tc.tier >= 2
    if tc.tier >= 1:
        heal = t.tier_nums(1)[0] / 100.0
        for u in tc.members:
            u.h_deal.append(lambda sim, u, tg, dealt, kind, attack, skill, crit: sim.heal(u, idol, dealt * heal) if idol.alive else None)
    if tc.tier >= 3:
        period, missiles, share = t.tier_nums(3)
        state = {"seen": 0.0}

        def volley():
            total = sum(u.damage_dealt for u in tc.members)
            fresh, state["seen"] = total - state["seen"], total
            for e in sim.nearest(idol, sim.targetable(sim.alive[1 - tc.team]), int(missiles)):
                sim.damage(idol, e, fresh * share / 100.0, MAGIC)

        sim.every(period, volley, owner=idol)


@trait("真实伤害")
def true_damage(sim, tc):
    t = tc.tdef
    a = t.tier_nums(0)  # (% true damage, bling per kill, bling per win, bling per B loss, per streak, % lost on a B win)
    b = t.tier_nums(1) if tc.tier >= 1 else None  # (% true damage, per kill, per win, player heal, xp)
    bonus = tc.n[0] / 100.0
    for u in tc.members:
        u.h_deal.append(
            lambda sim, u, tg, dealt, kind, attack, skill, crit: sim.damage(u, tg, dealt * bonus, TRUE) if (attack or skill) else None
        )

    def end(sim):
        if not sim.pvp:
            return
        team, ctx = tc.team, sim.ctx[tc.team]
        won, lost = sim.winner == team, sim.winner == 1 - team
        if ctx.get("真实伤害面", "A") == "A":
            if won:
                per_kill, flat = (b[1], b[2]) if b else (a[1], a[2])
                sim.bump_ctx(team, "珠光贵气", per_kill * sim.events[team].get("kills", 0) + flat)
        elif lost:
            sim.bump_ctx(team, "珠光贵气", a[3] + a[4] * ctx.get("B面连败", 0))
            sim.bump_ctx(team, "B面连败", 1)
        elif won:
            sim.bump_ctx(team, "珠光贵气", -ctx.get("珠光贵气", 0) * a[5] / 100.0)
            sim.bump_ctx(team, "B面连败", -ctx.get("B面连败", 0))
        if b:
            sim.reward(team, "player_heal", b[3])
            sim.reward(team, "xp", b[4])

    sim.on_end.append(end)


@trait("离子火花", note="one random living member receives each gift; from (5) the gift is a 专属礼物 half of the time (attack damage for physical units, else ability power)")
def ionic_spark(sim, tc):
    t = tc.tdef
    period = nums(t.desc)[0]
    letter = t.tier_nums(0)  # (health, % health restored, % attack speed)
    gift = t.tier_nums(1) if tc.tier >= 1 else None  # (health, % attack damage, ability power)
    for u in tc.members:
        sim.add(u, "hp", tc.n[0])

    def deliver():
        pool = [u for u in tc.members if u.alive]
        if not pool:
            return
        u = sim.rng.choice(pool)
        sim.count(tc.team, "礼物")
        if gift and sim.rng.random() < 0.5:
            if u.cdef.damage_type == "physical":
                sim.add(u, "ad_pct", gift[1])
            else:
                sim.add(u, "ap", gift[2])
        else:
            sim.heal(None, u, u.max_hp * letter[1] / 100.0)
            sim.add(u, "as_pct", letter[2])

    sim.every(period, deliver)
    if tc.tier >= 2:

        def end(sim):
            if sim.pvp:
                sim.bump_ctx(tc.team, "离子火花对战", 1)  # every 2: gold and a charm, paid by the game loop
                spot = sim.ctx[tc.team].get("签名格")
                if spot is not None and any(u.spec is not None and u.spec.hex == spot and u.star >= 2 for u in tc.members):
                    sim.bump_ctx(tc.team, "专辑签名", 1)

        sim.on_end.append(end)
