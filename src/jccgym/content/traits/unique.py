"""Traits that belong to a single champion.

Only what the trait text adds is here; the champion's own skill is in ``content/skills``.
"""

from jccgym.content.common import strongest
from jccgym.content.registry import no_effect, trait
from jccgym.sim import hexgrid as hg
from jccgym.sim.unit import MAGIC

no_effect("trait", "A side gold and B side healing are part of 阿卡丽's skill", "说唱女王")
no_effect("trait", "between rounds only: gifts and the 3-star milestones are handled by the game loop", "独立音乐人", "明日新星", "超级巨星")
no_effect("trait", "the contract is the item 蒙多医生的唱片合约; the game loop hands contracts out", "唱片大亨")
no_effect("trait", "form switching is part of 奈德丽's skill", "马里亚奇")


def _best(sim, tc):
    return next((u for u in tc.members if strongest(sim, u)), None)


@trait("8比特音乐")
def eight_bit(sim, tc):
    def end(sim):
        if sim.pvp:
            team = sum(u.damage_dealt for u in sim.units if u.team == tc.team)
            own = sum(u.damage_dealt for u in tc.members)
            sim.bump_ctx(tc.team, "8比特得分", team + 2.0 * own)  # 厄运小姐's damage counts three times

    sim.on_end.append(end)


@trait("作曲家")
def composer(sim, tc):
    per = tc.n[0]  # ability power per mystical instrument owned
    owned = tc.ctx.get("乐器", 0)
    for u in tc.units:
        sim.add(u, "ap", per * owned * (2.0 if u in tc.members else 1.0))
    sim.on_end.append(lambda sim: sim.bump_ctx(tc.team, "作曲家伤害", sum(u.damage_dealt for u in tc.members)))


@trait("乡村音乐")
def country(sim, tc):
    u = _best(sim, tc)

    def check():
        if u is not None and u.alive and u.max_hp - u.base_hp > tc.n[0]:
            sim.add(u, "dr", tc.n[1])

    sim.after(0.0, check)


@trait("迪斯科")
def disco(sim, tc):
    heal, casts, speed = tc.n[0], int(tc.n[1]), tc.n[2]
    team = tc.team

    def pulse():
        for u in list(sim.alive[team]):
            sim.heal(None, u, u.max_hp * heal / 100.0)

    sim.every(1.0, pulse)
    state = {"casts": 0}

    def cast(sim, u):
        state["casts"] += 1
        if state["casts"] == casts:
            for a in sim.alive[team]:
                sim.add(a, "as_pct", speed)

    for u in tc.members:
        u.h_cast.append(cast)


@trait("EMO")
def emo(sim, tc):
    def check():
        for u in tc.members:
            if u.alive and len(sim.within(u.hex, 1, u.team)) == 1:
                value = tc.n[min(u.star, len(tc.n)) - 1]
                sim.add(u, "armor", value)
                sim.add(u, "mr", value)

    sim.after(0.0, check)


@trait("哥特")
def goth(sim, tc):
    z = _best(sim, tc)
    if z is None:
        return
    seen = set()

    def steal(sim, u, t, dealt, kind, attack, skill, crit):
        if t.uid not in seen:
            seen.add(t.uid)
            sim.add(t, "ad_pct", -tc.n[0])
            sim.add(u, "ad_pct", tc.n[0])

    z.h_deal.append(steal)


@trait("气氛大王")
def hype_man(sim, tc):
    dealt, taken, heat = tc.n[0], tc.n[1], tc.n[2]

    def end(sim):
        if not sim.pvp:
            return
        extra = 0
        for u in sim.units:
            if u.team == tc.team and not u.summoned and "高能流行" in u.traits:
                extra += int(u.damage_dealt // dealt) + int(u.dmg_taken // taken)
        if extra:
            sim.bump_ctx(tc.team, "热度", extra * heat)

    sim.on_end.append(end)


@trait("灵罗吉他", note="the mist covers 格温 and the hexes next to her starting position")
def mist(sim, tc):
    g = _best(sim, tc)
    if g is None:
        return
    seconds, dr = tc.n[0], tc.n[1]
    g.attack_immune_until = seconds

    def start():
        for a in sim.within(g.hex, 1, g.team):
            sim.buff(a, "dr", dr, seconds)

    sim.after(0.0, start)


@trait("一只怪乐团")
def baron(sim, tc):
    steal = tc.n[1]

    def first_cast(sim, u):
        if u.state.get("歌声"):
            return
        u.state["歌声"] = True
        for e in sim.alive[1 - u.team]:
            for stat in ("ad_pct", "ap", "as_pct", "crit"):
                sim.add(e, stat, -steal)
                sim.add(u, stat, steal)

    for u in tc.members:
        u.cc_immune_until = float("inf")  # 不可阻挡
        u.h_cast.append(first_cast)


@trait("音乐总监", note="bonus attack damage and attack speed held at the start of the fight are converted; later gains are not")
def director(sim, tc):
    def convert():
        for u in tc.members:
            if u.alive:
                sim.add(u, "ap", u.ad_pct + u.as_pct)
                u.ad_pct = 0.0
                u.as_pct = 0.0

    sim.after(0.0, convert)


@trait("节奏大师")
def rhythm(sim, tc):
    half, seconds, mana_cut, every = tc.n[0], tc.n[1], tc.n[2], int(tc.n[3])
    ratios = tc.n[4:]

    def mount(sim, u):
        u.state["骑乘"] = True
        steps = 6
        sim.every(seconds / steps, lambda: sim.heal(u, u, u.max_hp / steps), owner=u, times=steps)
        u.max_mana = max(1.0, u.max_mana - mana_cut)

    def third(sim, u, t):
        if not u.state.get("骑乘"):
            return
        u.state["骑乘攻击"] = u.state.get("骑乘攻击", 0) + 1
        if u.state["骑乘攻击"] % every == 0:
            amount = (u.armor + u.mr) * ratios[min(u.star, len(ratios)) - 1] / 100.0
            for e in sim.units_on(hg.line(u.hex, t.hex), 1 - u.team):
                sim.damage(u, e, amount, MAGIC, skill=True)

    for u in tc.members:
        sim.at_hp_below(u, half / 100.0, mount)
        u.h_attack.append(third)


@trait("合成器浪潮")
def synthwave(sim, tc):
    at, seconds, share = tc.n[0], tc.n[1], tc.n[2]
    for u in tc.members:
        sim.at_hp_below(u, at / 100.0, lambda sim, u: sim.shield(u, u, (u.healed + u.shielded) * share / 100.0, seconds))


@trait("探戈")
def tango(sim, tc):
    speed, seconds, burn, wound = tc.n[0], tc.n[1], tc.n[2], tc.n[3]

    def ignite(sim, d, t, dealt, kind, attack, skill, crit):
        if attack or skill:
            sim.burn(d, t, burn, seconds)
            sim.wound(t, wound, seconds)

    def start():
        for u in tc.members:
            if not u.alive:
                continue
            partner = sim.nearest(u, [a for a in sim.alive[u.team] if not a.summoned], 1)
            for d in [u, *partner]:
                sim.add(d, "as_pct", speed)
                d.h_deal.append(ignite)

    sim.after(0.0, start)


@trait("风仙子", note="the tornado travels straight up the column 迦娜 starts in")
def wind(sim, tc):
    j = _best(sim, tc)
    if j is None:
        return

    def start():
        if not j.alive:
            return
        seconds = tc.n[min(j.star, len(tc.n)) - 1]
        row, col = divmod(j.hex, hg.COLS)
        rows = range(row + 1, hg.ROWS) if j.team == 0 else range(row - 1, -1, -1)
        for e in sim.units_on([r * hg.COLS + col for r in rows], 1 - j.team):
            sim.stun(j, e, seconds)

    sim.after(0.0, start)


@trait("幻翎BOYS", note="the two copies start next to 洛 unless the player placed them (ctx 幻翎位置)")
def rakan_boys(sim, tc):
    count, hp, dmg = int(tc.n[0]), tc.n[1] / 100.0, tc.n[2] / 100.0
    spots = list(tc.ctx.get("幻翎位置") or [])
    for u in list(tc.members):
        if u.summoned:
            continue
        for i in range(count):
            near = hg.to_combat(spots[i], tc.team) if i < len(spots) else u.hex
            c = sim.spawn_copy(u, near, dmg_mult=dmg)
            c.state["复制体"] = True

            def size(c=c, u=u):
                c.max_hp = max(1.0, u.max_hp * hp)
                c.hp = c.max_hp

            sim.after(0.0, size)
