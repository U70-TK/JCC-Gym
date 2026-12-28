"""Trait items (特殊装备): things a trait hands out that are carried like items."""

from jccgym.content.common import strongest
from jccgym.content.registry import item, no_effect

no_effect("item", "opened between rounds; resolved by the game loop", "幸运装备宝箱", "小型安可应援")
no_effect("item", "its stat line is the combat effect; the experience and the two-loss rule are in the game loop", "异兽绘卷")


@item("本命选择器#1", "本命选择器#2")
def bias(sim, u, it, n):
    u.state["本命"] = 1  # read by ``flag(u, "本命")`` in the 心之钢 skills


@item("蒙多医生的唱片合约")
def contract(sim, u, it, n):
    # n = (permanent health for 蒙多医生 per kill, % damage amp for the signed unit)
    sim.add(u, "amp", n[1])

    def royalty(sim, u, victim):
        mundo = next((a for a in sim.units if a.team == u.team and a.name == "蒙多医生" and not a.summoned and strongest(sim, a)), None)
        if mundo is not None:
            sim.grant_perm(mundo, "hp", n[0])

    u.h_kill.append(royalty)


@item("黎明核心")
def dawncore(sim, u, it, n):
    # n = (flat max mana cut, % cut per later cast, minimum max mana)
    if u.max_mana <= 0:
        return
    u.max_mana = max(n[2], u.max_mana - n[0])

    def shrink(sim, u):
        if u.cast_count > 1:
            u.max_mana = max(n[2], u.max_mana * (1.0 - n[1] / 100.0))

    u.h_cast.append(shrink)


@item("天祈绘卷", note="the recommended-item list is not published: it becomes a random completed item")
def prayer_scroll(sim, u, it, n):
    pool = [i for i in sim.gd.items_of("completed") if not i.unique or all(x.name != i.name for x in u.items)]
    if not pool:
        return
    chosen = sim.rng.choice(pool)
    for stat, amount in chosen.stats.items():
        sim.add(u, stat, amount)
    fn = sim.reg.items.get(chosen.name)
    if fn is not None:
        fn(sim, u, chosen, chosen.desc_nums())


@item("巴德的旅者号角", note="木灵 are sold for experience; the amount is not published (sim.assumed.bard_meep_xp)")
def horn(sim, u, it, n):
    if u.name != "巴德":
        return
    u.max_mana += n[0]
    xp = sim.cfg.assumed.get("bard_meep_xp", 1.0)

    def summon(c):
        if sim.pvp and not sim.overtime:
            sim.reward(u.team, "xp", xp)

    u.state["skill_override"] = summon
