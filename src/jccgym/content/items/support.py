"""Support items (辅助装): auras handed out where the units stand when the fight is set up.

The stat line of an item is applied by the engine; ``n`` holds the numbers of its description.
"""

from jccgym.content.registry import item
from jccgym.sim.hexgrid import COLS


def _same_row(sim, u, reach):
    """The carrier and its allies in the same row within ``reach`` hexes."""
    return [a for a in sim.allies_within(u, int(reach)) if a.hex // COLS == u.hex // COLS]


@item("基克的先驱")
def zekes_herald(sim, u, it, n):
    # n = (attack speed %, reach along the row)
    for a in _same_row(sim, u, n[1]):
        sim.add(a, "as_pct", n[0])


@item("兰顿之兆")
def randuins_omen(sim, u, it, n):
    # n = (armor, magic resist, reach)
    for a in sim.allies_within(u, int(n[2])):
        sim.add(a, "armor", n[0])
        sim.add(a, "mr", n[1])


@item("能量圣杯")
def chalice_of_power(sim, u, it, n):
    # n = (法术加成 %, mana regen, reach along the row)
    for a in _same_row(sim, u, n[2]):
        sim.add(a, "ap", n[0])
        sim.add(a, "mana_regen", n[1])


@item(
    "兹若特传送门",
    note="the 大型虚灵 is taken to be the special unit 召唤:虚空生物, summoned next to the carrier as the fight starts; "
    "the text gives no per-stage numbers, so it has that unit's listed stats at every stage",
)
def zzrot_portal(sim, u, it, n):
    # n = (voidlings summoned, unique tag)
    def open_portal():
        if u.alive:
            for _ in range(int(n[0])):
                sim.spawn(u.team, "召唤:虚空生物", 1, u.hex, owner=u)

    sim.after(0.0, open_portal)  # after setup, so the engine starts the summon's action loop only once
