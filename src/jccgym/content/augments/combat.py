"""Augments with an effect inside combat.

An augment function receives the team index, the augment definition and ``n``, the numbers of its
own description, so the I / II / III versions of an augment share one implementation.
"""

from jccgym.content.registry import augment


@augment("部分飞升", "飞升")
def ascension(sim, team, aug, n):
    # n = (seconds, damage amplification %)
    def grant():
        for u in sim.alive[team]:
            sim.add(u, "amp", n[1])

    sim.after(n[0], grant)


@augment("应急护甲 I", "应急护甲 II")
def makeshift_armor(sim, team, aug, n):
    for u in sim.alive[team]:
        if not u.items:
            sim.add(u, "armor", n[0])
            sim.add(u, "mr", n[0])
