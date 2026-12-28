"""The context a skill function receives when a unit casts.

A skill is a plain function ``fn(c: Cast)``. ``c.u`` is the caster, ``c.t`` its current target,
``c.v(label)`` evaluates one of the official skill formulas for the caster, and the remaining
methods are shorthands for the engine calls a skill usually needs. Damage dealt through
``c.phys / c.magic / c.true_dmg`` is flagged as skill damage.
"""

from __future__ import annotations

from collections.abc import Callable

from jccgym.sim import hexgrid as hg
from jccgym.sim.unit import MAGIC, PHYS, TRUE, Unit


class Cast:
    __slots__ = ("sim", "u", "t", "lock", "star", "nums")

    def __init__(self, sim, u: Unit):
        self.sim = sim
        self.u = u
        self.star = u.star
        self.lock = 0.0  # extra seconds the caster is busy after the cast resolves
        self.t: Unit | None = sim._acquire(u)
        self.nums = u.cdef.desc_nums(u.star)

    # -- values ------------------------------------------------------------------------------
    def v(self, label: str) -> float:
        """An official skill value (see ``ChampionDef.vars``) at the caster's current stats."""
        return self.sim.skill_value(self.u, label)

    def has(self, label: str) -> bool:
        return label in self.u.cdef.vars

    @property
    def encore(self) -> float:
        """Strength (0..1) of the extra missile the 安可 trait adds to a missile skill, 0 if inactive.

        A skill that fires missiles should fire one more at this fraction of its damage.
        """
        return self.u.state.get("encore", 0.0)

    # -- effects -----------------------------------------------------------------------------
    def phys(self, tgt: Unit, amount: float, **kw) -> float:
        return self.sim.damage(self.u, tgt, amount, PHYS, skill=True, **kw)

    def magic(self, tgt: Unit, amount: float, **kw) -> float:
        return self.sim.damage(self.u, tgt, amount, MAGIC, skill=True, **kw)

    def true_dmg(self, tgt: Unit, amount: float, **kw) -> float:
        return self.sim.damage(self.u, tgt, amount, TRUE, skill=True, **kw)

    def dmg(self, tgt: Unit, amount: float, **kw) -> float:
        """Damage of the caster's own damage type (physical or magic)."""
        kind = PHYS if self.u.cdef.damage_type == "physical" else MAGIC
        return self.sim.damage(self.u, tgt, amount, kind, skill=True, **kw)

    def heal(self, tgt: Unit, amount: float) -> float:
        return self.sim.heal(self.u, tgt, amount)

    def shield(self, tgt: Unit, amount: float, duration: float = 9999.0) -> float:
        return self.sim.shield(self.u, tgt, amount, duration)

    def stun(self, tgt: Unit, duration: float) -> bool:
        return self.sim.stun(self.u, tgt, duration)

    def buff(self, tgt: Unit, stat: str, amount: float, duration: float | None = None) -> None:
        self.sim.buff(tgt, stat, amount, duration)

    def channel(self, seconds: float) -> None:
        """Keep the caster busy (no attacks) for ``seconds`` after the cast resolves."""
        self.lock += seconds

    def lock_mana(self, seconds: float) -> None:
        """Keep the caster from gaining usable mana for ``seconds`` (a skill that lasts)."""
        u = self.u
        u.mana_lock_until = max(u.mana_lock_until, self.sim.now + seconds)

    def after(self, dt: float, fn: Callable, *args) -> None:
        """Run ``fn(*args)`` later, only if the caster is still alive."""
        u = self.u
        self.sim.after(dt, lambda: fn(*args) if u.alive else None)

    def repeat(self, times: int, interval: float, fn: Callable, first: float = 0.0) -> None:
        """Run ``fn(i)`` ``times`` times, ``interval`` seconds apart, while the caster lives."""
        u, sim = self.u, self.sim
        for i in range(times):
            sim.after(first + i * interval, lambda i=i: fn(i) if u.alive else None)

    def empower(self, count: int, fn: Callable) -> None:
        """Replace the caster's next ``count`` basic attacks with ``fn(sim, caster, target)``."""
        self.u.next_attacks.extend([fn] * count)

    # -- selectors (enemies unless stated) ----------------------------------------------------
    def enemies(self) -> list[Unit]:
        return self.sim.targetable(self.sim.alive[1 - self.u.team])

    def allies(self, include_self: bool = True) -> list[Unit]:
        return self.sim.allies(self.u, include_self)

    def around(self, center: Unit | int, radius: int = 1, include_center: bool = True) -> list[Unit]:
        """Enemies within ``radius`` hexes of a unit or hex."""
        h = center if isinstance(center, int) else center.hex
        out = self.sim.within(h, radius, 1 - self.u.team)
        if not include_center and not isinstance(center, int):
            out = [x for x in out if x is not center]
        return out

    def adjacent(self, center: Unit | None = None) -> list[Unit]:
        """Enemies next to ``center`` (default: the caster)."""
        return self.sim.within((center or self.u).hex, 1, 1 - self.u.team)

    def allies_around(self, center: Unit | int, radius: int = 1) -> list[Unit]:
        h = center if isinstance(center, int) else center.hex
        return self.sim.within(h, radius, self.u.team)

    def line(self, tgt: Unit | int | None = None, length: int | None = None, origin: int | None = None) -> list[Unit]:
        """Enemies on the line from the caster (or ``origin``) through the target, nearest first."""
        tgt = self.t if tgt is None else tgt
        if tgt is None:
            return []
        src = self.u.hex if origin is None else origin
        dst = tgt if isinstance(tgt, int) else tgt.hex
        return self.sim.units_on(hg.line(src, dst, length), 1 - self.u.team)

    def cone(self, tgt: Unit | None = None, depth: int = 2) -> list[Unit]:
        """Enemies in a cone of ``depth`` hexes opening from the caster toward the target."""
        tgt = self.t if tgt is None else tgt
        if tgt is None:
            return []
        hexes = hg.cone(self.u.hex, tgt.hex, depth)
        out = self.sim.units_on(hexes, 1 - self.u.team)
        if tgt.alive and tgt not in out and hg.DIST[self.u.hex][tgt.hex] <= depth:
            out.append(tgt)
        return out

    def nearest(self, n: int = 1, origin: Unit | None = None, exclude=()) -> list[Unit]:
        pool = [e for e in self.enemies() if e not in exclude]
        return self.sim.nearest(origin or self.u, pool, n)

    def farthest(self, n: int = 1, within: int | None = None) -> list[Unit]:
        pool = self.enemies()
        if within is not None:
            pool = [e for e in pool if hg.DIST[self.u.hex][e.hex] <= within]
        return self.sim.farthest(self.u, pool, n)

    def lowest_hp_ally(self, include_self: bool = True) -> Unit | None:
        pool = self.allies(include_self)
        return min(pool, key=lambda a: (a.hp / a.max_hp, a.uid)) if pool else None

    def highest(self, key: Callable, n: int = 1, pool=None) -> list[Unit]:
        pool = self.enemies() if pool is None else pool
        return sorted(pool, key=lambda x: (-key(x), x.uid))[:n]

    def cluster(self, radius: int = 1) -> tuple[int, list[Unit]]:
        """Centre hex and members of the largest enemy group within ``radius``."""
        return self.sim.best_cluster(1 - self.u.team, radius)

    def split(self, targets: list[Unit], total: float, kind: int = MAGIC) -> None:
        """Deal ``total`` damage shared equally between ``targets`` (分摊)."""
        if not targets:
            return
        share = total / len(targets)
        for t in targets:
            self.sim.damage(self.u, t, share, kind, skill=True)
