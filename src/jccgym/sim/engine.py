"""Event-driven combat simulator.

A fight is simulated in game time: every rate (attacks per second, hexes per second, cast time,
the 30 s + 15 s round limit) is in game seconds, so they keep their proportions whatever the
wall-clock cost. There are no animations: an attack lands when it is made and a cast resolves
after its cast time.

Content (skills, items, traits, augments) is plugged in through a registry of plain functions
that call the methods of :class:`Combat`. See :mod:`jccgym.content`.
"""

from __future__ import annotations

import heapq
import random
from collections.abc import Callable
from dataclasses import dataclass, field

from jccgym.data.gamedata import GameData
from jccgym.sim import hexgrid as hg
from jccgym.sim.unit import MAGIC, PHYS, ROLE_PRIORITY, TRUE, TeamSpec, Unit, UnitSpec

DIST = hg.DIST
NEIGHBORS = hg.NEIGHBORS
WITHIN = hg.WITHIN


@dataclass
class SimConfig:
    """Numbers of the combat model. Defaults follow ``mechanics_19.2d.json``; see configs/sim."""

    move_time: float = 1.0 / 3.06  # seconds per hex
    cast_time: float = 0.5
    mana_lock: float = 1.0
    attack_speed_cap: float = 5.0
    combat_seconds: float = 30.0
    overtime_seconds: float = 15.0
    overtime_amp_per_second: float = 10.0  # assumed: the published text only says "stacking"
    overtime_as_per_second: float = 10.0  # assumed
    crit_multiplier: float = 1.4
    excess_crit_to_crit_damage: float = 0.5  # TFT rule: crit chance above 100% becomes crit damage
    ability_crit_extra: float = 10.0  # each 技能暴击 source after the first: +10% crit damage
    max_durability: float = 90.0
    mana_on_attack: dict = field(
        default_factory=lambda: {"assassin": 10.0, "marksman": 10.0, "fighter": 10.0, "caster": 7.0, "tank": 5.0, "specialist": 0.0}
    )
    caster_mana_regen: float = 2.0
    tank_mana_pre_pct: float = 1.0
    tank_mana_post_pct: float = 3.0
    tank_mana_cap: float = 42.5
    assassin_offtarget_dr: float = 15.0
    fighter_as_by_stage: tuple = (5.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0)  # assumed split of "5-30%"
    melee_head_start: float = 0.05
    idle_retry: float = 0.1
    max_events: int = 400_000
    # Values the official text does not give. Each one is named and documented in configs/sim.
    assumed: dict = field(default_factory=dict)

    @classmethod
    def from_config(cls, cfg=None) -> SimConfig:
        if cfg is None:
            return cls()
        known = {f for f in cls.__dataclass_fields__}
        raw = dict(cfg)
        kwargs = {}
        for k, v in raw.items():
            if k not in known:
                raise KeyError(f"unknown sim setting {k!r}")
            kwargs[k] = dict(v) if k in ("mana_on_attack", "assumed") else (tuple(v) if k == "fighter_as_by_stage" else v)
        if "move_hexes_per_second" in raw:
            kwargs["move_time"] = 1.0 / float(raw["move_hexes_per_second"])
        return cls(**kwargs)


@dataclass
class CombatResult:
    winner: int  # 0 or 1, -1 for a draw
    duration: float
    alive: tuple[int, int]  # surviving units per team, summons included
    units_left: tuple[int, int]  # surviving units per team without summons (what player damage counts)
    survivors: tuple[list, list]  # per team: (champion key, star, hp fraction)
    hp_left: tuple[float, float]  # per team: sum of remaining health / sum of maximum health
    unit_stats: list[dict]
    rewards: tuple[dict, dict]  # per team: gold, items and counters produced by effects
    events: tuple[dict, dict]  # per team: counters other systems read (casts, kills, damage, ...)


class Combat:
    """One fight between two boards."""

    def __init__(
        self,
        gd: GameData,
        team0: TeamSpec,
        team1: TeamSpec,
        *,
        seed: int = 0,
        cfg: SimConfig | None = None,
        registry=None,
        pvp: bool = True,
    ):
        if registry is None:
            from jccgym.content import REGISTRY as registry  # noqa: N811
        self.gd = gd
        self.cfg = cfg or SimConfig()
        self.reg = registry
        self.rng = random.Random(seed)
        self.pvp = pvp
        self.specs = (team0, team1)
        self.now = 0.0
        self.finished = False
        self.winner = -1
        self._heap: list = []
        self._seq = 0
        self._uid = 0
        self.units: list[Unit] = []
        self.alive: tuple[list[Unit], list[Unit]] = ([], [])
        self.grid: list[Unit | None] = [None] * hg.HEXES
        self.ctx: tuple[dict, dict] = (dict(team0.ctx), dict(team1.ctx))
        self.rewards: tuple[dict, dict] = ({}, {})
        self.events: tuple[dict, dict] = ({}, {})
        self.trait_count: tuple[dict, dict] = ({}, {})
        self.trait_tier: tuple[dict, dict] = ({}, {})
        self.team_death: tuple[list, list] = ([], [])  # fn(sim, dead, killer) when a unit of that team dies
        self.team_cast: tuple[list, list] = ([], [])  # fn(sim, caster) when a unit of that team casts
        self.team_spawn: tuple[list, list] = ([], [])  # fn(sim, unit) when a unit is summoned mid-fight
        self.on_end: list = []  # fn(sim) once the fight is decided, before the result is built
        self.scratch: tuple[dict, dict] = ({}, {})  # per-team working memory of effects, one fight only
        self.overtime = False
        self._setup()

    # ------------------------------------------------------------------ setup
    def _setup(self) -> None:
        gd = self.gd
        for team, spec in enumerate(self.specs):
            for us in spec.units:
                self._make_unit(team, us)
        for team in (0, 1):
            self._count_traits(team)
        for team in (0, 1):
            for name, tier in sorted(self.trait_tier[team].items()):
                fn = self.reg.traits.get(name)
                if fn is not None and tier >= 0:
                    fn(self, TraitCtx(self, team, gd.trait(name), self.trait_count[team][name], tier))
        for team, spec in enumerate(self.specs):
            for key in spec.augments:
                aug = gd.augment_by_key.get(key)
                fn = self.reg.augments.get(key) or (self.reg.augments.get(aug.name) if aug else None)
                if aug is not None and fn is not None:
                    fn(self, team, aug, aug.desc_nums())
        for u in list(self.units):
            self._run_item_effects(u)
            fn = self.reg.passives.get(u.key)
            if fn is not None:
                fn(self, u)
        for u in self.units:
            u.hp = u.max_hp
            if not u.summoned:  # summons schedule themselves when they appear
                delay = 0.0 if u.range <= 1 else self.cfg.melee_head_start
                self.at(delay + u.uid * 1e-4, self._act, u)
        self.at(1.0, self._tick)

    def _make_unit(self, team: int, us: UnitSpec) -> Unit:
        gd, cfg = self.gd, self.cfg
        cdef = gd.champion(us.champ)
        u = Unit(self._uid, team, cdef, us.star, hg.to_combat(us.hex, team), us)
        self._uid += 1
        u.mana_on_attack = cfg.mana_on_attack.get(u.role, 0.0)
        if u.role == "caster":
            u.mana_regen += cfg.caster_mana_regen
        elif u.role == "fighter":
            stage = max(1, min(len(cfg.fighter_as_by_stage), self.specs[team].stage))
            u.as_pct += cfg.fighter_as_by_stage[stage - 1]
        u.traits.update(us.extra_traits)
        for name in us.items:
            self._give_item_stats(u, gd.item(name))
        for stat, amount in us.perm.items():
            self.add(u, stat, amount)
        if self.grid[u.hex] is not None:
            u.hex = self.free_hex_near(u.hex)
        self.grid[u.hex] = u
        self.units.append(u)
        self.alive[team].append(u)
        return u

    def _give_item_stats(self, u: Unit, item) -> None:
        u.items.append(item)
        if item.grants_trait:
            u.traits.add(item.grants_trait)
        for stat, amount in item.stats.items():
            self.add(u, stat, amount)

    def _run_item_effects(self, u: Unit) -> None:
        for item in u.items:
            fn = self.reg.items.get(item.name) or (self.reg.items.get(item.base_item) if item.base_item else None)
            if fn is not None:
                fn(self, u, item, item.desc_nums())

    def _count_traits(self, team: int) -> None:
        units = [(u.name, u.star, u.traits) for u in self.alive[team] if not u.summoned]
        counts = count_traits(self.gd, units, self.ctx[team].get("trait_bonus"), self.reg)
        for name, count in counts.items():
            self.trait_count[team][name] = count
            self.trait_tier[team][name] = self.gd.trait_by_name[name].tier(count)

    # ------------------------------------------------------------------ scheduling
    def at(self, t: float, fn: Callable, *args) -> None:
        self._seq += 1
        heapq.heappush(self._heap, (t, self._seq, fn, args))

    def after(self, dt: float, fn: Callable, *args) -> None:
        self._seq += 1
        heapq.heappush(self._heap, (self.now + dt, self._seq, fn, args))

    def every(self, period: float, fn: Callable, owner: Unit | None = None, times: int | None = None, first: float | None = None):
        """Call ``fn()`` every ``period`` seconds while ``owner`` (if given) is alive.

        Returns a one-element list; set ``handle[0] = False`` to stop it.
        """
        handle = [True]
        state = [0]

        def run() -> None:
            if not handle[0] or (owner is not None and not owner.alive):
                return
            fn()
            state[0] += 1
            if times is None or state[0] < times:
                self.after(period, run)

        self.after(period if first is None else first, run)
        return handle

    def run(self) -> CombatResult:
        heap = self._heap
        limit = self.cfg.combat_seconds + self.cfg.overtime_seconds
        budget = self.cfg.max_events
        self._check_end()
        while heap and not self.finished and budget > 0:
            t, _, fn, args = heapq.heappop(heap)
            if t > limit:
                self.now = limit
                break
            self.now = t
            fn(*args)
            budget -= 1
        return self._result()

    def _tick(self) -> None:
        """Once per second: burns, mana regeneration, overtime."""
        now, cfg = self.now, self.cfg
        for u in list(self.units):
            if not u.alive:
                continue
            if u.burn_until > now - 1e-9 and u.burn_pct > 0:
                self.damage(u.burn_src, u, u.burn_pct / 100.0 * u.max_hp, TRUE)
            if u.alive and u.mana_regen > 0:
                self.gain_mana(u, u.mana_regen)
        if now >= cfg.combat_seconds - 1e-9:
            self.overtime = True
            for u in self.units:
                if u.alive:
                    u.amp += cfg.overtime_amp_per_second
                    u.as_pct += cfg.overtime_as_per_second
        if not self.finished:
            self.after(1.0, self._tick)

    # ------------------------------------------------------------------ unit loop
    def _act(self, u: Unit) -> None:
        if not u.alive or u.state.get("inert"):
            return
        now = self.now
        if u.stun_until > now:
            self.at(u.stun_until, self._act, u)
            return
        if u.max_mana > 0 and u.mana >= u.max_mana and u.can_cast and u.silence_until <= now and self._cast(u):
            return
        tgt = self._acquire(u)
        if tgt is None or not u.can_attack:
            self.after(self.cfg.idle_retry, self._act, u)
            return
        if DIST[u.hex][tgt.hex] <= u.range:
            self._attack(u, tgt)
            self.after(1.0 / self.attack_speed(u), self._act, u)
            return
        if self._step(u, tgt):
            self.after(self.cfg.move_time / u.move_mult, self._act, u)
        else:
            self.after(self.cfg.idle_retry * 2, self._act, u)

    def attack_speed(self, u: Unit) -> float:
        speed = u.base_as * (1.0 + u.as_pct / 100.0)
        if u.chill_until > self.now:
            speed *= 1.0 - u.chill_pct / 100.0
        fixed = u.state.get("fixed_as") if u.state else None
        if fixed:
            return fixed
        return min(max(speed, 0.1), self.cfg.attack_speed_cap)

    def _acquire(self, u: Unit) -> Unit | None:
        now = self.now
        if u.taunt_until > now and u.taunt_by is not None and u.taunt_by.alive:
            return u.taunt_by
        dist = DIST[u.hex]
        t = u.target
        if (
            t is not None and t.alive and t.untargetable_until <= now and t.attack_immune_until <= now
            and dist[t.hex] <= u.range and t.team != u.team
        ):  # fmt: skip
            return t
        best = None
        best_key = None
        for e in self.alive[1 - u.team]:
            if e.untargetable_until > now or e.attack_immune_until > now:
                continue
            key = (dist[e.hex], ROLE_PRIORITY[e.role], e.uid)
            if best_key is None or key < best_key:
                best, best_key = e, key
        if best is not None and u.state and u.state.get("random_target"):
            pool = [
                e for e in self.alive[1 - u.team]
                if e.untargetable_until <= now and e.attack_immune_until <= now and dist[e.hex] <= u.range
            ]  # fmt: skip
            if pool:
                best = self.rng.choice(pool)
        u.target = best
        return best

    def _step(self, u: Unit, tgt: Unit) -> bool:
        """Move one hex along the shortest free path to a hex in range of ``tgt``."""
        grid, start, reach = self.grid, u.hex, u.range
        goal = DIST[tgt.hex]
        parent = {start: start}
        frontier = [start]
        found = -1
        while frontier and found < 0:
            nxt = []
            for h in frontier:
                for n in NEIGHBORS[h]:
                    if n in parent or grid[n] is not None:
                        continue
                    parent[n] = h
                    if goal[n] <= reach:
                        found = n
                        break
                    nxt.append(n)
                if found >= 0:
                    break
            frontier = nxt
        if found < 0:
            # no free path: shuffle closer if any neighbour is free
            best = min((n for n in NEIGHBORS[start] if grid[n] is None), key=lambda n: goal[n], default=-1)
            if best < 0 or goal[best] >= goal[start]:
                return False
            found = best
        else:
            while parent[found] != start:
                found = parent[found]
        self.move_unit(u, found)
        return True

    def _attack(self, u: Unit, tgt: Unit) -> None:
        u.attack_count += 1
        if u.next_attacks:
            u.next_attacks.popleft()(self, u, tgt)
        else:
            self.damage(u, tgt, u.base_ad * (1.0 + u.ad_pct / 100.0), PHYS, attack=True)
        if u.mana_on_attack:
            self.gain_mana(u, u.mana_on_attack)
        for fn in u.h_attack:
            fn(self, u, tgt)

    def _cast(self, u: Unit) -> bool:
        skill = (u.state.get("skill_override") if u.state else None) or self.reg.skills.get(u.key)
        if skill is None:
            return False
        u.mana = min(u.mana - u.max_mana, u.max_mana)
        u.mana_lock_until = self.now + self.cfg.cast_time + self.cfg.mana_lock
        u.cast_count += 1
        ev = self.events[u.team]
        ev["casts"] = ev.get("casts", 0) + 1
        for fn in u.h_cast:
            fn(self, u)
        for fn in self.team_cast[u.team]:
            fn(self, u)
        self.after(self.cfg.cast_time, self._resolve_cast, u, skill)
        return True

    def _resolve_cast(self, u: Unit, skill: Callable) -> None:
        if not u.alive:
            return
        from jccgym.sim.cast import Cast

        cast = Cast(self, u)
        skill(cast)
        self.after(cast.lock, self._act, u)

    # ------------------------------------------------------------------ stats
    def add(self, u: Unit, stat: str, amount: float) -> None:
        """Add ``amount`` to a stat. ``hp`` and ``hp_pct`` also move current health."""
        if stat == "hp" or stat == "hp_pct":
            if stat == "hp":
                u.hp_flat += amount
            else:
                u.hp_pct += amount
            new_max = max(1.0, (u.base_hp + u.hp_flat) * (1.0 + u.hp_pct / 100.0))
            delta = new_max - u.max_hp
            u.max_hp = new_max
            u.hp = min(new_max, u.hp + delta) if delta > 0 else min(u.hp, new_max)
        else:
            setattr(u, stat, getattr(u, stat) + amount)

    def buff(self, u: Unit, stat: str, amount: float, duration: float | None = None) -> None:
        """Add to a stat, and take it back after ``duration`` seconds if one is given."""
        self.add(u, stat, amount)
        if duration is not None:
            self.after(duration, self._unbuff, u, stat, amount)

    def _unbuff(self, u: Unit, stat: str, amount: float) -> None:
        if u.alive:
            self.add(u, stat, -amount)

    def decay_buff(self, u: Unit, stat: str, amount: float, duration: float, steps: int = 4) -> None:
        """A buff that fades to zero linearly over ``duration`` seconds, in ``steps`` steps."""
        self.add(u, stat, amount)
        part = amount / steps
        for i in range(1, steps + 1):
            self.after(duration * i / steps, self._unbuff, u, stat, part)

    def gain_mana(self, u: Unit, amount: float, from_damage: bool = False) -> None:
        """Give mana. During the mana lock it is banked and granted when the lock ends, except
        mana from damage taken, which is lost."""
        if u.max_mana <= 0 or not u.alive:
            return
        amount *= u.mana_mult
        if self.now < u.mana_lock_until:
            if not from_damage:
                st = u.state
                if "_bank" not in st:
                    self.at(u.mana_lock_until, self._release_mana, u)
                st["_bank"] = min(st.get("_bank", 0.0) + amount, u.max_mana)
            return
        u.mana = min(u.mana + amount, 2.0 * u.max_mana)

    def _release_mana(self, u: Unit) -> None:
        if not u.alive:
            return
        if self.now < u.mana_lock_until:  # the lock was extended
            self.at(u.mana_lock_until, self._release_mana, u)
            return
        u.mana = min(u.mana + u.state.pop("_bank", 0.0), 2.0 * u.max_mana)

    def acquire(self, u: Unit) -> Unit | None:
        """The unit ``u`` attacks next (its current target if still valid, else the nearest enemy)."""
        return self._acquire(u)

    def stealth(self, u: Unit, seconds: float) -> None:
        """隐蔽: the unit cannot be chosen as a basic-attack target; skills and areas still reach it."""
        u.attack_immune_until = max(u.attack_immune_until, self.now + seconds)

    def skill_value(self, u: Unit, label: str) -> float:
        """Evaluate one of the unit's official skill formulas at its current stats."""
        var = u.cdef.vars[label]
        return var.value(
            u.star,
            ad_mult=1.0 + u.ad_pct / 100.0,
            ap=u.ap,
            max_hp=u.max_hp,
            armor=u.armor,
            mr=u.mr,
            bonus_as=u.as_pct / 100.0,
            lookup=lambda other: self.skill_value(u, other),
        )

    # ------------------------------------------------------------------ damage and healing
    def damage(
        self,
        src: Unit | None,
        tgt: Unit,
        amount: float,
        kind: int = MAGIC,
        *,
        attack: bool = False,
        skill: bool = False,
        crit: bool | None = None,
        pen: float = 0.0,
    ) -> float:
        """Deal damage and return the health and shield actually removed.

        ``attack`` marks a basic attack, ``skill`` an ability hit; damage with neither flag (burns,
        item procs) triggers no on-hit effects. ``pen`` ignores that share of the resistance.
        """
        if not tgt.alive or amount <= 0:
            return 0.0
        now, cfg = self.now, self.cfg
        if tgt.invuln_until > now:
            return 0.0
        is_crit = False
        if src is not None:
            if crit is None:
                if (attack or (skill and src.ability_crit)) and src.crit > 0:
                    is_crit = self.rng.random() * 100.0 < src.crit
            else:
                is_crit = crit
            if is_crit:
                mult = cfg.crit_multiplier + src.crit_dmg / 100.0
                if src.crit > 100.0:
                    mult += (src.crit - 100.0) / 100.0 * cfg.excess_crit_to_crit_damage
                if src.ability_crit > 1:
                    mult += (src.ability_crit - 1) * cfg.ability_crit_extra / 100.0
                amount *= mult
            amp = 1.0 + src.amp / 100.0
            if src.weak_until > now:
                amp -= src.weak_pct / 100.0
            amount *= amp if amp > 0 else 0.0
            for fn in src.h_out:
                amount = fn(self, src, tgt, amount, kind, attack, skill)
        pre = amount
        if kind != TRUE:
            if kind == PHYS:
                res = tgt.armor
                if tgt.sunder_until > now:
                    res *= 1.0 - tgt.sunder_pct / 100.0
            else:
                res = tgt.mr
                if tgt.shred_until > now:
                    res *= 1.0 - tgt.shred_pct / 100.0
            if pen:
                res *= 1.0 - pen
            amount *= 100.0 / (100.0 + res) if res >= 0 else 2.0 - 100.0 / (100.0 - res)
            dr = tgt.dr
            if tgt.role == "assassin" and src is not None and tgt.target is not src:
                dr += cfg.assassin_offtarget_dr
            if dr:
                amount *= 1.0 - min(dr, cfg.max_durability) / 100.0
            if tgt.flat_dr:
                amount = max(1.0, amount - tgt.flat_dr)
        if tgt.vuln_until > now:
            amount *= 1.0 + tgt.vuln_pct / 100.0
        for fn in tgt.h_in:
            amount = fn(self, tgt, src, amount, kind, attack, skill)
        if amount <= 0:
            return 0.0
        dealt = amount
        if tgt.shields:
            keep = []
            broken = None
            for s in tgt.shields:
                if s[1] <= now or s[0] <= 0:
                    continue
                if amount > 0:
                    used = s[0] if s[0] < amount else amount
                    s[0] -= used
                    amount -= used
                if s[0] > 0:
                    keep.append(s)
                elif s[2] is not None:
                    broken = (broken or []) + [s[2]]
            tgt.shields = keep
            if broken:
                for fn in broken:
                    fn(self, tgt)
        if amount > 0:
            tgt.hp -= amount
        tgt.dmg_taken += dealt
        if src is not None:
            if kind == PHYS:
                src.dmg_phys += dealt
            elif kind == MAGIC:
                src.dmg_magic += dealt
            else:
                src.dmg_true += dealt
            if skill:
                src.dmg_skill += dealt
            tgt.damagers.add(src.uid)
            if src.omnivamp > 0 and src.alive:
                self.heal(src, src, dealt * src.omnivamp / 100.0)
            for fn in src.h_deal:
                fn(self, src, tgt, dealt, kind, attack, skill, is_crit)
        if tgt.role == "tank" and tgt.max_mana > 0:
            gain = pre * cfg.tank_mana_pre_pct / 100.0 + dealt * cfg.tank_mana_post_pct / 100.0
            self.gain_mana(tgt, gain if gain < cfg.tank_mana_cap else cfg.tank_mana_cap, True)
        for fn in tgt.h_hurt:
            fn(self, tgt, src, dealt, kind, attack, skill)
        if tgt.thresholds and tgt.hp > 0:
            frac = tgt.hp / tgt.max_hp
            for th in tgt.thresholds:
                if not th[2] and frac <= th[0]:
                    th[2] = True
                    th[1](self, tgt)
        if tgt.hp <= 0 and tgt.alive:
            self._die(tgt, src)
        return dealt

    def at_hp_below(self, u: Unit, fraction: float, fn: Callable) -> None:
        """Run ``fn(sim, u)`` once, the first time the unit's health is at or under ``fraction``."""
        u.thresholds.append([fraction, fn, False])

    def execute(self, src: Unit | None, tgt: Unit) -> None:
        """Kill a unit outright, ignoring shields and health."""
        if tgt.alive and tgt.invuln_until <= self.now:
            tgt.hp = 0.0
            self._die(tgt, src)

    def _die(self, u: Unit, killer: Unit | None) -> None:
        for fn in u.h_death:
            if fn(self, u, killer):
                return  # the effect kept the unit alive and restored its health
        u.alive = False
        u.hp = 0.0
        if self.grid[u.hex] is u:
            self.grid[u.hex] = None
        self.alive[u.team].remove(u)
        ev = self.events[1 - u.team]
        if not u.summoned:
            ev["kills"] = ev.get("kills", 0) + 1
        if killer is not None and killer.team != u.team:
            killer.kills += 1
            for fn in killer.h_kill:
                fn(self, killer, u)
            for ally in list(self.alive[killer.team]):
                if ally.h_takedown and (ally is killer or ally.uid in u.damagers):
                    for fn in ally.h_takedown:
                        fn(self, ally, u)
        for ally in list(self.alive[u.team]):
            for fn in ally.h_ally_death:
                fn(self, ally, u)
        for fn in self.team_death[u.team]:
            fn(self, u, killer)
        self._check_end()

    def _check_end(self) -> None:
        a, b = bool(self.alive[0]), bool(self.alive[1])
        if a and b:
            return
        self.finished = True
        self.winner = 0 if a else (1 if b else -1)

    def heal(self, src: Unit | None, tgt: Unit, amount: float) -> float:
        if not tgt.alive or amount <= 0:
            return 0.0
        mult = 1.0 + tgt.heal_amp / 100.0
        if tgt.wound_until > self.now:
            mult *= 1.0 - tgt.wound_pct / 100.0
        amount *= mult
        room = tgt.max_hp - tgt.hp
        done = amount if amount < room else room
        if done > 0:
            tgt.hp += done
            tgt.healed += done
        for fn in tgt.h_heal:
            fn(self, tgt, src, done, amount - done)
        return done

    def shield(self, src: Unit | None, tgt: Unit, amount: float, duration: float = 9999.0, on_break: Callable | None = None) -> float:
        """Add a shield. ``on_break(sim, unit)`` runs if damage uses the shield up before it expires."""
        if not tgt.alive or amount <= 0:
            return 0.0
        amount *= 1.0 + tgt.shield_amp / 100.0
        tgt.shields.append([amount, self.now + duration, on_break])
        tgt.shielded += amount
        for fn in tgt.h_shield:
            fn(self, tgt, src, amount)
        return amount

    # ------------------------------------------------------------------ status effects
    def stun(self, src: Unit | None, tgt: Unit, duration: float) -> bool:
        if not tgt.alive or tgt.cc_immune_until > self.now or duration <= 0:
            return False
        tgt.stun_until = max(tgt.stun_until, self.now + duration)
        for fn in self.reg.on_stun:
            fn(self, src, tgt, duration)
        return True

    def burn(self, src: Unit | None, tgt: Unit, pct: float, duration: float) -> None:
        """Burn: ``pct`` percent of maximum health as true damage each second. Does not stack."""
        if tgt.state and tgt.state.get("burn_immune"):
            return
        now = self.now
        if tgt.burn_until <= now or pct >= tgt.burn_pct:
            tgt.burn_pct = pct
            tgt.burn_src = src
        tgt.burn_until = max(tgt.burn_until, now + duration)

    def wound(self, tgt: Unit, pct: float, duration: float) -> None:
        if tgt.state and tgt.state.get("burn_immune"):
            return
        tgt.wound_pct = max(pct, tgt.wound_pct if tgt.wound_until > self.now else 0.0)
        tgt.wound_until = max(tgt.wound_until, self.now + duration)

    def shred(self, tgt: Unit, pct: float, duration: float) -> None:
        """Reduce magic resist by ``pct`` percent."""
        tgt.shred_pct = max(pct, tgt.shred_pct if tgt.shred_until > self.now else 0.0)
        tgt.shred_until = max(tgt.shred_until, self.now + duration)

    def sunder(self, tgt: Unit, pct: float, duration: float) -> None:
        """Reduce armor by ``pct`` percent."""
        tgt.sunder_pct = max(pct, tgt.sunder_pct if tgt.sunder_until > self.now else 0.0)
        tgt.sunder_until = max(tgt.sunder_until, self.now + duration)

    def chill(self, tgt: Unit, pct: float, duration: float) -> None:
        """Slow attack speed by ``pct`` percent."""
        if tgt.cc_immune_until > self.now or (tgt.state and tgt.state.get("burn_immune")):
            return
        tgt.chill_pct = max(pct, tgt.chill_pct if tgt.chill_until > self.now else 0.0)
        tgt.chill_until = max(tgt.chill_until, self.now + duration)

    def weaken(self, tgt: Unit, pct: float, duration: float) -> None:
        """弱化: the unit deals ``pct`` percent less damage."""
        tgt.weak_pct = max(pct, tgt.weak_pct if tgt.weak_until > self.now else 0.0)
        tgt.weak_until = max(tgt.weak_until, self.now + duration)

    def vulnerable(self, tgt: Unit, pct: float, duration: float) -> None:
        """易损: the unit takes ``pct`` percent more damage."""
        tgt.vuln_pct = max(pct, tgt.vuln_pct if tgt.vuln_until > self.now else 0.0)
        tgt.vuln_until = max(tgt.vuln_until, self.now + duration)

    def mark(self, tgt: Unit, name: str, duration: float, src: Unit | None = None) -> None:
        """Put a named, timed mark on a unit (for example 沉醉). Marks refresh, they do not stack."""
        tgt.marks[name] = max(tgt.marks.get(name, -1.0), self.now + duration)
        for fn in self.reg.on_mark.get(name, ()):
            fn(self, src, tgt, duration)

    def taunt(self, src: Unit, tgt: Unit, duration: float) -> None:
        if tgt.cc_immune_until > self.now:
            return
        tgt.taunt_by = src
        tgt.taunt_until = self.now + duration

    def untargetable(self, u: Unit, duration: float) -> None:
        u.untargetable_until = max(u.untargetable_until, self.now + duration)

    def cleanse(self, u: Unit) -> None:
        now = self.now
        u.stun_until = u.burn_until = u.wound_until = u.shred_until = u.sunder_until = now
        u.chill_until = u.weak_until = u.vuln_until = u.taunt_until = now

    # ------------------------------------------------------------------ board queries
    def enemies(self, u: Unit) -> list[Unit]:
        return self.alive[1 - u.team]

    def allies(self, u: Unit, include_self: bool = True) -> list[Unit]:
        return self.alive[u.team] if include_self else [a for a in self.alive[u.team] if a is not u]

    def dist(self, a: Unit, b: Unit) -> int:
        return DIST[a.hex][b.hex]

    def within(self, center: int, radius: int, team: int | None = None) -> list[Unit]:
        """Living units within ``radius`` hexes of a hex (the centre hex included)."""
        row = DIST[center]
        if team is None:
            return [u for u in self.units if u.alive and row[u.hex] <= radius]
        return [u for u in self.alive[team] if row[u.hex] <= radius]

    def enemies_within(self, u: Unit, radius: int, center: int | None = None) -> list[Unit]:
        return self.within(u.hex if center is None else center, radius, 1 - u.team)

    def allies_within(self, u: Unit, radius: int, include_self: bool = True) -> list[Unit]:
        out = self.within(u.hex, radius, u.team)
        return out if include_self else [a for a in out if a is not u]

    def units_on(self, hexes, team: int) -> list[Unit]:
        grid = self.grid
        return [grid[h] for h in hexes if grid[h] is not None and grid[h].team == team and grid[h].alive]

    def targetable(self, units) -> list[Unit]:
        now = self.now
        return [u for u in units if u.untargetable_until <= now]

    def nearest(self, u: Unit, pool, n: int = 1) -> list[Unit]:
        row = DIST[u.hex]
        return sorted((x for x in pool if x is not u), key=lambda x: (row[x.hex], x.uid))[:n]

    def farthest(self, u: Unit, pool, n: int = 1) -> list[Unit]:
        row = DIST[u.hex]
        return sorted((x for x in pool if x is not u), key=lambda x: (-row[x.hex], x.uid))[:n]

    def best_cluster(self, team: int, radius: int) -> tuple[int, list[Unit]]:
        """The hex whose ``radius`` neighbourhood holds the most living units of ``team``."""
        best_hex, best_units = -1, []
        for u in self.alive[team]:
            group = self.within(u.hex, radius, team)
            if len(group) > len(best_units):
                best_hex, best_units = u.hex, group
        return best_hex, best_units

    def free_hex_near(self, center: int, max_radius: int = 12) -> int:
        grid = self.grid
        for r in range(0, max_radius):
            ring = hg.RINGS[center][r] if r < len(hg.RINGS[center]) else ()
            for h in ring:
                if grid[h] is None:
                    return h
        return center

    def move_unit(self, u: Unit, dest: int) -> bool:
        """Put a unit on a free hex (movement step, dash or teleport)."""
        if self.grid[dest] is not None and self.grid[dest] is not u:
            return False
        if self.grid[u.hex] is u:
            self.grid[u.hex] = None
        u.hex = dest
        self.grid[dest] = u
        return True

    def dash_next_to(self, u: Unit, tgt: Unit) -> None:
        """Move ``u`` to the free hex closest to ``tgt`` (adjacent if one is free)."""
        if DIST[u.hex][tgt.hex] <= 1:
            return
        free = [h for h in NEIGHBORS[tgt.hex] if self.grid[h] is None]
        if free:
            self.move_unit(u, min(free, key=lambda h: DIST[u.hex][h]))

    def spawn(self, team: int, champ_key: str, star: int, near: int, owner: Unit | None = None, **stats) -> Unit:
        """Add a summoned unit on the free hex nearest to ``near``."""
        cdef = self.gd.champion(champ_key)
        u = Unit(self._uid, team, cdef, star, self.free_hex_near(near))
        self._uid += 1
        u.summoned = True
        u.owner = owner
        u.mana_on_attack = self.cfg.mana_on_attack.get(u.role, 0.0)
        for stat, value in stats.items():
            if stat in ("base_hp", "base_ad", "base_as", "range", "max_mana", "mana"):
                setattr(u, stat, value)
        u.max_hp = u.base_hp
        u.hp = u.max_hp
        for stat, value in stats.items():
            if stat not in ("base_hp", "base_ad", "base_as", "range", "max_mana", "mana"):
                self.add(u, stat, value)
        self.grid[u.hex] = u
        self.units.append(u)
        self.alive[team].append(u)
        fn = self.reg.passives.get(u.key)
        if fn is not None:
            fn(self, u)
        for hook in self.team_spawn[team]:
            hook(self, u)
        self.after(0.25, self._act, u)
        return u

    def spawn_dummy(self, team: int, near: int, hp: float, **stats) -> Unit:
        """Add a 训练假人: a body with the given health that never moves, attacks or casts."""
        u = self.spawn(team, "召唤:训练假人", 1, near, base_hp=float(hp), **stats)
        u.can_attack = u.can_cast = False
        u.state["inert"] = True
        return u

    def spawn_copy(self, src: Unit, near: int, hp_mult: float = 1.0, dmg_mult: float = 1.0, items: bool = True) -> Unit:
        """Add a copy of a unit (same champion, star and, optionally, items) as a summon."""
        u = Unit(self._uid, src.team, src.cdef, src.star, self.free_hex_near(near))
        self._uid += 1
        u.summoned = True
        u.owner = src
        u.mana_on_attack = self.cfg.mana_on_attack.get(u.role, 0.0)
        if u.role == "caster":
            u.mana_regen += self.cfg.caster_mana_regen
        if items:
            for item in src.items:
                self._give_item_stats(u, item)
        self.add(u, "hp_pct", (hp_mult - 1.0) * 100.0)
        u.hp = u.max_hp
        if dmg_mult != 1.0:
            u.h_out.append(lambda sim, u, t, amount, kind, attack, skill: amount * dmg_mult)
        self.grid[u.hex] = u
        self.units.append(u)
        self.alive[u.team].append(u)
        if items:
            self._run_item_effects(u)
        fn = self.reg.passives.get(u.key)
        if fn is not None:
            fn(self, u)
        for hook in self.team_spawn[u.team]:
            hook(self, u)
        self.after(0.25 if self.now > 0 else 0.0, self._act, u)
        return u

    # ------------------------------------------------------------------ what a fight leaves behind
    # Effects never touch the game state. They record what they produced in ``rewards[team]`` and
    # the game loop applies it after the fight:
    #   gold, xp, player_heal   numbers
    #   items                   list of item names
    #   units                   list of (champion key, star)
    #   perm                    list of (unit id, stat, amount)   permanent stat gains
    #   flags                   list of (unit id, key, delta)     per-unit counters (UnitSpec.flags)
    #   ctx                     dict key -> delta                 per-player counters (TeamSpec.ctx)
    def grant_perm(self, u: Unit, stat: str, amount: float) -> None:
        """Give a unit a stat bonus that outlives the fight (applied now and stored on the unit)."""
        self.add(u, stat, amount)
        root = u.owner if (u.summoned and u.owner is not None) else u
        if root.spec is not None:
            self.rewards[u.team].setdefault("perm", []).append((root.spec.uid, stat, amount))

    def bump_flag(self, u: Unit, key: str, delta: float = 1.0) -> None:
        """Add to a per-unit counter that the game loop keeps between rounds (``flag(u, key)``)."""
        if u.spec is not None:
            u.spec.flags[key] = u.spec.flags.get(key, 0) + delta
            self.rewards[u.team].setdefault("flags", []).append((u.spec.uid, key, delta))

    def bump_ctx(self, team: int, key: str, delta: float = 1.0) -> None:
        """Add to a per-player counter that the game loop keeps between rounds (``sim.ctx[team]``)."""
        self.ctx[team][key] = self.ctx[team].get(key, 0) + delta
        c = self.rewards[team].setdefault("ctx", {})
        c[key] = c.get(key, 0) + delta

    def give_gold(self, team: int, amount: float) -> None:
        self.reward(team, "gold", amount)

    def give_item(self, team: int, name: str) -> None:
        """Hand the player an item (or an orb such as ``"component"`` that the loot tables resolve)."""
        self.rewards[team].setdefault("items", []).append(name)

    def give_unit(self, team: int, champ_key: str, star: int = 1) -> None:
        self.rewards[team].setdefault("units", []).append((champ_key, star))

    def reward(self, team: int, what: str, amount: float = 1) -> None:
        """Add to a numeric reward (``gold``, ``xp``, ``player_heal``)."""
        r = self.rewards[team]
        r[what] = r.get(what, 0) + amount

    def push(self, tgt: Unit, from_hex: int, hexes: int = 1) -> None:
        """Knock a unit ``hexes`` steps directly away from ``from_hex`` (stops at occupied hexes)."""
        if tgt.cc_immune_until > self.now or not tgt.alive:
            return
        ox, oy = hg.XY[from_hex]
        for _ in range(hexes):
            here = DIST[from_hex][tgt.hex]
            options = [h for h in NEIGHBORS[tgt.hex] if self.grid[h] is None and DIST[from_hex][h] > here]
            if not options:
                return
            tx, ty = hg.XY[tgt.hex]
            norm = ((tx - ox) ** 2 + (ty - oy) ** 2) ** 0.5 or 1.0
            dx, dy = (tx - ox) / norm, (ty - oy) / norm  # keep going the way the unit was pushed
            self.move_unit(tgt, max(options, key=lambda h: ((hg.XY[h][0] - tx) * dx + (hg.XY[h][1] - ty) * dy, -h)))

    def pull(self, tgt: Unit, toward_hex: int) -> None:
        """Drag a unit to the free hex nearest to ``toward_hex``."""
        if tgt.cc_immune_until > self.now or not tgt.alive:
            return
        free = [h for h in WITHIN[toward_hex][2] if self.grid[h] is None] if len(WITHIN[toward_hex]) > 2 else []
        if free:
            self.move_unit(tgt, min(free, key=lambda h: (DIST[toward_hex][h], DIST[tgt.hex][h], h)))

    def count(self, team: int, what: str, amount: float = 1) -> None:
        e = self.events[team]
        e[what] = e.get(what, 0) + amount

    # ------------------------------------------------------------------ result
    def _result(self) -> CombatResult:
        if not self.finished:
            self.winner = -1
        for fn in self.on_end:
            fn(self)
        survivors: tuple[list, list] = ([], [])
        hp_left = [0.0, 0.0]
        hp_max = [0.0, 0.0]
        stats = []
        for u in self.units:
            if u.alive:
                survivors[u.team].append((u.key, u.star, u.hp / u.max_hp))
                hp_left[u.team] += u.hp
            if not u.summoned:
                hp_max[u.team] += u.max_hp
            stats.append(
                {
                    "team": u.team, "key": u.key, "star": u.star, "alive": u.alive, "summoned": u.summoned,
                    "damage": u.dmg_phys + u.dmg_magic + u.dmg_true, "physical": u.dmg_phys, "magic": u.dmg_magic,
                    "true": u.dmg_true, "skill": u.dmg_skill, "taken": u.dmg_taken, "healed": u.healed, "shielded": u.shielded,
                    "kills": u.kills, "casts": u.cast_count, "attacks": u.attack_count,
                }  # fmt: skip
            )
        for team in (0, 1):
            ev = self.events[team]
            ev["damage"] = sum(s["damage"] for s in stats if s["team"] == team)
        return CombatResult(
            winner=self.winner,
            duration=self.now,
            alive=(len(self.alive[0]), len(self.alive[1])),
            units_left=tuple(sum(1 for u in self.alive[t] if not u.summoned) for t in (0, 1)),
            survivors=survivors,
            hp_left=(hp_left[0] / hp_max[0] if hp_max[0] else 0.0, hp_left[1] / hp_max[1] if hp_max[1] else 0.0),
            unit_stats=stats,
            rewards=self.rewards,
            events=self.events,
        )


def count_traits(gd: GameData, units, bonus: dict | None = None, registry=None) -> dict[str, int]:
    """Trait counts of a board. ``units`` is an iterable of ``(champion name, star, traits)``.

    A champion counts once per trait however many copies are fielded; traits with a registered
    counter (``@trait_counter``) are counted their own way. Shared by the fight and the game loop.
    """
    if registry is None:
        from jccgym.content import REGISTRY as registry  # noqa: N811
    seen: dict[str, dict[str, int]] = {}
    for name, star, traits in units:
        for t in traits:
            best = seen.setdefault(t, {})
            if star > best.get(name, 0):
                best[name] = star
    out: dict[str, int] = {}
    for t, who in seen.items():
        if t not in gd.trait_by_name:
            continue
        fn = registry.trait_count.get(t)
        out[t] = (fn(list(who.items())) if fn else len(who)) + int((bonus or {}).get(t, 0))
    return out


class TraitCtx:
    """What a trait effect receives: who has the trait and at which tier."""

    __slots__ = ("sim", "team", "tdef", "count", "tier", "n", "members", "units", "ctx")

    def __init__(self, sim: Combat, team: int, tdef, count: int, tier: int):
        self.sim = sim
        self.team = team
        self.tdef = tdef
        self.count = count
        self.tier = tier
        self.n = tdef.tier_nums(tier) if tdef.effects else ()
        self.units = list(sim.alive[team])
        self.members = [u for u in self.units if tdef.name in u.traits]
        self.ctx = sim.ctx[team]


def simulate(gd: GameData, team0: TeamSpec, team1: TeamSpec, seed: int = 0, cfg: SimConfig | None = None, registry=None) -> CombatResult:
    """Run one fight and return its result."""
    return Combat(gd, team0, team1, seed=seed, cfg=cfg, registry=registry).run()
