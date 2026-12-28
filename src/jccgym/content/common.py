"""Small helpers shared by the content modules."""

from __future__ import annotations

from jccgym.sim.unit import Unit


def flag(u: Unit, name: str) -> float:
    """A per-unit choice made between rounds (for example 本命), 0 when absent."""
    if u.state and name in u.state:
        return u.state[name]
    return u.spec.flags.get(name, 0) if u.spec is not None else 0


def strongest(sim, u: Unit) -> bool:
    """Whether ``u`` is "你最强大的那个" unit of its name: highest star, then most items."""
    same = [a for a in sim.units if a.team == u.team and a.name == u.name and not a.summoned]
    best = max(same, key=lambda a: (a.star, len(a.items), -a.uid))
    return best is u


def trait_active(sim, u: Unit, name: str, min_tier: int = 0) -> bool:
    return sim.trait_tier[u.team].get(name, -1) >= min_tier


def stage(sim, team: int) -> int:
    return sim.specs[team].stage


def by_stage(sim, team: int, values) -> float:
    """Pick a value from a per-stage list (index 0 = stage 1), clamped at both ends."""
    return values[max(0, min(len(values) - 1, stage(sim, team) - 1))]


def front_two_rows(sim, u: Unit) -> bool:
    """Whether the unit started in the front two rows of its own board."""
    return u.spec is not None and u.spec.hex // 7 <= 1


def own_row(u: Unit) -> int:
    return u.spec.hex // 7 if u.spec is not None else 0


def stage_range(sim, team: int, low: float, high: float) -> float:
    """A value printed as a range "low~high(基于当前阶段)".

    The texts never say which stage gives which value. Assumed: ``low`` up to stage 2, ``high`` from
    stage 5 on, linear in between (``SimConfig.assumed`` keys ``range_stage_low`` / ``range_stage_high``).
    """
    a = sim.cfg.assumed.get("range_stage_low", 2)
    b = sim.cfg.assumed.get("range_stage_high", 5)
    s = max(a, min(b, stage(sim, team)))
    return low + (high - low) * (s - a) / max(1, b - a)


def dummy_health(sim, team: int) -> float:
    """Health of a 训练假人 whose own text gives none.

    JCC prints one number for a dummy: 假人化's "这个假人每阶段获得1150生命值". Every such dummy uses that
    amount times the current stage (``SimConfig.assumed`` keys ``dummy_hp_per_stage`` and, as a flat
    addition, ``dummy_hp``).
    """
    assumed = sim.cfg.assumed
    per_stage = assumed.get("dummy_hp_per_stage")
    if per_stage is None:
        ref = next((a for a in sim.gd.augments if a.name == "假人化"), None)
        per_stage = ref.desc_nums()[2] if ref is not None else 0.0
    return float(assumed.get("dummy_hp", 0.0)) + float(per_stage) * max(1, stage(sim, team))
