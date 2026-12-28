"""Combat simulator."""

from jccgym.sim.engine import Combat, CombatResult, SimConfig, TraitCtx, simulate
from jccgym.sim.unit import MAGIC, PHYS, TRUE, TeamSpec, Unit, UnitSpec

__all__ = ["Combat", "CombatResult", "MAGIC", "PHYS", "SimConfig", "TRUE", "TeamSpec", "TraitCtx", "Unit", "UnitSpec", "simulate"]
