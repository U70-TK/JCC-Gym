import random

from jccgym.content.tools import coverage
from jccgym.envs import random_board
from jccgym.sim.engine import simulate
from jccgym.sim.unit import TeamSpec, UnitSpec


def test_every_effect_is_implemented_or_declared():
    from jccgym.content import REGISTRY

    assert REGISTRY.load_errors == {}
    cov = coverage()
    for kind in ("skills", "items", "traits", "augments"):
        assert cov[kind]["missing"] == [], kind


def test_fight_is_repeatable_and_bounded(gd):
    rng = random.Random(1)
    a, b = random_board(gd, rng, 7, 4), random_board(gd, rng, 7, 4)
    r1, r2 = simulate(gd, a, b, seed=5), simulate(gd, a, b, seed=5)
    assert (r1.winner, r1.duration, r1.units_left) == (r2.winner, r2.duration, r2.units_left)
    assert r1.winner in (-1, 0, 1)
    assert 0 < r1.duration <= 45.0 + 1e-6


def test_three_star_board_beats_one_star(gd):
    keys = [c.key for c in gd.roster_by_cost(2)][:6]
    weak = TeamSpec([UnitSpec(k, 1, (), i) for i, k in enumerate(keys)], level=6, stage=4)
    strong = TeamSpec([UnitSpec(k, 3, (), i) for i, k in enumerate(keys)], level=6, stage=4)
    wins = sum(simulate(gd, strong, weak, seed=s).winner == 0 for s in range(6))
    assert wins == 6
