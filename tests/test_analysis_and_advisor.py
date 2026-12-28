import json

from omegaconf import OmegaConf

from jccgym.advisor import compute_score, parse_choice
from jccgym.analysis import craftable, signature
from jccgym.analysis.lineups import grade


def test_lineup_name_uses_the_strongest_traits(gd):
    name = signature(gd, {"心之钢": 5, "舞者": 4, "法师": 1}, min_tier=1, max_traits=2)
    assert "心之钢" in name and "舞者" in name and "法师" not in name
    assert signature(gd, {}, 1, 2) == "无羁绊"


def test_tiers_by_quantile():
    rows = [{"adj_placement": 3 + i * 0.1} for i in range(50)]
    grade(rows, OmegaConf.create({"by": "quantile", "levels": {"S": 0.06, "A": 0.5, "C": 1.0}}))
    assert [r["tier"] for r in rows[:4]] == ["S", "S", "S", "A"]
    assert rows[-1]["tier"] == "C"


def test_craftable_builds_use_each_component_once(gd):
    builds = craftable(gd, ["暴风之剑", "暴风之剑", "反曲之弓"])
    assert ("无尽之刃",) in builds or any(len(b) == 1 for b in builds)
    assert all(len(b) <= 1 for b in builds)  # three components make at most one item
    four = craftable(gd, ["暴风之剑", "暴风之剑", "反曲之弓", "反曲之弓"])
    assert any(len(b) == 2 for b in four)


def test_advisor_reward():
    truth = json.dumps({"values": {"A": 0.2, "B": 0.8, "C": 0.5}, "best": "B"})
    assert parse_choice("B looks good. Answer: C", ["A", "B", "C"]) == "C"
    assert compute_score("x", "Answer: B", truth) == 1.0
    assert compute_score("x", "Answer: A", truth) == 0.0
    assert abs(compute_score("x", "Answer: C", truth) - 0.5) < 1e-9
    assert compute_score("x", "", truth) == 0.0


def test_forced_switch_compares_switching_with_staying():
    from jccgym.analysis import switches
    from jccgym.config import load_config

    assert switches.parse_lineup("5心之钢+4舞者") == {"心之钢": 5, "舞者": 4}
    tiers = [{"lineup": "5心之钢+4舞者", "games": 90}, {"lineup": "6舞者+3心之钢", "games": 60}, {"lineup": "5编舞师", "games": 5}, {"lineup": "6主宰", "games": 40}]
    assert switches.pick_targets(tiers, 3, 30) == ["5心之钢+4舞者", "6主宰"]  # same traits once, too few games left out
    cfg = load_config(["analysis.workers=1", "analysis.switch.games=1", "analysis.switch.players_per_game=2", "analysis.switch.min_tries=1"])
    rows = switches.forced_switches(cfg, ["4舞者"])
    assert rows, "a game that reaches the end of the early stage gives rows"
    for r in rows:
        assert r["target"] == "4舞者" and 1 <= r["placement_switch"] <= 8 and 1 <= r["placement_stay"] <= 8
        assert 0.0 <= r["reached"] <= r["reached_main"] <= 1.0
        assert r["verdict"] in {"good", "easy", "costly", "possible", "hard"}


def test_carry_items_fit_one_unit(gd):
    from jccgym.analysis.lineups import _held_together

    assert _held_together(gd, ["秘法手套", "海妖之怒", "坚定之心"]) == ["秘法手套"]  # it fills all three slots
    assert len(_held_together(gd, ["海妖之怒", "秘法手套", "坚定之心", "无尽之刃"])) == 3
