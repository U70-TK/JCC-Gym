import numpy as np

from jccgym.game import Game, GameRules, actions
from jccgym.game.bots import HeuristicBot, finish_game, play_random_game
from jccgym.game.state import COPIES


def test_random_game_finishes_with_valid_placements(gd):
    g = play_random_game(gd, seed=3)
    assert g.done
    assert sorted(g.placements()) == list(range(1, 9))


def test_heuristic_game_and_clone(gd):
    g = Game(gd, GameRules(), seed=11)
    bots = [HeuristicBot(i) for i in range(8)]
    for _ in range(400):  # part of a game
        for p in g.players:
            if p.alive and not p.passed and not g.done:
                g.act(p.pid, bots[p.pid].act(g, p.pid))
        if g.all_passed():
            g.resolve_round()
    twin = g.clone()
    a = finish_game(g, [HeuristicBot(100 + i) for i in range(8)])
    b = finish_game(twin, [HeuristicBot(100 + i) for i in range(8)])
    assert a.placements() == b.placements()
    assert sorted(a.placements()) == list(range(1, 9))


def test_mask_and_actions(gd):
    g = Game(gd, GameRules(), seed=0)
    m = g.mask(0)
    assert m.shape == (actions.N_ACTIONS,) and m.dtype == np.bool_ and m.any()
    for a in np.flatnonzero(m)[:5]:
        assert actions.encode(*actions.decode(int(a))) == a


def test_champion_copies_are_conserved(gd):
    g = play_random_game(gd, seed=7, rules=GameRules(augments=False, trait_rewards=False, unlocks=False))
    for c in gd.roster:
        owned = sum(COPIES[u.star - 1] for p in g.players if p.alive for _i, u in p.units() if u.key == c.key)
        shop = sum(1 for p in g.players if p.alive for k in p.shop if k == c.key)
        assert g.pool.count[c.key] + owned + shop <= g.pool.total[c.key], c.key


def test_committed_bot_builds_its_targets_only(gd):
    bot = HeuristicBot(3, ["舞者", "心之钢"], commit=True)
    g = Game(gd, GameRules(), seed=11)
    bots = [bot] + [HeuristicBot(i) for i in range(1, 8)]
    finish_game(g, bots, until_stage=3)
    assert not g.done and g.stage == 4, "until_stage stops before the first round of the next stage"
    assert bot._focus(g, g.players[0]) == {"舞者", "心之钢"}
    assert HeuristicBot(3, "舞者")._focus(g, g.players[0]) >= {"舞者"}
    finish_game(g, bots)
    assert sorted(g.placements()) == list(range(1, 9))
