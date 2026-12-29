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


def test_player_memory_records_rounds_shops_and_actions(gd):
    from jccgym.game import actions as A
    from jccgym.game.bots import finish_game, make_bot
    from jccgym.game.game import Game, GameRules

    g = Game(gd, GameRules(), seed=11)
    bots = [make_bot("heuristic", i) for i in range(8)]
    finish_game(g, bots, until_stage=2)
    p = g.players[0]
    mem = p.memory
    assert not mem.actions  # a new round starts with an empty log of this round
    played = [(r.stage, r.round) for r in mem.rounds]
    assert played == sorted(played) and len(set(played)) == len(played) and played[-1][0] == 2
    fights = [r for r in mem.rounds if r.kind == "pvp"]
    assert fights and all(r.result in ("win", "loss", "draw") and r.opponent != p.pid for r in fights)
    assert [r.opponent for r in fights] == p.opponents[: len(fights)]
    assert all(r.result == r.kind for r in mem.rounds if r.kind != "pvp")
    assert sum(r.result == "win" for r in fights) == p.stats.get("wins", 0)
    assert sum(r.lost for r in mem.rounds) >= g.rules.start_hp - p.hp - 1e-6  # healing can only make the net loss smaller
    assert mem.rounds_since_fought(fights[-1].opponent) == 1 and mem.rounds_since_fought(p.pid) is None
    # the shop that a refresh replaces is remembered, and the action with what it touched
    p.gold = 50
    shown = list(p.last_shop)
    assert g.act(0, A.REROLL)
    assert mem.shops[-1] == tuple(shown) and mem.actions[-1] == (A.REROLL, ())
    slot = next(i for i in range(5) if g.mask(0)[A.BUY + i])
    key = p.shop[slot]
    assert g.act(0, A.BUY + slot) and mem.actions[-1] == (A.BUY + slot, (("c", key),))
    # a clone remembers the same and then goes its own way
    c = g.clone()
    c.act(0, A.REROLL)
    assert len(c.players[0].memory.actions) == len(mem.actions) + 1 and c.players[0].memory.rounds == mem.rounds
    n = len(mem.rounds)
    finish_game(g, bots, until_stage=3)
    done = g.players[0].memory.rounds[n]
    assert done.rerolls >= 1 and key in done.bought
