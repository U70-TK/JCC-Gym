import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from jccgym.envs import JccGameEnv, LineupEnv
from jccgym.game import actions
from jccgym.models import act, build_policy, build_scorer
from jccgym.tokens import Vocab, encode_duel, encode_player, pad_left, pad_right


def test_game_env_follows_the_pettingzoo_api(gd):
    from pettingzoo.test import parallel_api_test

    parallel_api_test(JccGameEnv(gd), num_cycles=60)


def test_lineup_env_follows_the_gymnasium_api(gd):
    from gymnasium.utils.env_checker import check_env

    check_env(LineupEnv(gd, level=5, items=2, fights=1), skip_render_check=True)


@pytest.mark.parametrize("name", ["modernbert_decoder", "bag"])
def test_policy_picks_legal_actions(gd, name):
    from jccgym.game import Game, GameRules

    vocab = Vocab(gd)
    cfg = OmegaConf.create({"name": name, "hidden_size": 64} | ({"num_hidden_layers": 2, "num_attention_heads": 2, "intermediate_size": 96} if name != "bag" else {}))
    policy = build_policy(cfg, vocab).eval()
    g = Game(gd, GameRules(), seed=0)
    ids, attn = pad_left([encode_player(vocab, g, pid) for pid in range(8)], 128)
    mask = torch.from_numpy(np.stack([g.mask(pid) for pid in range(8)]))
    with torch.no_grad():
        action, logp, value = act(policy, torch.from_numpy(ids).long(), torch.from_numpy(attn).bool(), mask)
    assert action.shape == (8,) and value.reshape(-1).shape == (8,)
    assert bool(mask.gather(1, action[:, None]).all())
    assert int(action.max()) < actions.N_ACTIONS


def test_scorer_scores_pairs(gd):
    import random

    from jccgym.envs import random_board

    vocab = Vocab(gd)
    cfg = OmegaConf.create({"name": "modernbert", "hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 2, "intermediate_size": 96})
    model = build_scorer(cfg, vocab).eval()
    rng = random.Random(0)
    seqs = [encode_duel(vocab, random_board(gd, rng, 6), random_board(gd, rng, 6)) for _ in range(4)]
    ids, attn = pad_right(seqs, 256)
    with torch.no_grad():
        out = model(input_ids=torch.from_numpy(ids).long(), attention_mask=torch.from_numpy(attn).long())
    assert out.logits.shape == (4, 4)
    assert type(model).__name__ == "ModernBertForSequenceClassification"


def test_policy_input_marks_slots_with_their_action_tokens(gd):
    from jccgym.game import Game, GameRules
    from jccgym.game.bots import HeuristicBot, finish_game
    from jccgym.tokens import TokenConfig

    g = finish_game(Game(gd, GameRules(), seed=5), [HeuristicBot(i) for i in range(8)], until_stage=2)
    p = g.players[0]
    marked, plain = Vocab(gd), Vocab(gd, TokenConfig(action_markers=False, unit_detail=False))
    ids, short = encode_player(marked, g, 0), encode_player(plain, g, 0)
    assert len(short) < len(ids) <= marked.cfg.policy_max_len
    base = marked.action_base
    for i, key in enumerate(p.shop):
        assert (base + actions.BUY + i in ids) == (key is not None)
    for slot, _u in p.units():
        assert base + actions.SELL + slot in ids
    assert not any(base <= t < base + actions.N_ACTIONS for t in short)


def test_factorised_targets_keep_the_action_layout(gd):
    vocab = Vocab(gd)
    cfg = {"name": "modernbert_decoder", "hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 2, "intermediate_size": 96, "value_hidden": 32}
    for flag in (True, False):
        policy = build_policy(OmegaConf.create({**cfg, "factorised_targets": flag}), vocab).eval()
        ids = torch.randint(5, vocab.size, (3, 40))
        with torch.no_grad():
            logits = policy.action_logits(policy.trunk(ids, torch.ones_like(ids)))
        assert logits.shape == (3, actions.N_ACTIONS)
        assert hasattr(policy, "pair") == flag


def test_policy_input_holds_the_memory_and_none_without_it(gd):
    from jccgym.game import actions as A
    from jccgym.game.bots import finish_game, make_bot
    from jccgym.game.game import Game, GameRules
    from jccgym.tokens import MemoryConfig, TokenConfig, Vocab, encode_player

    g = Game(gd, GameRules(), seed=4)
    finish_game(g, [make_bot("heuristic", i) for i in range(8)], until_stage=3)
    p = g.players[0]
    p.gold = 50
    g.act(0, A.REROLL)
    slot = next(i for i in range(5) if g.mask(0)[A.BUY + i])
    bought = p.shop[slot]
    g.act(0, A.BUY + slot)
    on, off = Vocab(gd), Vocab(gd, TokenConfig(memory=MemoryConfig(enabled=False)))
    assert on.tokens[: off.size] == off.tokens and on.size > off.size  # memory only appends tokens
    ids, plain = encode_player(on, g, 0), encode_player(off, g, 0)
    assert len(plain) < len(ids) <= on.cfg.policy_max_len and ids[-1] == on.sec["<act>"]
    assert not set(plain) & set(range(off.size, on.size))
    # this round's actions close the input: <did> refresh, buy <champion>, <act>
    assert ids[-5:] == [on.mem["<did>"], on.action_base + A.REROLL, on.action_base + A.BUY + slot, on.champ[bought], on.sec["<act>"]]
    # one record per remembered round, the shop that was refreshed away, a seat on every opponent
    assert ids.count(on.mem["<r>"]) == min(on.cfg.memory.rounds, len(p.memory.rounds))
    assert ids.count(on.mem["<seen>"]) == min(on.cfg.memory.shops, len(p.memory.shops))
    last = p.memory.rounds[-1]
    assert on.result[last.result] in ids
    rivals = [q.pid for q in g.players if q.alive and q.pid != 0]
    assert all(on.seat[q] in ids for q in rivals) and on.seat[0] not in ids
    # fewer remembered rounds give a shorter input; settings are read from the nested config
    short = Vocab(gd, TokenConfig.from_config({"policy_max_len": 768, "memory": {"rounds": 2, "shops": 0, "actions": 0, "opponents": False}}))
    few = encode_player(short, g, 0)
    assert few.count(short.mem["<r>"]) == 2 and short.mem["<seen>"] not in few and len(plain) < len(few) < len(ids)
    assert few[-2:] == [short.mem["<did>"], short.sec["<act>"]]
