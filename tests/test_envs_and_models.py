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
