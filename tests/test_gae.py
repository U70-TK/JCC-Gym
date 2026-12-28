"""Advantages are discounted once per round; check TorchRL's per-step form against a plain loop."""

import numpy as np
import pytest
import torch
from torchrl.objectives.value.functional import vec_generalized_advantage_estimate


def reference(values, rewards, round_end, gamma, lam, lam_action=1.0):
    """A_t = delta_t + g_t * l_t * A_{t+1}; inside a round g_t is 1 and l_t is ``lam_action``."""
    n = len(values)
    adv = np.zeros(n)
    nxt_adv, nxt_val = 0.0, 0.0
    for t in reversed(range(n)):
        g = gamma if round_end[t] else 1.0
        lm = lam if round_end[t] else lam_action
        delta = rewards[t] + g * nxt_val - values[t]
        adv[t] = delta + g * lm * nxt_adv
        nxt_adv, nxt_val = adv[t], values[t]
    return adv


@pytest.mark.parametrize("lam_action", [1.0, 0.8])
def test_per_round_discount_matches_reference(lam_action):
    rng = np.random.default_rng(0)
    S, T, gamma, lam = 5, 60, 0.97, 0.9
    lengths = rng.integers(20, T + 1, S)
    val = torch.zeros(S, T, 1)
    rew = torch.zeros(S, T, 1)
    done = torch.ones(S, T, 1, dtype=torch.bool)
    end = torch.zeros(S, T, 1, dtype=torch.bool)
    refs = []
    for s, k in enumerate(lengths):
        v, r = rng.normal(size=k), rng.normal(size=k) * (rng.random(k) < 0.2)
        e = rng.random(k) < 0.15
        e[-1] = True
        val[s, :k, 0], rew[s, :k, 0], end[s, :k, 0] = torch.tensor(v), torch.tensor(r), torch.tensor(e)
        done[s, : k - 1, 0] = False
        refs.append(reference(v, r, e, gamma, lam, lam_action))
    nxt = torch.cat([val[:, 1:], torch.zeros(S, 1, 1)], dim=1)
    ones = torch.ones(S, T, 1)
    adv, target = vec_generalized_advantage_estimate(torch.where(end, ones * gamma, ones), torch.where(end, ones * lam, ones * lam_action), val, nxt, rew, done, done, time_dim=-2)
    for s, k in enumerate(lengths):
        np.testing.assert_allclose(adv[s, :k, 0].numpy(), refs[s], rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(target[s, :k, 0].numpy(), refs[s] + val[s, :k, 0].numpy(), rtol=1e-4, atol=1e-4)


def test_gpu_plan_follows_the_config_without_starting_cuda(monkeypatch):
    import torch
    from omegaconf import OmegaConf

    from jccgym.train import ppo

    def boom():
        raise AssertionError("plan_gpus must not ask torch: that starts CUDA before a GPU is selected")

    monkeypatch.setattr(torch.cuda, "is_available", boom)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5,6,7")
    cfg = OmegaConf.create({"runtime": {"gpus": [5, 6, 7], "max_gpus": 4}, "train": {"ppo": {"learner_gpu": 0, "actor_gpus": 3}}})
    assert ppo.plan_gpus(cfg) == (5, [6, 7])
    cfg.runtime.gpus = [6]
    assert ppo.plan_gpus(cfg) == (6, [6])
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert ppo.plan_gpus(cfg) == (None, [None])


def test_learning_rate_follows_how_much_of_the_data_an_update_used():
    from omegaconf import OmegaConf

    from jccgym.train.ppo import next_lr

    ppo = OmegaConf.create({"target_kl": 0.03, "adaptive_lr": True, "lr_min": 1e-6, "lr_max": 3e-4})
    stopped = {"minibatches": 10, "planned": 400, "stopped_early": 1.0, "kl_last": 0.04}
    calm = {"minibatches": 400, "planned": 400, "stopped_early": 0.0, "kl_last": 0.005}
    fine = {"minibatches": 400, "planned": 400, "stopped_early": 0.0, "kl_last": 0.02}
    assert next_lr(1e-4, stopped, ppo) == 5e-5
    assert abs(next_lr(1e-4, calm, ppo) - 1.25e-4) < 1e-12
    assert next_lr(1e-4, fine, ppo) == 1e-4
    assert next_lr(2e-6, stopped, ppo) == 1e-6 and next_lr(3e-4, calm, ppo) == 3e-4
    ppo.adaptive_lr = False
    assert next_lr(1e-4, stopped, ppo) == 1e-4
