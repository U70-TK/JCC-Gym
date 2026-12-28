"""Running a trained policy in a game.

The decoder policy is a ``ModernBertDecoderForCausalLM`` over game tokens. vLLM 0.34 lists the
ModernBERT encoder classes only, so the policy is run with torch here.
"""

from __future__ import annotations

from pathlib import Path


def load_policy(cfg, checkpoint: str | Path | None = None, device: str | None = None):
    """Build the configured policy, load ``checkpoint`` (a state dict or a training checkpoint)."""
    import torch

    from jccgym.data import load_game_data
    from jccgym.models import build_policy
    from jccgym.tokens import TokenConfig, Vocab

    gd = load_game_data(cfg.game.data, cfg.game.tables)
    vocab = Vocab(gd, TokenConfig.from_config(cfg.tokens))
    dev = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    policy = build_policy(cfg.model.policy, vocab).to(dev).eval()
    if checkpoint:
        state = torch.load(str(checkpoint), map_location=dev, weights_only=True)
        policy.load_state_dict(state["model"] if "model" in state else state)
    return policy, vocab, gd


class PolicyBot:
    """A policy as a player: ``act(game, pid)`` like the scripted bots, one decision at a time."""

    def __init__(self, policy, vocab, greedy: bool = False):
        self.policy, self.vocab, self.greedy = policy, vocab, greedy
        self.device = next(policy.parameters()).device

    def act(self, game, pid: int) -> int:
        import numpy as np
        import torch

        from jccgym.models import act
        from jccgym.tokens import encode_player

        ids = torch.tensor([encode_player(self.vocab, game, pid)], dtype=torch.long, device=self.device)
        mask = torch.from_numpy(np.asarray(game.mask(pid), dtype=bool)[None]).to(self.device)
        with torch.inference_mode():
            action, _logp, _value = act(self.policy, ids, torch.ones_like(ids), mask, greedy=self.greedy)
        return int(action[0])
