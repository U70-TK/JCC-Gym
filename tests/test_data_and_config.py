from jccgym.config import load_config


def test_dataset_counts(gd):
    assert gd.patch == "19.2d"
    assert len(gd.roster) == 94
    assert len(gd.traits) == 49
    assert len(gd.augments) == 365
    assert len(gd.components) == 10
    assert len(gd.recipes) == 55  # every pair of components makes exactly one item


def test_shop_odds_sum_to_one(gd):
    for level in range(1, 11):
        assert abs(sum(gd.shop_odds(level)) - 1.0) < 1e-6


def test_item_slots(gd):
    assert gd.item("秘法手套").slots == 3
    assert not gd.can_hold(("秘法手套", "无尽之刃"))
    assert gd.can_hold(("无尽之刃", "无尽之刃", "巨人捕手"))


def test_config_composes_and_overrides():
    cfg = load_config([])
    assert cfg.choices["model/policy"] == "modernbert_decoder_small"
    assert list(cfg.runtime.gpus) == [4, 5, 6, 7]
    cfg = load_config(["experiment=smoke", "model/scorer=modernbert_base", "train.ppo.lr=5e-5"])
    assert cfg.choices["model/policy"] == "modernbert_decoder_tiny"
    assert cfg.choices["model/scorer"] == "modernbert_base"
    assert cfg.train.ppo.lr == 5e-5
    assert cfg.run_dir == "runs/smoke"
    scratch, tuned = load_config([]).train.ppo, load_config(["train/ppo=from_pretrained", "run_dir=runs/x"]).train.ppo
    assert scratch.init_from is None and scratch.gae_lambda_action == 1.0 and scratch.critic_warmup == 0
    assert tuned.init_from == "runs/x/imitation/policy.pt" and tuned.critic_warmup == 2 and tuned.gae_lambda_action == 0.9
    assert tuned.minibatch_size == scratch.minibatch_size  # everything not named is inherited


def test_gpu_rule_keeps_only_allowed(monkeypatch):
    from jccgym import _hook

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,5,1,7")
    assert _hook.restrict_gpus((4, 5, 6, 7)) == "5,7"
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    assert _hook.restrict_gpus((4, 5, 6, 7)) == "4,5,6,7"


def test_reward_tables_name_real_items(gd):
    """A misspelt item in a reward table used to become a random item; now it raises in the game."""
    from pathlib import Path

    import yaml

    from jccgym.game.rewards import ITEM_ALIASES
    from jccgym.runtime import repo_root

    named = gd.tables.get("named_loot", {})
    unknown = []

    def walk(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "item" and isinstance(value, str):
                    name = ITEM_ALIASES.get(value, value)
                    if name not in gd.item_by_name and name not in named and not name.isascii():
                        unknown.append(value)
                else:
                    walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    folder = Path(repo_root()) / "configs" / "game"
    for path in [folder / "tables.yaml", *sorted((folder / "tables").glob("*.yaml"))]:
        walk(yaml.safe_load(path.read_text(encoding="utf-8")))
    assert unknown == []


def test_memory_and_tracking_are_config_groups():
    from jccgym.tokens import TokenConfig

    cfg = load_config([])
    assert cfg.tokens.memory.enabled and cfg.tracking.backend == "wandb" and cfg.choices["tokens/memory"] == "default"
    off = load_config(["tokens/memory=off", "tracking=none", "tokens.memory.rounds=3"])
    assert not off.tokens.memory.enabled and off.tokens.memory.rounds == 3 and off.tracking.backend == "none"
    assert not TokenConfig.from_config(off.tokens).memory.enabled and TokenConfig.from_config(cfg.tokens).memory.rounds == cfg.tokens.memory.rounds
    assert load_config(["experiment=smoke"]).tracking.backend == "none"


def test_tracking_is_a_no_op_when_off(tmp_path):
    from jccgym import tracking

    for overrides in (["tracking=none"], []):  # the second relies on WANDB_MODE=disabled (tests/conftest.py)
        t = tracking.start(load_config(overrides + [f"run_dir={tmp_path}"]), "test", tmp_path)
        assert not t.on and t.url is None
        t.log({"a": 1.0}, step=0)
        t.summary({"b": 2})
        t.table("rows", [{"x": 1, "y": [1, 2]}])
        t.finish()
    assert not (tmp_path / "wandb").exists()
