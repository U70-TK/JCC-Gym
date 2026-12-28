"""Labelled fights for the board scorer.

Boards come from two sources: the fights of scripted-player games (boards a real game produces,
with their traits, items and augments) and random boards sized by level (rare units and items).
Every pair is fought ``fights_per_pair`` times; the label is the average outcome for side A. Each
pair is stored in both orders, so the scorer sees no side bias.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import random
import time
from pathlib import Path

import numpy as np

from jccgym.envs.evaluator import fight_stats, spec_to_json
from jccgym.envs.lineup_env import random_board
from jccgym.game.bots import make_bot, play_bot_game
from jccgym.game.game import GameRules
from jccgym.sim.engine import Combat, SimConfig
from jccgym.tokens import TokenConfig, Vocab, encode_duel, pad_right

LEVEL_BY_STAGE = {1: (2, 3), 2: (3, 5), 3: (5, 7), 4: (6, 8), 5: (7, 9), 6: (8, 10), 7: (8, 10)}


def game_boards(gd, seed: int, bot: str, rules: GameRules, sim_cfg: SimConfig, traits: list[str]) -> list:
    """Play one scripted game and return the (board, board) pairs of its player combats."""
    pairs: list = []

    def fight(game, t0, t1, fight_seed):
        pairs.append((t0, t1))
        return Combat(gd, t0, t1, seed=fight_seed, cfg=sim_cfg, registry=game.reg).run()

    rng = random.Random(seed)
    bots = [make_bot(bot, seed * 8 + i, target=rng.choice(traits) if bot == "heuristic" and rng.random() < 0.7 else None) for i in range(rules.players)]
    play_bot_game(gd, bots, seed=seed, rules=rules, sim_cfg=sim_cfg, fight=fight)
    return pairs


def _shard(args) -> dict:
    index, n_pairs, seed, cfg = args
    from jccgym.data import load_game_data

    gd = load_game_data(cfg["data"], cfg["tables"])
    sim_cfg = SimConfig.from_config(cfg["sim"])
    rules = GameRules.from_config({**cfg["rules"], "log_boards": False})
    vocab = Vocab(gd, TokenConfig.from_config(cfg["tokens"]))
    rng = random.Random(seed)
    traits = [t.name for t in gd.traits if not t.unique]
    pairs: list = []
    n_game = int(n_pairs * cfg["from_games"])
    game_seed = seed * 1000
    by_stage: dict[int, list] = {}
    while len(pairs) < n_game:
        got = game_boards(gd, game_seed, cfg["bot"], rules, sim_cfg, traits)
        game_seed += 1
        for a, b in got:
            by_stage.setdefault(a.stage, []).append(a)
            by_stage.setdefault(b.stage, []).append(b)
        pairs.extend(got)
    pairs = pairs[:n_game]
    # boards of the same stage that never met in their games
    for _ in range((n_pairs - len(pairs)) // 2):
        stage = rng.choice(list(by_stage)) if by_stage else 3
        pool = by_stage.get(stage, [])
        if len(pool) >= 2:
            pairs.append(tuple(rng.sample(pool, 2)))
    while len(pairs) < n_pairs:
        stage = rng.randint(2, 6)
        lo, hi = LEVEL_BY_STAGE[stage]
        pairs.append((random_board(gd, rng, rng.randint(lo, hi), stage), random_board(gd, rng, rng.randint(lo, hi), stage)))
    limit = sim_cfg.combat_seconds + sim_cfg.overtime_seconds
    seqs, labels, specs = [], [], []
    for a, b in pairs:
        st = fight_stats(gd, a, b, [rng.getrandbits(30) for _ in range(cfg["fights_per_pair"])], sim_cfg)
        ta = st.as_targets(limit)
        seqs.append(encode_duel(vocab, a, b))
        labels.append(ta)
        seqs.append(encode_duel(vocab, b, a))
        labels.append([1.0 - ta[0], ta[2], ta[1], ta[3]])
        specs.append(json.dumps([spec_to_json(a), spec_to_json(b)], ensure_ascii=False))
    ids, _attn = pad_right(seqs, vocab.cfg.duel_max_len)
    out = Path(cfg["out"])
    path = out / f"shard_{index:05d}.npz"
    np.savez_compressed(path, input_ids=ids.astype(np.int16), labels=np.asarray(labels, dtype=np.float32), specs=np.asarray(specs, dtype=object))
    lab = np.asarray(labels)
    return {"path": str(path), "rows": len(seqs), "mean_win": float(lab[:, 0].mean()), "mean_len": float((ids != 0).sum(1).mean()), "decisive": float(((lab[:, 0] == 0) | (lab[:, 0] == 1)).mean())}


def generate(cfg) -> dict:
    """Produce the fight dataset described by ``cfg.datagen.fights``. Returns a summary."""
    from omegaconf import OmegaConf

    d = cfg.datagen.fights
    out = Path(d.out)
    out.mkdir(parents=True, exist_ok=True)
    job = {
        "data": cfg.game.data, "tables": cfg.game.tables, "sim": OmegaConf.to_container(cfg.sim, resolve=True),
        "rules": OmegaConf.to_container(cfg.game.rules, resolve=True), "tokens": OmegaConf.to_container(cfg.tokens, resolve=True),
        "from_games": float(d.from_games), "bot": d.bot, "fights_per_pair": int(d.fights_per_pair), "out": str(out),
    }  # fmt: skip
    n_shards = max(1, -(-int(d.pairs) // int(d.shard_size)))
    per = -(-int(d.pairs) // n_shards)
    jobs = [(i, per, int(cfg.seed) * 100003 + i, job) for i in range(n_shards)]
    t0 = time.perf_counter()
    workers = max(1, min(int(d.workers), n_shards))
    if workers == 1:
        shards = [_shard(j) for j in jobs]
    else:
        with mp.get_context("spawn").Pool(workers) as pool:
            shards = pool.map(_shard, jobs, chunksize=1)
    summary = {
        "rows": sum(s["rows"] for s in shards), "pairs": sum(s["rows"] for s in shards) // 2, "shards": [s["path"] for s in shards],
        "seconds": time.perf_counter() - t0, "mean_tokens": float(np.mean([s["mean_len"] for s in shards])),
        "decisive_share": float(np.mean([s["decisive"] for s in shards])), "targets": ["win", "own_left", "enemy_left", "duration"],
        "max_len": int(cfg.tokens.duel_max_len),
    }  # fmt: skip
    with open(out / "index.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    return summary


def load(folder: str | Path) -> tuple[np.ndarray, np.ndarray, dict]:
    """All shards of a fight dataset as ``(input_ids, labels, index)``."""
    folder = Path(folder)
    with open(folder / "index.json", encoding="utf-8") as fh:
        index = json.load(fh)
    ids, labels = [], []
    for path in index["shards"]:
        with np.load(path, allow_pickle=True) as z:
            ids.append(z["input_ids"])
            labels.append(z["labels"])
    return np.concatenate(ids), np.concatenate(labels), index
