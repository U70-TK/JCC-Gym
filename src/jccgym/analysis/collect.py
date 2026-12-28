"""Play the games a report is built from and keep every player combat of every player."""

from __future__ import annotations

import gzip
import json
import multiprocessing as mp
import random
from pathlib import Path


def compact(game, kinds: list[str] | None = None, seed: int = 0) -> dict:
    """What the analysis needs of a finished game, as plain data."""
    rounds = []
    for rec in game.log if hasattr(game, "log") else game:
        if rec.kind != "pvp":
            continue
        rounds.append({"stage": rec.stage, "round": rec.round, "players": [
            {"pid": s["pid"], "result": s["result"], "hp": round(s["hp"], 1), "level": s["level"], "gold": int(s["gold"]),
             "lost": round(s["damage_taken"], 1), "traits": s["traits"], "augments": s["augments"],
             "board": [[u["key"], u["star"], u["items"], u["hex"], round(u["damage"]), round(u["taken"])] for u in s["board"]]}
            for s in rec.players]})  # fmt: skip
    return {"seed": seed, "placements": game.placements() if hasattr(game, "placements") else None, "kinds": kinds, "rounds": rounds}


def seat_bots(gd, player: str, seed: int, n: int) -> tuple[list, list[str]]:
    """The scripted players of one game and their labels. Most heuristic players aim for one trait."""
    from jccgym.game.bots import make_bot

    rng = random.Random(seed)
    traits = [t.name for t in gd.traits if not t.unique]
    kinds, bots = [], []
    for i in range(n):
        target = rng.choice(traits) if player == "heuristic" and rng.random() < 0.8 else None
        bots.append(make_bot(player, seed * 8 + i, target))
        kinds.append(f"{player}:{target or 'free'}")
    return bots, kinds


def _bot_game(args) -> dict:
    seed, cfg = args
    from jccgym.data import load_game_data
    from jccgym.game.bots import play_bot_game
    from jccgym.game.game import GameRules
    from jccgym.sim.engine import SimConfig

    gd = load_game_data(cfg["data"], cfg["tables"])
    rules = GameRules.from_config({**cfg["rules"], "log_boards": True})
    bots, kinds = seat_bots(gd, cfg["player"], seed, rules.players)
    game = play_bot_game(gd, bots, seed=seed, rules=rules, sim_cfg=SimConfig.from_config(cfg["sim"]))
    return compact(game, kinds, seed)


def _policy_games(cfg, n_games: int) -> list[dict]:
    """Games in which a trained policy plays all eight seats."""
    import torch
    from omegaconf import OmegaConf

    from jccgym.data import load_game_data
    from jccgym.envs.vec import VecGames
    from jccgym.models import build_policy
    from jccgym.runtime import select_gpus
    from jccgym.tokens import TokenConfig, Vocab
    from jccgym.train import ppo

    select_gpus(list(cfg.runtime.gpus), max_count=1)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cfg_dict = OmegaConf.to_container(cfg, resolve=True)
    gd = load_game_data(cfg.game.data, cfg.game.tables)
    vocab = Vocab(gd, TokenConfig.from_config(cfg.tokens))
    policy = build_policy(cfg.model.policy, vocab).to(device).eval()
    state = torch.load(str(cfg.analysis.policy_checkpoint), map_location=device, weights_only=True)
    policy.load_state_dict(state["model"] if isinstance(state, dict) and "model" in state else state)
    vec = VecGames(int(cfg.analysis.workers), ppo.worker_init(cfg_dict, int(cfg.seed) + 17, log_boards=True))
    try:
        amp = ppo.amp_dtype_of(cfg.runtime.mixed_precision) if device.type == "cuda" else None
        data = ppo.collect(vec, [policy], n_games, int(cfg.train.ppo.envs_per_worker), {"learner": int(cfg.game.rules.players), "snapshot": 0},
                           int(cfg.seed) + 17, device, amp, int(cfg.train.ppo.inference_batch), 1.0, 1.0)  # fmt: skip
    finally:
        vec.close()

    class _Done:
        def __init__(self, g):
            self.log, self._p = g["log"], g["placements"]

        def placements(self):
            return self._p

    return [compact(_Done(g), g["kinds"], i) for i, g in enumerate(data["games"])]


def collect_games(cfg) -> list[dict]:
    """Play ``cfg.analysis.games`` games with ``cfg.analysis.player`` and return their records."""
    from omegaconf import OmegaConf

    a = cfg.analysis
    if a.player == "policy":
        return _policy_games(cfg, int(a.games))
    job = {"data": cfg.game.data, "tables": cfg.game.tables, "rules": OmegaConf.to_container(cfg.game.rules, resolve=True),
           "sim": OmegaConf.to_container(cfg.sim, resolve=True), "player": str(a.player)}  # fmt: skip
    jobs = [(int(cfg.seed) * 1_000_003 + i, job) for i in range(int(a.games))]
    workers = max(1, min(int(a.workers), len(jobs)))
    if workers == 1:
        return [_bot_game(j) for j in jobs]
    with mp.get_context("spawn").Pool(workers) as pool:
        return pool.map(_bot_game, jobs, chunksize=max(1, len(jobs) // (workers * 8)))


def save_games(games: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        for g in games:
            fh.write(json.dumps(g, ensure_ascii=False) + "\n")


def load_games(path: str | Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
