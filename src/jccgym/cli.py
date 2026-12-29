"""Command line: ``jccgym <command> [options] [config overrides]``.

Every command reads the composed configuration of ``configs/``; trailing ``key=value``,
``group=option`` and ``experiment=name`` arguments override it, for example::

    jccgym train-scorer experiment=smoke train.scorer.epochs=1
    jccgym report analysis.games=500 analysis.player=heuristic
"""

from __future__ import annotations

import argparse
import json
import sys
import time


def _cfg(args):
    from jccgym.config import load_config

    return load_config(list(args.overrides))


def _show(result) -> None:
    print(json.dumps(result, ensure_ascii=False, indent=1, default=str))


def cmd_config(args) -> int:
    from omegaconf import OmegaConf

    print(OmegaConf.to_yaml(_cfg(args), resolve=True))
    return 0


def cmd_status(args) -> int:
    from jccgym import runtime
    from jccgym.content.tools import coverage

    runtime.main(["status"])
    coverage()
    return 0


def cmd_play(args) -> int:
    """Play whole games with scripted players and report speed and placements."""
    from collections import defaultdict

    from jccgym.analysis.collect import collect_games

    cfg = _cfg(args)
    cfg.analysis.games, cfg.analysis.player = args.games, args.player
    t0 = time.perf_counter()
    games = collect_games(cfg)
    dt = time.perf_counter() - t0
    by_kind = defaultdict(list)
    for g in games:
        for kind, place in zip(g["kinds"], g["placements"]):
            by_kind[kind.split(":")[0]].append(place)
    fights = sum(len(rd["players"]) for g in games for rd in g["rounds"]) // 2
    print(f"{len(games)} games in {dt:.1f}s ({len(games) / dt:.1f} games/s on {cfg.analysis.workers} workers), {fights} player combats")
    for kind, places in sorted(by_kind.items()):
        print(f"  {kind}: average placement {sum(places) / len(places):.2f} over {len(places)} seats")
    return 0


def cmd_gen_fights(args) -> int:
    from jccgym.train import fights

    out = fights.generate(_cfg(args))
    out.pop("shards", None)
    _show(out)
    return 0


def cmd_train_scorer(args) -> int:
    from jccgym.train import scorer

    _show(scorer.train(_cfg(args)))
    return 0


def cmd_pretrain_policy(args) -> int:
    from jccgym.train import imitation

    _show(imitation.train(_cfg(args)))
    return 0


def cmd_train_policy(args) -> int:
    from jccgym.train import ppo

    _show(ppo.train(_cfg(args)))
    return 0


def cmd_eval_policy(args) -> int:
    """Play a checkpoint against scripted players and report how it places and what it does."""
    from jccgym.train import ppo

    cfg = _cfg(args)
    _show(ppo.evaluate(cfg, args.checkpoint or f"{cfg.train.ppo.out}/latest.pt", args.games, args.greedy))
    return 0


def cmd_report(args) -> int:
    from jccgym.analysis import report

    cfg = _cfg(args)
    rep = report.build(cfg, champions=args.champions.split(",") if args.champions else None)
    print(f"{rep['meta']['games']} games, {len(rep['tiers'])} lineups ranked, {len(rep['builds'])} champions with item tests "
          f"in {rep['meta']['seconds']:.0f}s -> {cfg.analysis.out}/report.md")  # fmt: skip
    return 0


def cmd_items(args) -> int:
    """Best items for one champion: controlled fights on a board from the logged games."""
    import random

    from jccgym.analysis import items as it
    from jccgym.analysis.collect import collect_games, load_games, save_games
    from jccgym.data import load_game_data
    from jccgym.envs.evaluator import FightEvaluator
    from jccgym.sim.engine import SimConfig

    cfg = _cfg(args)
    a = cfg.analysis
    gd = load_game_data(cfg.game.data, cfg.game.tables)
    from pathlib import Path

    cache = Path(a.out) / "games.jsonl.gz"
    if cache.is_file():
        games = load_games(cache)
    else:
        games = collect_games(cfg)
        save_games(games, cache)
    rng = random.Random(int(cfg.seed))
    ev = FightEvaluator(gd, SimConfig.from_config(cfg.sim), int(a.workers), cfg.game.data, cfg.game.tables)
    try:
        if args.components:
            board, field = it.context_and_field(games, args.champion, rng, int(a["items"].field))
            if board is None:
                print(f"no logged board fields {args.champion}")
                return 1
            _show(it.best_from_components(gd, ev, board, field, args.champion, args.components.split(","), int(a["items"].fights), rng, int(a["items"].star)))
        else:
            _show(it.best_builds(gd, ev, games, args.champion, a["items"], rng))
    finally:
        ev.close()
    return 0


def cmd_serve_scorer(args) -> int:
    """Run the vLLM server for the exported scorer in the foreground."""
    import subprocess

    from jccgym.runtime import stop_on_sigterm
    from jccgym.serve import scorer

    cfg = _cfg(args)
    cmd = scorer.vllm_command(cfg)
    print("starting:", " ".join(cmd[1:]), flush=True)
    stop_on_sigterm()
    proc = subprocess.Popen(cmd, env=scorer.vllm_env(cfg))
    try:
        return proc.wait()
    finally:  # stopping this command stops the server with it
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(30)
            except subprocess.TimeoutExpired:
                proc.kill()


def cmd_export_advisor(args) -> int:
    from jccgym.advisor.export import export

    _show(export(_cfg(args)))
    return 0


def cmd_content(args) -> int:
    from jccgym.content import tools

    return tools.main(list(args.overrides))


COMMANDS = {
    "config": (cmd_config, "print the composed configuration"),
    "status": (cmd_status, "GPUs, the process hook and content coverage"),
    "play": (cmd_play, "play whole games with scripted players (speed check)"),
    "gen-fights": (cmd_gen_fights, "simulate labelled board-versus-board fights for the scorer"),
    "train-scorer": (cmd_train_scorer, "train the board scorer (ModernBERT encoder by default)"),
    "pretrain-policy": (cmd_pretrain_policy, "teach the policy the scripted player's decisions before self-play"),
    "train-policy": (cmd_train_policy, "self-play PPO for the policy (ModernBERT decoder by default)"),
    "eval-policy": (cmd_eval_policy, "play a policy checkpoint against scripted players: placement, actions taken"),
    "report": (cmd_report, "lineup tiers, winners per stage, transitions and items"),
    "items": (cmd_items, "best items for one champion, optionally from given components"),
    "serve-scorer": (cmd_serve_scorer, "serve the exported scorer with vLLM"),
    "export-advisor": (cmd_export_advisor, "export decisions with measured option values for a Jev-style advisor (verl layout)"),
    "content": (cmd_content, "content tools: coverage, smoke, play, show (arguments are passed through)"),
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="jccgym", description="JinChanChan RL gym")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, (fn, text) in COMMANDS.items():
        p = sub.add_parser(name, help=text, description=text)
        if name == "play":
            p.add_argument("--games", type=int, default=64)
            p.add_argument("--player", default="heuristic", choices=["heuristic", "random"])
        if name == "eval-policy":
            p.add_argument("--checkpoint", default="", help="policy weights (default: <train.ppo.out>/latest.pt)")
            p.add_argument("--games", type=int, default=64)
            p.add_argument("--greedy", action="store_true", help="take the most likely action instead of sampling")
        if name == "report":
            p.add_argument("--champions", default="", help="comma-separated champions to run item tests for (default: all seen)")
        if name == "items":
            p.add_argument("champion")
            p.add_argument("--components", default="", help="comma-separated components at hand")
        p.add_argument("overrides", nargs=argparse.REMAINDER if name == "content" else "*", help="config overrides")
        p.set_defaults(fn=fn)
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(line_buffering=True)  # progress lines reach a log file as they are printed
    return int(args.fn(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
