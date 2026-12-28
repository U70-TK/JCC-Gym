"""Many games at once for self-play: worker processes step the games, the caller picks the actions.

Each worker holds several games. Seats are played by numbered policies (0 is the one being
trained) or by scripted players that act inside the worker. A *tick* is one round trip:

    batches = vec.recv()            # one dict per worker: every decision that is waiting
    vec.send(actions_per_worker)    # one action per waiting decision, same order

A batch holds, per waiting decision: ``seat`` (game serial * 8 + player, unique per worker),
``policy`` (which policy decides), ``tokens`` (left-padded ids), ``mask`` (legal actions, bits
packed), ``reward`` (what the seat earned since its previous decision); and per finished seat an
entry in ``ends`` (seat, final reward, placement). ``active`` turns false when the worker has
played all its games.
"""

from __future__ import annotations

import multiprocessing as mp
import random

import numpy as np

from jccgym.game import actions as A

MASK_BYTES = -(-A.N_ACTIONS // 8)


def unpack_mask(packed: np.ndarray) -> np.ndarray:
    return np.unpackbits(packed, axis=1)[:, : A.N_ACTIONS].astype(bool)


class _Slot:
    __slots__ = ("game", "serial", "ctrl", "ended", "pending", "kinds")

    def __init__(self, game, serial, ctrl, kinds):
        self.game, self.serial, self.ctrl, self.kinds = game, serial, ctrl, kinds
        self.ended: set[int] = set()
        self.pending = [0.0] * len(ctrl)


def _worker(conn, wid: int, init: dict) -> None:
    from jccgym.data import load_game_data
    from jccgym.envs.rewards import RewardConfig, RoundRewards
    from jccgym.game.bots import make_bot
    from jccgym.game.game import Game, GameRules
    from jccgym.sim.engine import SimConfig
    from jccgym.tokens import TokenConfig, Vocab, encode_player

    gd = load_game_data(init["data"], init["tables"])
    rules = GameRules.from_config({**init["rules"], "log_boards": bool(init.get("log_boards", False))})
    sim_cfg = SimConfig.from_config(init["sim"])
    vocab = Vocab(gd, TokenConfig.from_config(init["tokens"]))
    rr = RoundRewards(RewardConfig.from_config(init["reward"]))
    traits = [t.name for t in gd.traits if not t.unique]
    rng = random.Random(init.get("seed", 0) * 7919 + wid)
    slots: list[_Slot | None] = []
    state = {"remaining": 0, "serial": 0, "seats": {}, "seed": 0}
    ends: list[tuple[int, float, int]] = []
    finished: list[dict] = []
    waiting: list[tuple[_Slot, int]] = []

    def new_slot() -> _Slot:
        seats = state["seats"]
        order = list(range(rules.players))
        rng.shuffle(order)
        ctrl: list = [None] * rules.players
        kinds = [""] * rules.players
        n_learn, n_snap = int(seats.get("learner", 0)), int(seats.get("snapshot", 0))
        bots = seats.get("bots") or {"heuristic": 1.0}
        for k, pid in enumerate(order):
            if k < n_learn:
                ctrl[pid], kinds[pid] = 0, "learner"
            elif k < n_learn + n_snap:
                ctrl[pid], kinds[pid] = 1 + rng.randrange(max(1, int(seats.get("n_snap", 1)))), "snapshot"
            else:
                kind = rng.choices(list(bots), list(bots.values()))[0]
                target = rng.choice(traits) if kind == "heuristic" and rng.random() < 0.7 else None
                ctrl[pid], kinds[pid] = make_bot(kind, rng.getrandbits(30), target), kind
        state["serial"] += 1
        state["remaining"] -= 1
        game = Game(gd, rules, seed=state["seed"] + state["serial"] * 104729 + wid, sim_cfg=sim_cfg)
        return _Slot(game, state["serial"], ctrl, kinds)

    def advance(slot: _Slot) -> bool:
        """Play scripted seats and finished rounds until a policy seat must decide. False when the game is over."""
        g = slot.game
        while not g.done:
            for p in g.players:
                bot = slot.ctrl[p.pid]
                if isinstance(bot, int) or not p.alive:
                    continue
                guard = 0
                while not p.passed and not g.done:
                    g.act(p.pid, bot.act(g, p.pid))
                    guard += 1
                    if guard > 120:
                        p.passed = True
            if not g.all_passed():
                return True
            rr.before(g)
            g.resolve_round()
            for pid, (r, ended) in rr.after(g).items():
                if isinstance(slot.ctrl[pid], int) and pid not in slot.ended:
                    slot.pending[pid] += r
                    if ended:
                        ends.append((slot.serial * 8 + pid, slot.pending[pid], g.players[pid].placement))
                        slot.ended.add(pid)
        finished.append({"placements": g.placements(), "kinds": slot.kinds, "rounds": g.label(), "fights": g.fights,
                         "log": g.log if rules.log_boards else None})  # fmt: skip
        return False

    def collect() -> dict:
        waiting.clear()
        seqs, masks, seat, policy, reward, rounds = [], [], [], [], [], []
        for i, slot in enumerate(slots):
            while slot is not None and not advance(slot):
                slot = slots[i] = new_slot() if state["remaining"] > 0 else None
            if slot is None:
                continue
            g = slot.game
            for p in g.players:
                c = slot.ctrl[p.pid]
                if isinstance(c, int) and p.alive and not p.passed:
                    waiting.append((slot, p.pid))
                    seqs.append(encode_player(vocab, g, p.pid))
                    masks.append(g.mask(p.pid))
                    seat.append(slot.serial * 8 + p.pid)
                    policy.append(c)
                    reward.append(slot.pending[p.pid])
                    rounds.append(g.stage * 16 + g.round)
                    slot.pending[p.pid] = 0.0
        n = len(seqs)
        width = max((len(s) for s in seqs), default=1)
        tokens = np.zeros((n, width), dtype=np.int16)
        for k, s in enumerate(seqs):
            tokens[k, width - len(s) :] = s
        out = {
            "seat": np.asarray(seat, dtype=np.int64), "policy": np.asarray(policy, dtype=np.int8), "tokens": tokens,
            "mask": np.packbits(np.asarray(masks, dtype=bool).reshape(n, A.N_ACTIONS), axis=1) if n else np.zeros((0, MASK_BYTES), np.uint8),
            "reward": np.asarray(reward, dtype=np.float32), "round": np.asarray(rounds, dtype=np.int16), "ends": list(ends), "games": list(finished),
            "active": any(s is not None for s in slots),
        }  # fmt: skip
        ends.clear()
        finished.clear()
        return out

    while True:
        msg = conn.recv()
        if msg[0] == "start":
            _tag, n_games, parallel, seats, seed = msg
            state.update(remaining=int(n_games), seats=seats, seed=int(seed))
            slots[:] = [new_slot() for _ in range(min(int(parallel), int(n_games)))]
            conn.send(collect())
        elif msg[0] == "step":
            for (slot, pid), action in zip(waiting, msg[1]):
                slot.game.act(pid, int(action))
            conn.send(collect())
        else:
            conn.close()
            return


class VecGames:
    """A pool of game workers. See the module docstring for the protocol."""

    def __init__(self, n_workers: int, init: dict):
        ctx = mp.get_context("spawn")
        self.conns, self.procs = [], []
        for wid in range(n_workers):
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=_worker, args=(child, wid + int(init.get("worker_offset", 0)), init), daemon=True)
            proc.start()
            child.close()
            self.conns.append(parent)
            self.procs.append(proc)

    def start(self, n_games: int, parallel: int, seats: dict, seed: int) -> None:
        n = len(self.conns)
        share = [n_games // n + (1 if i < n_games % n else 0) for i in range(n)]
        for conn, games in zip(self.conns, share):
            conn.send(("start", games, parallel, seats, seed))

    def recv(self) -> list[dict]:
        return [conn.recv() for conn in self.conns]

    def send(self, actions: list[np.ndarray]) -> None:
        for conn, a in zip(self.conns, actions):
            conn.send(("step", a))

    def close(self) -> None:
        for conn in self.conns:
            try:
                conn.send(("close",))
            except (BrokenPipeError, OSError):
                pass
        for proc in self.procs:
            proc.join(timeout=5)
            if proc.is_alive():
                proc.terminate()
