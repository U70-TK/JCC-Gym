"""Self-play PPO for the game-playing policy.

One learner process trains on one GPU; actor processes, one per remaining GPU, play whole games
with batched policy inference and send the decisions back. The loss is TorchRL's ``ClipPPOLoss``
over a masked categorical action distribution, advantages come from TorchRL's vectorised GAE, and
an auxiliary head learns the final placement.

In each game, ``selfplay.learner_seats`` seats are played by the current policy (these are the
ones trained on), ``snapshot_seats`` by earlier versions from a pool, and the rest by scripted
players, so the policy keeps meeting more than its latest self.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from jccgym.game import actions as A

PLACEMENTS = 8


# ---------------------------------------------------------------------------- collection (actor side)
def _unpack(packed: torch.Tensor) -> torch.Tensor:
    shifts = torch.arange(7, -1, -1, device=packed.device, dtype=torch.uint8)
    bits = (packed.unsqueeze(-1) >> shifts) & 1
    return bits.reshape(packed.shape[0], -1)[:, : A.N_ACTIONS].bool()


def _widen(tokens: np.ndarray, width: int) -> np.ndarray:
    if tokens.shape[1] == width:
        return tokens
    out = np.zeros((tokens.shape[0], width), dtype=tokens.dtype)
    out[:, width - tokens.shape[1] :] = tokens
    return out


def collect(vec, policies: list[nn.Module], n_games: int, parallel: int, seats: dict, seed: int, device, amp_dtype, batch: int, gamma: float, lam: float,
            lam_action: float = 1.0, greedy: bool = False) -> dict:  # fmt: skip
    """Play ``n_games`` games and return the learner seats' decisions with advantages.

    ``gamma`` and ``lam`` apply once per round, not per decision: a player takes a few dozen
    actions in a round, and discounting each of them would hide the end of the game from all
    but its last rounds.

    ``lam_action`` is the GAE lambda between two decisions of the same round. At 1 every action
    of a round is credited with everything that follows it, which is unbiased and noisy; below 1
    an action is credited more with the change in value it caused itself, which needs a critic
    that can be trusted. Nothing is discounted inside a round either way.
    """
    from torchrl.objectives.value.functional import vec_generalized_advantage_estimate

    from jccgym.models import act

    vec.start(n_games, parallel, seats, seed)
    tok, msk, acts, logps, vals, rews, dones, stream, bound = [], [], [], [], [], [], [], [], []
    last: dict[tuple[int, int], int] = {}
    last_round: dict[tuple[int, int], int] = {}
    order: dict[tuple[int, int], list[int]] = {}
    place: dict[tuple[int, int], int] = {}
    games: list[dict] = []
    decisions = 0
    t0 = time.perf_counter()
    batches = vec.recv()
    while True:
        for w, b in enumerate(batches):
            for seat, r, placement in b["ends"]:
                key = (w, int(seat))
                if key in last:
                    rews[last[key]] += r
                    dones[last[key]] = True
                    place[key] = placement
            games.extend(b["games"])
        if not any(b["active"] for b in batches):
            break
        sizes = [len(b["seat"]) for b in batches]
        total = sum(sizes)
        out_actions = np.zeros(total, dtype=np.int64)
        if total:
            width = max(b["tokens"].shape[1] for b in batches if len(b["seat"]))
            tokens = np.concatenate([_widen(b["tokens"], width) for b in batches if len(b["seat"])])
            packed = np.concatenate([b["mask"] for b in batches])
            policy = np.concatenate([b["policy"] for b in batches])
            reward = np.concatenate([b["reward"] for b in batches])
            rounds = np.concatenate([b["round"] for b in batches])
            seat = np.concatenate([b["seat"] for b in batches])
            worker = np.concatenate([np.full(n, w) for w, n in enumerate(sizes)])
            logp = np.zeros(total, dtype=np.float32)
            value = np.zeros(total, dtype=np.float32)
            for pi in np.unique(policy):
                rows = np.flatnonzero(policy == pi)
                model = policies[min(int(pi), len(policies) - 1)]
                for lo in range(0, len(rows), batch):
                    idx = rows[lo : lo + batch]
                    ids = torch.from_numpy(tokens[idx].astype(np.int64)).to(device)
                    mask = _unpack(torch.from_numpy(packed[idx]).to(device))
                    with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                        a, lp, v = act(model, ids, ids != 0, mask, greedy=greedy)
                    out_actions[idx] = a.cpu().numpy()
                    logp[idx] = lp.float().cpu().numpy()
                    value[idx] = v.float().cpu().numpy()
            decisions += total
            for i in np.flatnonzero(policy == 0):
                key = (int(worker[i]), int(seat[i]))
                if key in last:
                    rews[last[key]] += float(reward[i])
                    if last_round[key] != int(rounds[i]):
                        bound[last[key]] = True  # that decision was the seat's last of its round
                n = len(acts)
                last[key] = n
                last_round[key] = int(rounds[i])
                bound.append(False)
                order.setdefault(key, []).append(n)
                tok.append(tokens[i])
                msk.append(packed[i])
                acts.append(int(out_actions[i]))
                logps.append(float(logp[i]))
                vals.append(float(value[i]))
                rews.append(0.0)
                dones.append(False)
                stream.append(key)
        offsets = np.cumsum([0] + sizes)
        vec.send([out_actions[offsets[w] : offsets[w + 1]] for w in range(len(batches))])
        batches = vec.recv()
    n = len(acts)
    seconds = time.perf_counter() - t0
    if n == 0:
        return {"n": 0, "games": games, "decisions": decisions, "seconds": seconds}
    # advantages per stream (one seat of one game), padded to a rectangle
    keys = list(order)
    T = max(len(v) for v in order.values())
    S = len(keys)
    val_m = torch.zeros(S, T, 1)
    rew_m = torch.zeros(S, T, 1)
    done_m = torch.ones(S, T, 1, dtype=torch.bool)
    end_m = torch.zeros(S, T, 1, dtype=torch.bool)  # last decision of a round
    index = torch.full((S, T), -1, dtype=torch.long)
    vals_t, rews_t, bound_t = torch.tensor(vals), torch.tensor(rews), torch.tensor(bound)
    for s, key in enumerate(keys):
        idx = torch.tensor(order[key])
        k = len(idx)
        val_m[s, :k, 0] = vals_t[idx]
        rew_m[s, :k, 0] = rews_t[idx]
        end_m[s, :k, 0] = bound_t[idx]
        done_m[s, : k - 1, 0] = False
        index[s, :k] = idx
    next_val = torch.cat([val_m[:, 1:], torch.zeros(S, 1, 1)], dim=1)
    ones = torch.ones(S, T, 1)
    gamma_m = torch.where(end_m, ones * gamma, ones)
    lam_m = torch.where(end_m, ones * lam, ones * lam_action)
    adv_m, target_m = vec_generalized_advantage_estimate(gamma_m, lam_m, val_m, next_val, rew_m, done_m, done_m, time_dim=-2)
    adv = torch.zeros(n)
    target = torch.zeros(n)
    sel = index >= 0
    adv[index[sel]] = adv_m[..., 0][sel]
    target[index[sel]] = target_m[..., 0][sel]
    width = max(len(t) for t in tok)
    tokens = np.zeros((n, width), dtype=np.int16)
    for i, t in enumerate(tok):
        tokens[i, width - len(t) :] = t
    unfinished = sum(1 for key in keys if key not in place)
    return {
        "n": n, "tokens": tokens, "mask": np.stack(msk), "action": np.asarray(acts, dtype=np.int64), "logp": np.asarray(logps, dtype=np.float32),
        "value": np.asarray(vals, dtype=np.float32), "advantage": adv.numpy(), "target": target.numpy(),
        "placement": np.asarray([place.get(k, PLACEMENTS) - 1 for k in stream], dtype=np.int64), "games": games, "decisions": decisions,
        "seconds": seconds, "streams": S, "unfinished": unfinished, "episode_return": float(np.mean([rews_t[torch.tensor(order[k])].sum().item() for k in keys])),
    }  # fmt: skip


def worker_init(cfg_dict: dict, seed: int, offset: int = 0, log_boards: bool = False) -> dict:
    return {"data": cfg_dict["game"]["data"], "tables": cfg_dict["game"]["tables"], "rules": cfg_dict["game"]["rules"], "sim": cfg_dict["sim"],
            "tokens": cfg_dict["tokens"], "reward": cfg_dict["env"]["game"]["reward"], "seed": seed, "worker_offset": offset, "log_boards": log_boards}  # fmt: skip


def amp_dtype_of(name: str):
    return {"bf16": torch.bfloat16, "fp16": torch.float16}.get(name)


def _actor(conn, gpu: int | None, cfg_dict: dict, n_workers: int, actor_id: int) -> None:
    """Actor process: owns game workers and one GPU; plays games on request."""
    from jccgym.runtime import select_gpus, stop_on_sigterm

    stop_on_sigterm()
    if gpu is not None:
        select_gpus([gpu])
    from jccgym.data import load_game_data
    from jccgym.envs.vec import VecGames
    from jccgym.models import build_policy
    from jccgym.tokens import TokenConfig, Vocab

    torch.set_num_threads(int(cfg_dict["runtime"]["torch_threads"]))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    gd = load_game_data(cfg_dict["game"]["data"], cfg_dict["game"]["tables"])
    vocab = Vocab(gd, TokenConfig.from_config(cfg_dict["tokens"]))
    models: list[nn.Module] = []
    vec = VecGames(n_workers, worker_init(cfg_dict, int(cfg_dict["seed"]), offset=actor_id * 1000))
    ppo = cfg_dict["train"]["ppo"]
    amp = amp_dtype_of(cfg_dict["runtime"]["mixed_precision"]) if device.type == "cuda" else None
    try:
        while True:
            try:
                msg = conn.recv()
            except EOFError:  # the trainer is gone
                break
            if msg[0] != "collect":
                break
            _tag, paths, n_games, seats, seed = msg
            while len(models) < len(paths):
                models.append(build_policy(cfg_dict["model"]["policy"], vocab).to(device).eval())
            for model, path in zip(models, paths):
                model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
            data = collect(vec, models[: len(paths)], n_games, int(ppo["envs_per_worker"]), seats, seed, device, amp, int(ppo["inference_batch"]),
                           float(ppo["gamma"]), float(ppo["gae_lambda"]), float(ppo.get("gae_lambda_action", 1.0)))  # fmt: skip
            conn.send(data)
    finally:
        vec.close()
        conn.close()


# ---------------------------------------------------------------------------- learning
class _ActionHead(nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.policy = [policy]  # not registered: the loss must not treat the trunk as head parameters

    def forward(self, hidden):
        return self.policy[0].action_logits(hidden).float()


class _ValueHead(nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.policy = [policy]

    def forward(self, hidden):
        return self.policy[0].value(hidden).float().unsqueeze(-1)


def make_loss(policy: nn.Module, ppo):
    """TorchRL's clipped PPO objective over heads that read the trunk's output from ``hidden``."""
    from tensordict.nn import TensorDictModule
    from torchrl.modules import MaskedCategorical, ProbabilisticActor, ValueOperator
    from torchrl.objectives import ClipPPOLoss

    actor = ProbabilisticActor(
        TensorDictModule(_ActionHead(policy), in_keys=["hidden"], out_keys=["logits"]),
        in_keys={"logits": "logits", "mask": "action_mask"}, distribution_class=MaskedCategorical, return_log_prob=True,
    )  # fmt: skip
    critic = ValueOperator(_ValueHead(policy), in_keys=["hidden"])
    return ClipPPOLoss(actor, critic, clip_epsilon=float(ppo.clip_epsilon), entropy_coeff=float(ppo.entropy_coef), critic_coeff=float(ppo.value_coef),
                       normalize_advantage=bool(ppo.normalize_advantage), loss_critic_type="smooth_l1")  # fmt: skip


def update(policy: nn.Module, loss_module, optimizer, data: dict, ppo, device, amp, critic_only: bool = False) -> dict:
    """One PPO update over the collected decisions. Returns the mean of each logged quantity.

    ``critic_only`` trains the value and placement heads on a frozen trunk and leaves the policy
    untouched: a policy that starts from imitation has a critic that describes its teacher's
    games, and advantages taken from it would push the policy around at random.

    ``planned`` and ``stopped_early`` in the result say how much of the data the update used:
    it stops once the policy has drifted ``target_kl`` from the one that played the games.
    """
    from tensordict import TensorDict

    n = data["n"]
    tokens = torch.from_numpy(data["tokens"].astype(np.int64))
    packed = torch.from_numpy(data["mask"])
    cols = {k: torch.from_numpy(data[k]) for k in ("action", "logp", "value", "advantage", "target", "placement")}
    logs: dict[str, list[float]] = {}
    lp_key = loss_module.tensor_keys.sample_log_prob
    policy.train()
    target_kl = 0.0 if critic_only else float(ppo.get("target_kl", 0) or 0)
    stop = False
    planned = int(ppo.epochs) * max(1, -(-n // int(ppo.minibatch_size)))
    for _ in range(int(ppo.epochs)):
        if stop:
            break
        perm = torch.randperm(n)
        for lo in range(0, n, int(ppo.minibatch_size)):
            idx = perm[lo : lo + int(ppo.minibatch_size)]
            if len(idx) < 2:
                continue
            ids = tokens[idx].to(device)
            with torch.set_grad_enabled(not critic_only), torch.autocast(device.type, dtype=amp, enabled=amp is not None):
                hidden = policy.trunk(ids, ids != 0)
            hidden = hidden.float()
            td = TensorDict({
                "hidden": hidden, "action_mask": _unpack(packed[idx].to(device)), "action": cols["action"][idx].to(device),
                lp_key: cols["logp"][idx].to(device), "advantage": cols["advantage"][idx].to(device).unsqueeze(-1),
                "value_target": cols["target"][idx].to(device).unsqueeze(-1), "state_value": cols["value"][idx].to(device).unsqueeze(-1),
            }, batch_size=[len(idx)])  # fmt: skip
            out = loss_module(td)
            place = cols["placement"][idx].to(device)
            aux = nn.functional.cross_entropy(policy.placement_logits(hidden).float(), place)
            loss = out["loss_critic"] + float(ppo.placement_coef) * aux
            if not critic_only:
                loss = loss + out["loss_objective"] + out["loss_entropy"]
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad = nn.utils.clip_grad_norm_(policy.parameters(), float(ppo.max_grad_norm))
            optimizer.step()
            for k in ("loss_objective", "loss_critic", "entropy", "kl_approx", "clip_fraction", "explained_variance"):
                if k in out.keys():
                    logs.setdefault(k, []).append(float(out[k].detach().mean()))
            logs.setdefault("loss_placement", []).append(float(aux.detach()))
            logs.setdefault("grad_norm", []).append(float(grad))
            recent = logs.get("kl_approx", [])[-8:]
            if target_kl and len(recent) == 8 and float(np.mean(recent)) > target_kl:
                stop = True  # the policy has moved far enough from the one that played these games
                break
    policy.eval()
    out_logs = {k: float(np.mean(v)) for k, v in logs.items()}
    out_logs["minibatches"] = float(len(logs.get("grad_norm", [])))
    out_logs["planned"] = float(planned)
    out_logs["stopped_early"] = float(stop)
    out_logs["kl_last"] = float(np.mean(logs.get("kl_approx", [0.0])[-8:]))
    return out_logs


def next_lr(lr: float, stats: dict, ppo) -> float:
    """The learning rate of the next iteration, from how the last update went.

    An update that hit the KL stop before using most of its data took steps that were too
    large: halve the rate. One that used everything and ended well inside the target can take
    larger steps. Without this a rate that is a little too high wastes nearly every game played:
    the stop fires after a handful of minibatches.
    """
    target = float(ppo.get("target_kl", 0) or 0)
    if not bool(ppo.get("adaptive_lr", False)) or target <= 0:
        return lr
    used = stats["minibatches"] / max(1.0, stats["planned"])
    if stats["stopped_early"] and used < 0.8:
        lr *= 0.5
    elif not stats["stopped_early"] and stats["kl_last"] < 0.5 * target:
        lr *= 1.25
    return float(min(float(ppo.lr_max), max(float(ppo.lr_min), lr)))


_KIND = [A.decode(a)[0] for a in range(A.N_ACTIONS)]
KINDS = tuple(dict.fromkeys(_KIND))


def describe_decisions(data: dict) -> dict:
    """What the learner did and saw this iteration: share of each kind of action, length of its input."""
    kinds = np.asarray([KINDS.index(k) for k in _KIND])[data["action"]]
    share = np.bincount(kinds, minlength=len(KINDS)) / max(1, len(kinds))
    lengths = (data["tokens"] != 0).sum(1)
    return {**{f"share_{k}": float(s) for k, s in zip(KINDS, share)}, "tokens_mean": float(lengths.mean()), "tokens_max": int(lengths.max())}


def chart_names(row: dict) -> dict:
    """The metrics of one iteration under the section names of the tracking UI."""
    out = {}
    for k, v in row.items():
        if not isinstance(v, (int, float)) or k == "iteration":
            continue
        if k.startswith("placement_") or k in ("learner_top4", "learner_first", "episode_return"):
            out[f"play/{k}"] = v
        elif k.startswith("share_"):
            out[f"actions/{k[6:]}"] = v
        elif k.endswith("_seconds") or k == "decisions_per_second":
            out[f"speed/{k}"] = v
        elif k in ("games", "decisions", "learner_decisions", "unfinished_streams", "tokens_mean", "tokens_max", "games_total", "decisions_total"):
            out[f"data/{k}"] = v
        else:
            out[f"ppo/{k}"] = v
    return out


def load_weights(policy: nn.Module, state: dict, source) -> None:
    """Load a state dict; a checkpoint made with another token set gets an error that says so."""
    try:
        policy.load_state_dict(state["model"] if "model" in state else state)
    except RuntimeError as e:
        if "size mismatch" in str(e):
            raise RuntimeError(f"{source} does not fit this configuration: it was trained with a different vocabulary or model size. "
                               "A checkpoint from before memory was added needs `tokens/memory=off`.") from e  # fmt: skip
        raise


def summarize_games(games: list[dict]) -> dict:
    by_kind: dict[str, list[int]] = {}
    for g in games:
        for kind, placement in zip(g["kinds"], g["placements"]):
            by_kind.setdefault(kind, []).append(placement)
    out = {f"placement_{k}": float(np.mean(v)) for k, v in sorted(by_kind.items())}
    if "learner" in by_kind:
        out["learner_top4"] = float(np.mean([p <= 4 for p in by_kind["learner"]]))
        out["learner_first"] = float(np.mean([p == 1 for p in by_kind["learner"]]))
    return out


def evaluate(cfg, checkpoint, games: int = 64, greedy: bool = False, seed: int = 4242) -> dict:
    """How a checkpoint fares: it plays ``selfplay.learner_seats`` seats of each game, scripted players the rest.

    Returns the average placement of each kind of seat, the policy's top-four and first-place
    rates, the share of each kind of action it took and the length of its input.
    """
    from omegaconf import OmegaConf

    from jccgym.data import load_game_data
    from jccgym.envs.vec import VecGames
    from jccgym.models import build_policy
    from jccgym.runtime import select_gpus
    from jccgym.tokens import TokenConfig, Vocab

    select_gpus(list(cfg.runtime.gpus), max_count=1)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cfg_dict = OmegaConf.to_container(cfg, resolve=True)
    gd = load_game_data(cfg.game.data, cfg.game.tables)
    vocab = Vocab(gd, TokenConfig.from_config(cfg.tokens))
    policy = build_policy(cfg.model.policy, vocab).to(device).eval()
    load_weights(policy, torch.load(str(checkpoint), map_location=device, weights_only=True), checkpoint)
    n_learn = int(cfg.selfplay.learner_seats)
    seats = {"learner": n_learn, "snapshot": 0, "n_snap": 1, "bots": dict(cfg.selfplay.bots)}
    vec = VecGames(int(cfg.runtime.cpu_workers), worker_init(cfg_dict, seed))
    try:
        amp = amp_dtype_of(cfg.runtime.mixed_precision) if device.type == "cuda" else None
        data = collect(vec, [policy], games, int(cfg.train.ppo.envs_per_worker), seats, seed, device, amp, int(cfg.train.ppo.inference_batch), 1.0, 1.0, greedy=greedy)
    finally:
        vec.close()
    seat_games = max(1, len(data["games"]) * n_learn)
    return {"checkpoint": str(checkpoint), "games": len(data["games"]), "greedy": greedy, "learner_seats": n_learn, **summarize_games(data["games"]),
            "decisions_per_seat": data["n"] / seat_games, **describe_decisions(data), "seconds": round(data["seconds"], 1)}  # fmt: skip


def plan_gpus(cfg) -> tuple[int | None, list[int | None]]:
    """Physical GPU of the learner and of each actor. With one GPU they share it.

    Reads the environment only. Asking torch here (``torch.cuda.is_available()``) would start
    CUDA with every allowed GPU visible, and the learner's later choice of one GPU would be
    ignored: it would train on the first allowed GPU whatever ``runtime.gpus`` says.
    """
    from jccgym.runtime import visible_gpus

    seen = visible_gpus()
    gpus = [int(g) for g in cfg.runtime.gpus if int(g) in seen][: int(cfg.runtime.max_gpus)]
    if not gpus:
        return None, [None]
    learner = gpus[int(cfg.train.ppo.learner_gpu) % len(gpus)]
    others = [g for g in gpus if g != learner] or [learner]
    return learner, [others[i % len(others)] for i in range(max(1, min(int(cfg.train.ppo.actor_gpus), len(others))))]


def train(cfg) -> dict:
    """Run self-play PPO as configured by ``cfg.train.ppo`` and ``cfg.selfplay``."""
    from omegaconf import OmegaConf

    from jccgym import tracking
    from jccgym.data import load_game_data
    from jccgym.models import build_policy
    from jccgym.runtime import select_gpus, stop_on_sigterm, write_pid
    from jccgym.tokens import TokenConfig, Vocab

    ppo, sp = cfg.train.ppo, cfg.selfplay
    stop_on_sigterm()
    write_pid(ppo.out)
    learner_gpu, actor_gpus = plan_gpus(cfg)
    cfg_dict = OmegaConf.to_container(cfg, resolve=True)
    ctx = mp.get_context("spawn")
    n_workers = max(1, int(cfg.runtime.cpu_workers) // len(actor_gpus))
    actors = []
    for i, gpu in enumerate(actor_gpus):  # started before this process touches CUDA
        parent, child = ctx.Pipe()
        proc = ctx.Process(target=_actor, args=(child, gpu, cfg_dict, n_workers, i), daemon=False)
        proc.start()
        child.close()
        actors.append((parent, proc))
    if learner_gpu is not None:
        select_gpus([learner_gpu])
        if torch.cuda.is_available() and torch.cuda.device_count() != 1:
            raise RuntimeError("the learner sees more than one GPU: CUDA was started before its GPU was selected")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    amp = amp_dtype_of(cfg.runtime.mixed_precision) if device.type == "cuda" else None
    torch.manual_seed(int(cfg.seed))
    gd = load_game_data(cfg.game.data, cfg.game.tables)
    vocab = Vocab(gd, TokenConfig.from_config(cfg.tokens))
    policy = build_policy(cfg.model.policy, vocab).to(device).eval()
    optimizer = torch.optim.AdamW(policy.parameters(), lr=float(ppo.lr), weight_decay=float(ppo.weight_decay))
    loss_module = make_loss(policy, ppo).to(device)
    out = Path(ppo.out)
    (out / "pool").mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, out / "config.yaml")
    vocab.save_tokenizer(out / "tokenizer")
    start = 0
    totals = {"games": 0, "decisions": 0}
    if ppo.resume:
        ck = torch.load(ppo.resume, map_location=device, weights_only=False)
        load_weights(policy, ck, ppo.resume)
        optimizer.load_state_dict(ck["optimizer"])
        start = int(ck["iteration"]) + 1
        totals.update(ck.get("totals", {}))
    elif ppo.get("init_from"):
        load_weights(policy, torch.load(str(ppo.init_from), map_location=device, weights_only=True), ppo.init_from)
    pool = sorted((out / "pool").glob("iter_*.pt"))
    rng = np.random.default_rng(int(cfg.seed))
    history = []
    # opened after the actors were started, so that they do not inherit the tracking service
    tracker = tracking.start(cfg, "train-policy", out, resume=bool(ppo.resume), gpus=sorted({g for g in [learner_gpu, *actor_gpus] if g is not None}))
    try:
        for it in range(start, int(ppo.iterations)):
            t0 = time.perf_counter()
            latest = out / "latest.pt"
            torch.save(policy.state_dict(), latest)
            n_snap = min(2, len(pool))
            snaps = [str(p) for p in rng.choice(pool, n_snap, replace=False)] if n_snap else [str(latest)]
            seats = {"learner": int(sp.learner_seats), "snapshot": int(sp.snapshot_seats), "n_snap": len(snaps), "bots": dict(sp.bots)}
            share = [int(ppo.games_per_iteration) // len(actors) + (1 if i < int(ppo.games_per_iteration) % len(actors) else 0) for i in range(len(actors))]
            for (conn, _proc), games in zip(actors, share):
                conn.send(("collect", [str(latest)] + snaps, games, seats, int(cfg.seed) * 1_000_003 + it * 977))
            parts = [conn.recv() for conn, _proc in actors]
            parts = [p for p in parts if p["n"]]
            data = {k: np.concatenate([_widen(p[k], max(q["tokens"].shape[1] for q in parts)) if k == "tokens" else p[k] for p in parts])
                    for k in ("tokens", "mask", "action", "logp", "value", "advantage", "target", "placement")}  # fmt: skip
            data["n"] = len(data["action"])
            t1 = time.perf_counter()
            warmup = it < int(ppo.get("critic_warmup", 0) or 0)
            stats = update(policy, loss_module, optimizer, data, ppo, device, amp, critic_only=warmup)
            stats["lr"] = optimizer.param_groups[0]["lr"]
            if not warmup:
                for group in optimizer.param_groups:
                    group["lr"] = next_lr(stats["lr"], stats, ppo)
            games = [g for p in parts for g in p["games"]]
            totals["games"] += len(games)
            totals["decisions"] += sum(p["decisions"] for p in parts)
            row = {
                "iteration": it, "games": len(games), "learner_decisions": data["n"], "decisions": sum(p["decisions"] for p in parts),
                "games_total": totals["games"], "decisions_total": totals["decisions"],
                "collect_seconds": t1 - t0, "update_seconds": time.perf_counter() - t1, "decisions_per_second": sum(p["decisions"] for p in parts) / max(1e-9, t1 - t0),
                "episode_return": float(np.mean([p["episode_return"] for p in parts])), "unfinished_streams": sum(p["unfinished"] for p in parts),
                **summarize_games(games), **describe_decisions(data), **stats, "critic_only": float(warmup),
            }  # fmt: skip
            history.append(row)
            with open(out / "metrics.jsonl", "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
            tracker.log(chart_names(row), step=it)
            if it % int(ppo.log_every) == 0:
                print(f"iter {it}: games {row['games']}  learner placement {row.get('placement_learner', float('nan')):.2f}  return {row['episode_return']:+.3f}  "
                      f"entropy {row.get('entropy', float('nan')):.2f}  kl {row.get('kl_last', float('nan')):.4f}  steps {int(row['minibatches'])}/{int(row['planned'])}"
                      f"{' (critic only)' if warmup else ''}  lr {row['lr']:.1e}  {row['decisions_per_second']:.0f} decisions/s", flush=True)  # fmt: skip
            if (it + 1) % int(sp.snapshot_every) == 0:
                path = out / "pool" / f"iter_{it:06d}.pt"
                torch.save(policy.state_dict(), path)
                pool.append(path)
                for old in pool[: -int(sp.pool_size)]:
                    old.unlink(missing_ok=True)
                pool = pool[-int(sp.pool_size) :]
            if (it + 1) % int(ppo.checkpoint_every) == 0 or it + 1 == int(ppo.iterations):
                torch.save({"model": policy.state_dict(), "optimizer": optimizer.state_dict(), "iteration": it, "totals": dict(totals)}, out / "checkpoint.pt")
    finally:
        tracker.finish()
        for conn, _proc in actors:
            try:
                conn.send(("close",))
            except (BrokenPipeError, OSError):
                pass
        for _conn, proc in actors:
            proc.join(timeout=20)
            if proc.is_alive():
                proc.terminate()
        (out / "pid").unlink(missing_ok=True)
    torch.save(policy.state_dict(), out / "latest.pt")
    return {"iterations": len(history), "out": str(out), "last": history[-1] if history else None}
