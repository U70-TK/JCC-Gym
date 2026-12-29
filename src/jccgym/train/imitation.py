"""Pretraining the policy on a scripted player's decisions (behaviour cloning).

``generate`` plays scripted games and records a sample of the decisions: what the player saw
(the policy's tokens and legal-action mask), what it did, and where it finished. ``train`` fits
the policy's action head to those decisions with the Transformers ``Trainer``; the value and
placement heads learn the seat's final placement. The result is the starting point for
self-play (``train.ppo.init_from``).
"""

from __future__ import annotations

import json
import multiprocessing as mp
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from jccgym.game import actions as A


def _shard(args) -> dict:
    index, n_games, seed, cfg = args
    from jccgym.data import load_game_data
    from jccgym.game.bots import make_bot
    from jccgym.game.game import Game, GameRules
    from jccgym.sim.engine import SimConfig
    from jccgym.tokens import TokenConfig, Vocab, encode_player

    gd = load_game_data(cfg["data"], cfg["tables"])
    rules = GameRules.from_config({**cfg["rules"], "log_boards": False})
    sim_cfg = SimConfig.from_config(cfg["sim"])
    vocab = Vocab(gd, TokenConfig.from_config(cfg["tokens"]))
    rng = random.Random(seed)
    traits = [t.name for t in gd.traits if not t.unique]
    seqs, masks, acts, places = [], [], [], []
    decisions = 0
    for k in range(n_games):
        bots = [make_bot(cfg["teacher"], rng.getrandbits(30), rng.choice(traits) if rng.random() < cfg["target_share"] else None) for _ in range(rules.players)]
        g = Game(gd, rules, seed=seed * 1009 + k, sim_cfg=sim_cfg)
        rows: list[tuple[int, int]] = []  # (row, seat) of this game, to fill in the placement at its end
        while not g.done:
            for p in g.players:
                guard = 0
                while p.alive and not p.passed and not g.done:
                    a = bots[p.pid].act(g, p.pid)
                    decisions += 1
                    if rng.random() < cfg["keep"]:
                        m = g.mask(p.pid)
                        if m[a]:
                            rows.append((len(acts), p.pid))
                            seqs.append(encode_player(vocab, g, p.pid))
                            masks.append(np.packbits(m))
                            acts.append(a)
                            places.append(0)
                    if not g.act(p.pid, a):
                        guard += 1
                    guard += 1
                    if guard > 200:
                        p.passed = True
            if g.all_passed():
                g.resolve_round()
        final = g.placements()
        for row, pid in rows:
            places[row] = final[pid] - 1
    width = max(len(s) for s in seqs)
    tokens = np.zeros((len(seqs), width), dtype=np.int16)
    for i, s in enumerate(seqs):
        tokens[i, width - len(s) :] = s
    path = Path(cfg["out"]) / f"shard_{index:05d}.npz"
    np.savez_compressed(path, tokens=tokens, mask=np.stack(masks), action=np.asarray(acts, dtype=np.int16), placement=np.asarray(places, dtype=np.int8))
    return {"path": str(path), "rows": len(acts), "games": n_games, "decisions": decisions, "width": width}


def generate(cfg) -> dict:
    """Record the scripted games described by ``cfg.train.imitation``."""
    from omegaconf import OmegaConf

    im = cfg.train.imitation
    out = Path(im.data)
    out.mkdir(parents=True, exist_ok=True)
    job = {"data": cfg.game.data, "tables": cfg.game.tables, "rules": OmegaConf.to_container(cfg.game.rules, resolve=True),
           "sim": OmegaConf.to_container(cfg.sim, resolve=True), "tokens": OmegaConf.to_container(cfg.tokens, resolve=True),
           "teacher": str(im.teacher), "keep": float(im.keep), "target_share": float(im.target_share), "out": str(out)}  # fmt: skip
    n_shards = max(1, -(-int(im.games) // int(im.shard_games)))
    per = -(-int(im.games) // n_shards)
    jobs = [(i, per, int(cfg.seed) * 7919 + i + 1, job) for i in range(n_shards)]
    t0 = time.perf_counter()
    workers = max(1, min(int(im.workers), n_shards))
    if workers == 1:
        shards = [_shard(j) for j in jobs]
    else:
        with mp.get_context("spawn").Pool(workers) as pool:
            shards = pool.map(_shard, jobs, chunksize=1)
    summary = {"rows": sum(s["rows"] for s in shards), "games": sum(s["games"] for s in shards), "decisions": sum(s["decisions"] for s in shards),
               "width": max(s["width"] for s in shards), "shards": [s["path"] for s in shards], "seconds": time.perf_counter() - t0, "teacher": str(im.teacher),
               "tokens": job["tokens"]}  # fmt: skip
    with open(out / "index.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    return summary


def load(folder: str | Path) -> dict:
    folder = Path(folder)
    with open(folder / "index.json", encoding="utf-8") as fh:
        index = json.load(fh)
    width = int(index["width"])
    parts: dict[str, list] = {"tokens": [], "mask": [], "action": [], "placement": []}
    for path in index["shards"]:
        with np.load(path) as z:
            tok = z["tokens"]
            wide = np.zeros((len(tok), width), dtype=np.int16)
            wide[:, width - tok.shape[1] :] = tok
            parts["tokens"].append(wide)
            for k in ("mask", "action", "placement"):
                parts[k].append(z[k])
    return {k: np.concatenate(v) for k, v in parts.items()}


class DecisionDataset(torch.utils.data.Dataset):
    def __init__(self, data: dict, rows: np.ndarray):
        self.d, self.rows = data, rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        r = self.rows[i]
        return {"tokens": self.d["tokens"][r], "mask": self.d["mask"][r], "action": int(self.d["action"][r]), "placement": int(self.d["placement"][r])}


def collate(rows: list[dict]) -> dict:
    tokens = np.stack([r["tokens"] for r in rows]).astype(np.int64)
    keep = (tokens != 0).any(0)  # drop the columns that are padding for the whole batch
    first = int(np.argmax(keep)) if keep.any() else 0
    return {
        "input_ids": torch.from_numpy(tokens[:, first:]), "action_mask": torch.from_numpy(np.stack([r["mask"] for r in rows])),
        "labels": torch.tensor([r["action"] for r in rows], dtype=torch.long), "placement": torch.tensor([r["placement"] for r in rows], dtype=torch.long),
    }  # fmt: skip


class Imitation(nn.Module):
    """The policy with the losses of behaviour cloning, in the shape the ``Trainer`` expects."""

    def __init__(self, policy: nn.Module, reward_by_placement: list[float], value_coef: float, placement_coef: float, amp_dtype=None):
        super().__init__()
        self.policy = policy
        self.amp_dtype = amp_dtype
        self.register_buffer("reward", torch.tensor(reward_by_placement, dtype=torch.float32))
        self.value_coef, self.placement_coef = value_coef, placement_coef

    def forward(self, input_ids, action_mask, labels=None, placement=None):
        F = nn.functional
        with torch.autocast(input_ids.device.type, dtype=self.amp_dtype, enabled=self.amp_dtype is not None and input_ids.is_cuda):
            hidden = self.policy.trunk(input_ids, input_ids != 0)
        hidden = hidden.float()
        bits = action_mask.unsqueeze(-1).bitwise_and(torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], dtype=torch.uint8, device=action_mask.device)).ne(0)
        mask = bits.reshape(action_mask.shape[0], -1)[:, : A.N_ACTIONS]
        logits = self.policy.action_logits(hidden).float().masked_fill(~mask, -1e4)
        out = {"logits": logits}
        if labels is not None:
            loss = F.cross_entropy(logits, labels)
            if placement is not None:
                loss = loss + self.placement_coef * F.cross_entropy(self.policy.placement_logits(hidden).float(), placement)
                loss = loss + self.value_coef * F.mse_loss(self.policy.value(hidden).float().reshape(-1), self.reward[placement])
            out = {"loss": loss, **out}
        return out


_KIND = [A.decode(a)[0] for a in range(A.N_ACTIONS)]
KINDS = tuple(dict.fromkeys(_KIND))


def _metrics(pred) -> dict:
    """Share of the teacher's decisions that are matched, overall and for each kind of action."""
    logits, labels = pred.predictions, pred.label_ids
    logits = logits[0] if isinstance(logits, tuple) else logits
    hit = logits.argmax(-1) == labels
    kinds = np.asarray([KINDS.index(k) for k in _KIND])[labels]
    out = {"action_accuracy": float(hit.mean())}
    for i, kind in enumerate(KINDS):
        rows = kinds == i
        if rows.any():
            out[f"accuracy_{kind}"] = float(hit[rows].mean())
            out[f"share_{kind}"] = float(rows.mean())
    return out


def check_tokens(index: dict, tokens: dict, folder) -> None:
    """Recorded decisions hold token ids: they are only valid for the token settings they were written with."""
    recorded = index.get("tokens")
    if recorded is None and (tokens.get("memory") or {}).get("enabled"):
        raise ValueError(f"the decisions in {folder} were recorded before memory was added to the policy's input; "
                         "point train.imitation.data at a new folder, delete this one, or use `tokens/memory=off`")  # fmt: skip
    if recorded is not None and recorded != tokens:
        changed = sorted(k for k in set(recorded) | set(tokens) if recorded.get(k) != tokens.get(k))
        raise ValueError(f"the decisions in {folder} were recorded with other token settings ({', '.join(changed)}); "
                         "point train.imitation.data at a new folder or delete this one")  # fmt: skip


def train(cfg) -> dict:
    """Fit ``cfg.model.policy`` to the recorded decisions; write ``policy.pt`` for self-play to start from."""
    from omegaconf import OmegaConf
    from transformers import Trainer, TrainingArguments

    from jccgym import tracking
    from jccgym.data import load_game_data
    from jccgym.models import build_policy
    from jccgym.runtime import select_gpus
    from jccgym.tokens import TokenConfig, Vocab

    im = cfg.train.imitation
    if not (Path(im.data) / "index.json").is_file():
        generate(cfg)
    with open(Path(im.data) / "index.json", encoding="utf-8") as fh:
        check_tokens(json.load(fh), OmegaConf.to_container(cfg.tokens, resolve=True), im.data)
    used = select_gpus(list(cfg.runtime.gpus), max_count=min(int(im.gpus), int(cfg.runtime.max_gpus)))
    gd = load_game_data(cfg.game.data, cfg.game.tables)
    vocab = Vocab(gd, TokenConfig.from_config(cfg.tokens))
    data = load(im.data)
    n = len(data["action"])
    order = np.random.default_rng(int(cfg.seed)).permutation(n)
    n_eval = max(1, min(20000, int(n * float(im.eval_fraction))))
    ev, tr = order[:n_eval], order[n_eval:]
    policy = build_policy(cfg.model.policy, vocab)
    amp = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(str(cfg.runtime.mixed_precision))
    model = Imitation(policy, [float(x) for x in cfg.env.game.reward.placement], float(im.value_coef), float(im.placement_coef), amp)
    out = Path(im.out)
    tracker = tracking.start(cfg, "pretrain-policy", out, gpus=used)
    args = TrainingArguments(
        output_dir=str(out), num_train_epochs=float(im.epochs), per_device_train_batch_size=int(im.batch_size),
        per_device_eval_batch_size=int(im.eval_batch_size), learning_rate=float(im.lr), weight_decay=float(im.weight_decay),
        warmup_steps=int(float(im.warmup_ratio) * float(im.epochs) * -(-len(tr) // int(im.batch_size))), lr_scheduler_type=str(im.lr_scheduler),
        logging_steps=int(im.logging_steps), eval_strategy="epoch", save_strategy="no", report_to=["wandb"] if tracker.on else [],
        seed=int(cfg.seed), dataloader_num_workers=0, remove_unused_columns=False, label_names=["labels"], disable_tqdm=True,
    )  # fmt: skip  (mixed precision is applied inside Imitation.forward)
    trainer = Trainer(model=model, args=args, train_dataset=DecisionDataset(data, tr), eval_dataset=DecisionDataset(data, ev),
                      data_collator=collate, compute_metrics=_metrics)  # fmt: skip
    result = trainer.train()
    metrics = trainer.evaluate()
    out.mkdir(parents=True, exist_ok=True)
    torch.save(policy.state_dict(), out / "policy.pt")
    summary = {"train_rows": int(len(tr)), "eval_rows": int(len(ev)), "train_loss": float(result.training_loss),
               **{k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}, "policy": str(out / "policy.pt")}  # fmt: skip
    with open(out / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    tracker.summary(summary)
    tracker.finish()
    return summary
