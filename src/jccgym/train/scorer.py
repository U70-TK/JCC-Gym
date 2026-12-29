"""Supervised training of the board scorer with the Transformers ``Trainer``."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from jccgym.train import fights


class FightDataset(torch.utils.data.Dataset):
    def __init__(self, input_ids: np.ndarray, labels: np.ndarray):
        self.ids = torch.from_numpy(input_ids.astype(np.int64))
        self.labels = torch.from_numpy(labels.astype(np.float32))

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int) -> dict:
        return {"input_ids": self.ids[i], "labels": self.labels[i]}


def collate(rows: list[dict]) -> dict:
    """Stack, cut the batch to its longest sequence, and build the attention mask."""
    ids = torch.stack([r["input_ids"] for r in rows])
    width = int((ids != 0).sum(1).max())
    ids = ids[:, :width]
    return {"input_ids": ids, "attention_mask": (ids != 0).long(), "labels": torch.stack([r["labels"] for r in rows])}


def metrics_fn(targets: list[str]):
    def compute(pred) -> dict:
        logits, labels = pred.predictions, pred.label_ids
        prob = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
        win, y = prob[:, 0], labels[:, 0]
        hard = y != 0.5
        out = {
            "win_brier": float(np.mean((win - y) ** 2)),
            "win_accuracy": float(np.mean((win[hard] > 0.5) == (y[hard] > 0.5))) if hard.any() else float("nan"),
        }
        # calibration: mean predicted against mean observed in ten bins of the prediction
        bins = np.minimum(9, (win * 10).astype(int))
        gaps = [abs(win[bins == b].mean() - y[bins == b].mean()) * (bins == b).mean() for b in range(10) if (bins == b).any()]
        out["win_calibration_error"] = float(np.sum(gaps))
        for i, name in enumerate(targets[1:], start=1):
            out[f"{name}_mae"] = float(np.mean(np.abs(prob[:, i] - labels[:, i])))
        return out

    return compute


def train(cfg) -> dict:
    """Train ``cfg.model.scorer`` on the fights in ``cfg.train.scorer.data``; export for serving."""
    from transformers import Trainer, TrainingArguments

    from jccgym import tracking
    from jccgym.data import load_game_data
    from jccgym.models import build_scorer
    from jccgym.runtime import select_gpus
    from jccgym.tokens import TokenConfig, Vocab

    t = cfg.train.scorer
    used = select_gpus(list(cfg.runtime.gpus), max_count=min(int(t.gpus), int(cfg.runtime.max_gpus)))
    gd = load_game_data(cfg.game.data, cfg.game.tables)
    vocab = Vocab(gd, TokenConfig.from_config(cfg.tokens))
    ids, labels, index = fights.load(t.data)
    targets = list(cfg.model.scorer.get("targets", index["targets"]))
    order = np.random.default_rng(int(cfg.seed)).permutation(len(ids) // 2)  # keep a pair's two orders together
    n_eval = max(1, int(len(order) * float(t.eval_fraction)))
    rows = lambda pairs: np.stack([pairs * 2, pairs * 2 + 1], 1).reshape(-1)  # noqa: E731
    ev, tr = rows(order[:n_eval]), rows(order[n_eval:])
    model = build_scorer(cfg.model.scorer, vocab)
    weights = torch.tensor([float(t.loss_weights.get(name, 1.0)) for name in targets])

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            out = model(**inputs)
            logits = out["logits"] if isinstance(out, dict) else out.logits
            per = torch.nn.functional.binary_cross_entropy_with_logits(logits.float(), labels.float(), reduction="none")
            loss = (per * weights.to(per.device)).sum(-1).mean() / weights.sum()
            return (loss, out) if return_outputs else loss

    out = Path(t.out)
    tracker = tracking.start(cfg, "train-scorer", out, gpus=used)
    args = TrainingArguments(
        output_dir=str(out), num_train_epochs=float(t.epochs), per_device_train_batch_size=int(t.batch_size),
        per_device_eval_batch_size=int(t.eval_batch_size), learning_rate=float(t.lr), weight_decay=float(t.weight_decay),
        warmup_steps=int(float(t.warmup_ratio) * float(t.epochs) * -(-len(tr) // int(t.batch_size))), lr_scheduler_type=str(t.lr_scheduler), logging_steps=int(t.logging_steps),
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=int(t.save_total_limit), report_to=["wandb"] if tracker.on else [],
        bf16=cfg.runtime.mixed_precision == "bf16", fp16=cfg.runtime.mixed_precision == "fp16", seed=int(cfg.seed),
        dataloader_num_workers=int(t.dataloader_workers), remove_unused_columns=False, label_names=["labels"], disable_tqdm=True,
    )  # fmt: skip
    trainer = WeightedTrainer(model=model, args=args, train_dataset=FightDataset(ids[tr], labels[tr]), eval_dataset=FightDataset(ids[ev], labels[ev]),
                              data_collator=collate, compute_metrics=metrics_fn(targets))  # fmt: skip
    result = trainer.train()
    metrics = trainer.evaluate()
    export = out / "export"
    export.mkdir(parents=True, exist_ok=True)
    if hasattr(model, "save_pretrained"):
        model.save_pretrained(export)
    else:
        torch.save(model.state_dict(), export / "model.pt")
    vocab.save_tokenizer(export)
    summary = {"train_rows": int(len(tr)), "eval_rows": int(len(ev)), "train_loss": float(result.training_loss), "targets": targets,
               **{k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}, "export": str(export)}  # fmt: skip
    with open(out / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    tracker.summary(summary)
    tracker.finish()
    return summary
