"""Scoring board pairs with a trained scorer.

``VllmScorer`` talks to a vLLM server (``jccgym serve-scorer``): the exported scorer is a
``ModernBertForSequenceClassification`` with a multi-label head, which vLLM serves on its
``/classify`` route and passes through a sigmoid. ``TorchScorer`` runs the same export in this
process; it is the fallback for scorers vLLM cannot load (any registered non-ModernBERT one).

Both take token-id sequences from :func:`jccgym.tokens.encode_duel` and return one row per pair
with the scorer's targets in order (``win, own_left, enemy_left, duration`` by default).
"""

from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


def serving_python(cfg) -> str:
    """The interpreter of the serving environment (``serving/.venv``), which holds vLLM."""
    from jccgym.runtime import repo_root

    path = Path(str(cfg.serve.python))
    path = path if path.is_absolute() else repo_root() / path
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: create the serving environment with `uv sync --project serving` "
                                "and `python -m jccgym.runtime install-hook serving/.venv`")  # fmt: skip
    return str(path)


def vllm_command(cfg) -> list[str]:
    """The command that serves ``cfg.serve.model_dir`` with vLLM."""
    s = cfg.serve
    cmd = [
        serving_python(cfg), "-m", "vllm.entrypoints.cli.main", "serve", str(Path(s.model_dir).resolve()),
        "--runner", "pooling", "--host", str(s.host), "--port", str(s.port), "--served-model-name", str(s.served_name),
        "--gpu-memory-utilization", str(s.gpu_memory_utilization), "--max-num-seqs", str(s.max_num_seqs),
    ]  # fmt: skip
    return cmd + [str(x) for x in s.extra_args]


def vllm_env(cfg) -> dict:
    """Environment for the server: one of the allowed GPUs, chosen by ``cfg.serve.gpu``."""
    gpus = [int(g) for g in cfg.runtime.gpus]
    env = dict(os.environ)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = str(gpus[int(cfg.serve.gpu) % len(gpus)])
    return env


def launch(cfg, log_path: str | Path | None = None) -> subprocess.Popen:
    """Start the vLLM server in the background and return its process."""
    log = open(log_path, "ab") if log_path else subprocess.DEVNULL
    return subprocess.Popen(vllm_command(cfg), env=vllm_env(cfg), stdout=log, stderr=subprocess.STDOUT)


def wait_ready(base_url: str, timeout: float = 600.0, proc: subprocess.Popen | None = None) -> bool:
    """Wait until the server answers on ``/health``. False on timeout or if the process has exited."""
    end = time.time() + timeout
    while time.time() < end:
        if proc is not None and proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(base_url.rstrip("/") + "/health", timeout=5) as r:
                if r.status == 200:
                    return True
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(2.0)
    return False


class VllmScorer:
    """Client of a vLLM server that serves an exported scorer."""

    def __init__(self, base_url: str = "http://127.0.0.1:8431", model: str = "jcc-scorer", batch: int = 256, threads: int = 8, timeout: float = 120.0):
        self.url = base_url.rstrip("/") + "/classify"
        self.model, self.batch, self.threads, self.timeout = model, batch, threads, timeout

    def _post(self, chunk: list[list[int]]) -> list[list[float]]:
        body = json.dumps({"model": self.model, "input": chunk, "add_special_tokens": False}).encode()
        req = urllib.request.Request(self.url, data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            data = json.loads(r.read())["data"]
        return [d["probs"] for d in sorted(data, key=lambda d: d["index"])]

    def score(self, sequences: list[list[int]]) -> np.ndarray:
        chunks = [[[int(t) for t in s] for s in sequences[i : i + self.batch]] for i in range(0, len(sequences), self.batch)]
        if not chunks:
            return np.zeros((0, 0), dtype=np.float32)
        with ThreadPoolExecutor(max(1, min(self.threads, len(chunks)))) as pool:
            parts = list(pool.map(self._post, chunks))
        return np.asarray([row for part in parts for row in part], dtype=np.float32)


class TorchScorer:
    """The same scorer run with torch in this process."""

    def __init__(self, model_dir: str | Path | None = None, model=None, device: str | None = None, batch: int = 1024, amp: bool = True):
        import torch

        if model is None:
            from transformers import AutoModelForSequenceClassification

            model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
        self.device = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
        self.model = model.to(self.device).eval()
        self.batch, self.amp = batch, amp and self.device.type == "cuda"

    def score(self, sequences: list[list[int]]) -> np.ndarray:
        import torch

        from jccgym.tokens import pad_right

        out = []
        for i in range(0, len(sequences), self.batch):
            part = sequences[i : i + self.batch]
            ids, mask = pad_right(part, max(len(s) for s in part))
            with torch.inference_mode(), torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp):
                logits = self.model(input_ids=torch.from_numpy(ids).long().to(self.device), attention_mask=torch.from_numpy(mask).long().to(self.device)).logits
            out.append(torch.sigmoid(logits.float()).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 0), dtype=np.float32)


def make_scorer(cfg):
    """The scorer the config points at: a running vLLM server if it answers, else torch."""
    s = cfg.serve
    base = f"http://{s.host}:{s.port}"
    if str(s.engine) == "vllm" and wait_ready(base, timeout=3.0):
        return VllmScorer(base, str(s.served_name))
    return TorchScorer(s.model_dir)


def win_probabilities(scorer, vocab, candidates, field) -> np.ndarray:
    """Predicted share of fights each candidate board wins against the boards of ``field``."""
    from jccgym.tokens import encode_duel

    seqs = [encode_duel(vocab, c, f) for c in candidates for f in field]
    probs = scorer.score(seqs)[:, 0]
    return probs.reshape(len(candidates), len(field)).mean(axis=1)
