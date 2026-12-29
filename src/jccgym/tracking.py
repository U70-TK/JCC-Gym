"""Run tracking with Weights & Biases (``configs/tracking``).

``start(cfg, job)`` opens a run and returns a ``Tracker``. With ``tracking=none``, with
``WANDB_MODE=disabled`` in the environment, or when wandb cannot start (not installed, not logged
in, no network), the tracker does nothing and the run goes on: every stage still writes its
numbers to its own folder (``metrics.jsonl``, ``summary.json``, ``report.json``).

What is uploaded: the metrics, the composed configuration, the git commit, and system charts for
the GPUs this project may use (``runtime.gpus``; the server is shared, so the others are left
out). wandb's own description of the machine (host name, user name, interpreter path) is not
uploaded unless ``tracking.metadata`` is true.
"""

from __future__ import annotations

import os
import subprocess
import uuid
from pathlib import Path

RUN_ID_FILE = "wandb_run_id"


class Tracker:
    """The metrics of one run. Every method is safe to call when tracking is off."""

    def __init__(self, run=None, tables: bool = True):
        self.run = run
        self.tables = tables

    @property
    def on(self) -> bool:
        return self.run is not None

    @property
    def url(self) -> str | None:
        return getattr(self.run, "url", None) if self.run is not None else None

    def log(self, metrics: dict, step: int | None = None) -> None:
        if self.run is not None:
            self.run.log({k: v for k, v in metrics.items() if v is not None}, step=step)

    def summary(self, values: dict) -> None:
        if self.run is not None:
            for k, v in values.items():
                if isinstance(v, (int, float, str, bool)):
                    self.run.summary[k] = v

    def table(self, name: str, rows: list[dict], columns: list[str] | None = None) -> None:
        """Upload a list of records as a table; values that are not plain are written as text."""
        if self.run is None or not self.tables or not rows:
            return
        import wandb

        columns = columns or [k for k in rows[0] if not k.startswith("_")]
        plain = (int, float, str, bool, type(None))
        data = [[r.get(c) if isinstance(r.get(c), plain) else _text(r.get(c)) for c in columns] for r in rows]
        self.run.log({name: wandb.Table(columns=columns, data=data)})

    def finish(self) -> None:
        if self.run is not None:
            self.run.finish()
            self.run = None


def _text(value) -> str:
    if isinstance(value, dict):
        return ", ".join(f"{k} {v}" for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return ", ".join(_text(v) if isinstance(v, (dict, list, tuple)) else str(v) for v in value)
    return str(value)


def git_commit() -> str | None:
    from jccgym.runtime import repo_root

    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=repo_root(), capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def start(cfg, job: str, out: str | Path | None = None, resume: bool = False, gpus: list[int] | None = None) -> Tracker:
    """Open the run of one job (``train-policy``, ``pretrain-policy``, ``train-scorer``, ``report``).

    ``out`` is the folder of the job; the run id is kept there, so that a resumed job
    (``resume=True``) continues the same charts.
    """
    t = cfg.get("tracking") if hasattr(cfg, "get") else None
    if t is None or str(t.get("backend", "none")) != "wandb":
        return Tracker()
    mode = os.environ.get("WANDB_MODE") or str(t.get("mode", "online"))
    if mode == "disabled":
        return Tracker()
    try:
        import wandb
        from omegaconf import OmegaConf

        folder = Path(str(t.get("dir") or ".")).resolve()
        folder.mkdir(parents=True, exist_ok=True)
        run_id = None
        if out is not None:
            id_file = Path(out) / RUN_ID_FILE
            if resume and id_file.is_file():
                run_id = id_file.read_text().strip() or None
            if run_id is None:
                run_id = uuid.uuid4().hex[:8]
                id_file.parent.mkdir(parents=True, exist_ok=True)
                id_file.write_text(run_id)
        watch = [int(g) for g in (gpus if gpus is not None else list(cfg.runtime.gpus)[: int(cfg.runtime.max_gpus)])]
        full = bool(t.get("metadata", False))
        settings = wandb.Settings(x_stats_gpu_device_ids=watch, x_disable_meta=not full, x_disable_machine_info=not full, disable_git=not full, silent=True)
        config = OmegaConf.to_container(cfg, resolve=True) if OmegaConf.is_config(cfg) else dict(cfg)
        config["git_commit"] = git_commit()
        run = wandb.init(
            project=str(t.get("project", "jcc-gym")), entity=t.get("entity") or None, mode=mode, dir=str(folder), id=run_id,
            resume="allow" if run_id else None, name=str(t.get("name") or f"{job}-{cfg.experiment_name}"), group=str(t.get("group") or "") or None,
            job_type=job, tags=[str(x) for x in (t.get("tags") or [])], config=config, save_code=False, settings=settings,
        )  # fmt: skip
    except Exception as e:  # noqa: BLE001 - tracking must never stop a run
        print(f"tracking: wandb did not start ({type(e).__name__}: {e}); the run continues without it", flush=True)
        return Tracker()
    if run.url:
        print(f"tracking: {run.url}", flush=True)
    return Tracker(run, tables=bool(t.get("tables", True)))
