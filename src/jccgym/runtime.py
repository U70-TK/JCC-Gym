"""Runtime helpers: repository paths, the venv start-up hook, GPU selection and seeding."""

from __future__ import annotations

import os
import site
import subprocess
import sys
from pathlib import Path

from jccgym import _hook

HOOK_PTH_NAME = "zzz_jccgym_runtime_hook.pth"
# A .pth line that starts with "import" is executed at interpreter start-up. The import is
# guarded so a broken checkout cannot stop Python from starting.
HOOK_PTH_LINE = 'import sys; exec("try:\\n    import jccgym._hook\\nexcept Exception:\\n    pass")\n'


def repo_root() -> Path:
    """Root of the repository: ``JCC_GYM_ROOT`` if set, else the folder holding pyproject.toml."""
    env = os.environ.get("JCC_GYM_ROOT")
    if env:
        return Path(env).resolve()
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file() and (parent / "configs").is_dir():
            return parent
    return here.parents[2]


def _site_packages() -> Path:
    if sys.prefix == sys.base_prefix:
        raise RuntimeError("not inside a virtual environment; run this through `uv run`")
    return Path(site.getsitepackages()[0])


def hook_path() -> Path:
    return _site_packages() / HOOK_PTH_NAME


def hook_installed() -> bool:
    try:
        path = hook_path()
    except RuntimeError:
        return False
    return path.is_file() and path.read_text() == HOOK_PTH_LINE


def install_hook(venv: str | Path | None = None) -> Path:
    """Write the .pth file that runs :mod:`jccgym._hook` in every interpreter of a venv.

    Without ``venv`` it is this interpreter's environment. With ``venv`` (for example
    ``serving/.venv``, where ``jccgym`` is not installed) the hook file is run by its path.
    """
    if venv is None:
        path = hook_path()
        path.write_text(HOOK_PTH_LINE)
        return path
    site_dirs = sorted(Path(venv).glob("lib/python*/site-packages"))
    if not site_dirs:
        raise FileNotFoundError(f"no site-packages under {venv}")
    hook_file = Path(_hook.__file__).resolve()
    line = f'import sys; exec("try:\\n    import runpy; runpy.run_path({str(hook_file)!r})\\nexcept Exception:\\n    pass")\n'
    path = site_dirs[0] / HOOK_PTH_NAME
    path.write_text(line)
    return path


def uninstall_hook() -> None:
    path = hook_path()
    if path.exists():
        path.unlink()


def visible_gpus() -> list[int]:
    """Physical indices of the GPUs this process may use, after the hook's filter."""
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    return [int(p) for p in raw.split(",") if p.strip().isdigit()]


def select_gpus(requested: list[int] | None = None, max_count: int | None = None) -> list[int]:
    """Narrow the visible GPUs to ``requested`` (physical indices) and at most ``max_count``.

    Must be called before CUDA is initialised. Returns the physical indices now visible; inside
    torch they are ``cuda:0 .. cuda:n-1`` in the same order.
    """
    allowed = _hook.allowed_gpus()
    current = visible_gpus()
    if requested is not None:
        bad = [g for g in requested if g not in allowed]
        if bad:
            raise ValueError(f"GPUs {bad} are not allowed on this server; allowed: {list(allowed)}")
        current = [g for g in requested if g in current]
    if max_count is not None:
        current = current[:max_count]
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in current)
    return current


def gpu_usage() -> list[dict]:
    """Memory in use on each allowed GPU, read from nvidia-smi (empty list if unavailable)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    rows = []
    for line in out.strip().splitlines():
        idx, used, total, util = (int(x.strip()) for x in line.split(","))
        if idx in _hook.allowed_gpus():
            rows.append({"index": idx, "memory_used_mib": used, "memory_total_mib": total, "utilization": util})
    return rows


def free_gpus(max_used_mib: int = 1024) -> list[int]:
    """Allowed GPUs that nobody is using right now, judged by memory in use."""
    return [r["index"] for r in gpu_usage() if r["memory_used_mib"] <= max_used_mib]


def seed_everything(seed: int) -> None:
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed % (2**32))
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def stop_on_sigterm() -> None:
    """Turn SIGTERM into a normal exit, so ``finally`` blocks close child processes.

    Every process here is titled plain ``python`` (see :mod:`jccgym._hook`), so a run cannot be
    found by its command line; long stages write their process id to ``<out>/pid`` instead.
    ``kill $(cat <out>/pid)`` then stops the stage and everything it started.
    """
    import signal

    def _exit(_signum, _frame):
        raise SystemExit(143)

    signal.signal(signal.SIGTERM, _exit)


def write_pid(folder: str | Path) -> Path:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "pid"
    path.write_text(f"{os.getpid()}\n")
    return path


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    cmd = argv[0] if argv else "status"
    if cmd == "install-hook":
        print(f"hook written to {install_hook(argv[1] if len(argv) > 1 else None)}")
    elif cmd == "uninstall-hook":
        uninstall_hook()
        print("hook removed")
    elif cmd == "status":
        print(f"repo root        : {repo_root()}")
        print(f"hook installed   : {hook_installed()}")
        print(f"allowed GPUs     : {list(_hook.allowed_gpus())}")
        print(f"visible GPUs     : {visible_gpus()}")
        print(f"free allowed GPUs: {free_gpus()}")
    else:
        print("usage: python -m jccgym.runtime [status|install-hook [venv]|uninstall-hook]", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
