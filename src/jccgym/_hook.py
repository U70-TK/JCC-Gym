"""Start-up hook for the shared GPU server.

It runs in every interpreter of the project's virtual environment (through the ``.pth`` file
written by ``jccgym.runtime.install_hook``) and again whenever ``jccgym`` is imported. It must
stay cheap and must not import torch, numpy or anything else heavy.

It enforces two rules before any CUDA library can initialise:

1. Only the allowed GPUs are visible. The default is physical GPUs 4, 5, 6 and 7.
2. The process title is a plain name (default ``python``), so ``nvidia-smi``, ``ps`` and ``top``
   do not show the path of the virtual environment.

Environment variables:

``JCC_ALLOWED_GPUS``  comma-separated physical GPU indices that may be used (default ``4,5,6,7``).
``JCC_PROC_TITLE``    process title to set (default ``python``); an empty value leaves it alone.
``JCC_HOOK_DISABLE``  set to ``1`` to switch the hook off, for example on a laptop.
"""

from __future__ import annotations

import os
import sys

DEFAULT_ALLOWED_GPUS: tuple[int, ...] = (4, 5, 6, 7)
DEFAULT_PROC_TITLE = "python"


def allowed_gpus() -> tuple[int, ...]:
    """Physical GPU indices this project may use."""
    raw = os.environ.get("JCC_ALLOWED_GPUS")
    if raw is None:
        return DEFAULT_ALLOWED_GPUS
    out: list[int] = []
    for part in raw.split(","):
        part = part.strip()
        if part.isdigit() and int(part) not in out:
            out.append(int(part))
    return tuple(out)


def restrict_gpus(allowed: tuple[int, ...] | None = None) -> str:
    """Limit ``CUDA_VISIBLE_DEVICES`` to ``allowed`` and return the new value.

    An unset variable becomes the full allowed list. A set variable is filtered, keeping its
    order, so a launcher can still hand a single GPU to each worker. Entries are always physical
    indices: ``CUDA_DEVICE_ORDER`` is pinned to ``PCI_BUS_ID`` so they match ``nvidia-smi``.
    """
    allowed = allowed_gpus() if allowed is None else tuple(allowed)
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    current = os.environ.get("CUDA_VISIBLE_DEVICES")
    if current is None:
        kept = [str(i) for i in allowed]
    else:
        requested = [p.strip() for p in current.split(",") if p.strip()]
        kept = [p for p in requested if p.isdigit() and int(p) in allowed]
        dropped = [p for p in requested if p not in kept]
        if dropped:
            print(
                f"[jccgym] CUDA_VISIBLE_DEVICES={current!r}: dropped {dropped}; "
                f"this project may only use GPUs {list(allowed)}",
                file=sys.stderr,
            )
    value = ",".join(kept)
    os.environ["CUDA_VISIBLE_DEVICES"] = value
    return value


def set_process_title(title: str | None = None) -> bool:
    """Set the process title. Returns False when ``setproctitle`` is not installed."""
    title = os.environ.get("JCC_PROC_TITLE", DEFAULT_PROC_TITLE) if title is None else title
    if not title:
        return True
    try:
        import setproctitle
    except ImportError:
        return False
    if setproctitle.getproctitle() != title:
        setproctitle.setproctitle(title)
    return True


def apply() -> None:
    """Apply both rules. Safe to call more than once."""
    if os.environ.get("JCC_HOOK_DISABLE") == "1":
        return
    restrict_gpus()
    set_process_title()


apply()
