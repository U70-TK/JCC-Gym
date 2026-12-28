"""Executable effects of champions, traits, items and augments (JCC 19.2d).

Importing this package fills :data:`REGISTRY`. The numbers come from the dataset; the structure
of each effect is written by hand in the modules below. The conventions every module follows are
in :mod:`jccgym.content.registry`.

A module that fails to import is recorded in ``REGISTRY.load_errors`` instead of breaking the
others; set ``JCC_CONTENT_STRICT=1`` (the test suite does) to raise instead.
"""

import importlib
import os
import pkgutil
import sys
import traceback

from jccgym.content.registry import REGISTRY

_SKIP = (".registry", ".tools", ".common")
for _mod in sorted(m.name for m in pkgutil.walk_packages(__path__, __name__ + ".")):
    if _mod.endswith(_SKIP):
        continue
    try:
        importlib.import_module(_mod)
    except Exception:
        if os.environ.get("JCC_CONTENT_STRICT") == "1":
            raise
        REGISTRY.load_errors[_mod] = traceback.format_exc()
        print(f"[jccgym.content] {_mod} failed to load: {traceback.format_exc().strip().splitlines()[-1]}", file=sys.stderr)

__all__ = ["REGISTRY"]
