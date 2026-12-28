"""JCC-Gym: a reinforcement-learning gym for JinChanChan (金铲铲之战).

Importing the package applies the shared-server rules in :mod:`jccgym._hook` (allowed GPUs and
process title). Nothing heavy is imported here, because the hook runs at interpreter start-up.
"""

from jccgym import _hook as _hook

__version__ = "0.1.0"
