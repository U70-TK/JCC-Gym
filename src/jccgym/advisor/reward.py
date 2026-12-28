"""Scoring an advisor's answer against the measured option values.

``compute_score`` has the signature verl expects of a custom reward function
(``custom_reward_function.path`` / ``.name`` in its config). It imports nothing from this
project, so the file can be handed to verl as it is.
"""

from __future__ import annotations

import json
import re


def parse_choice(text: str, letters: list[str]) -> str | None:
    """The option letter an answer settles on: the last ``Answer: X``, else the last lone letter."""
    found = re.findall(r"(?:answer|选择|答案)\s*[:：]?\s*\(?([A-Z])\)?", text, flags=re.IGNORECASE)
    if not found:
        found = re.findall(r"\b([A-Z])\b", text)
    for letter in reversed(found):
        if letter.upper() in letters:
            return letter.upper()
    return None


def compute_score(data_source, solution_str, ground_truth, extra_info=None) -> float:
    """1.0 for the best option, 0.0 for the worst, in proportion to the measured values between."""
    truth = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    values = truth["values"]
    choice = parse_choice(solution_str or "", list(values))
    if choice is None:
        return 0.0
    lo, hi = min(values.values()), max(values.values())
    if hi - lo < 1e-9:
        return 1.0
    return float((values[choice] - lo) / (hi - lo))
