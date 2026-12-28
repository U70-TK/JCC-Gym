"""Helpers that turn the dataset's Chinese effect text into numbers.

The executable effects in :mod:`jccgym.content` are written by hand, but they take their
numbers from the official JCC text through :func:`nums`. That keeps the values on the JCC patch
and lets one implementation serve an item and its radiant version, or the three tiers of an
augment, because those share a sentence structure and differ only in numbers.
"""

from __future__ import annotations

import re
from functools import lru_cache

# 【...】 and 《...》 hold names (traits, units, songs); some contain digits, e.g. 【8比特音乐】.
_NAME = re.compile(r"【[^】]*】|《[^》]*》")
_NUMBER = re.compile(r"(?<![A-Za-z])\d+(?:\.\d+)?")

# Stat names as they appear in item stat lines, mapped to engine stat keys.
STAT_KEYS: dict[str, str] = {
    "物理加成": "ad_pct",
    "法术加成": "ap",
    "攻击速度": "as_pct",
    "法力回复": "mana_regen",
    "护甲": "armor",
    "魔法抗性": "mr",
    "生命上限": "hp",
    "暴击率": "crit",
    "暴击倍率": "crit_dmg",
    "全能吸血": "omnivamp",
    "伤害增幅": "amp",
    "伤害减免": "dr",
}
_STAT = re.compile(r"\+?(-?\d+(?:\.\d+)?)%?(\S+)")


@lru_cache(maxsize=8192)
def nums(text: str | None) -> tuple[float, ...]:
    """All numbers in ``text`` in reading order, ignoring digits inside 【names】."""
    if not text:
        return ()
    return tuple(float(m) for m in _NUMBER.findall(_NAME.sub(" ", text)))


def parse_stats(line: str | None) -> dict[str, float]:
    """Parse an item stat line such as ``+35物理加成 +35%暴击率`` into engine stats."""
    out: dict[str, float] = {}
    if not line:
        return out
    for token in line.split():
        m = _STAT.fullmatch(token)
        if not m or m.group(2) not in STAT_KEYS:
            raise ValueError(f"unknown stat token {token!r} in {line!r}")
        key = STAT_KEYS[m.group(2)]
        out[key] = out.get(key, 0.0) + float(m.group(1))
    return out


def names_in(text: str | None) -> list[str]:
    """Names written as 【name】 in ``text``, in order."""
    return re.findall(r"【([^】]*)】", text or "")
