"""Static game data: the JCC 19.2d dataset compiled into typed, indexable tables."""

from jccgym.data.formula import SkillVar
from jccgym.data.gamedata import (
    AugmentDef,
    ChampionDef,
    GameData,
    ItemDef,
    TraitDef,
    load_game_data,
)
from jccgym.data.text import nums, parse_stats

__all__ = [
    "AugmentDef",
    "ChampionDef",
    "GameData",
    "ItemDef",
    "SkillVar",
    "TraitDef",
    "load_game_data",
    "nums",
    "parse_stats",
]
