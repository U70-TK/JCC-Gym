"""The meta report: which lineups win, when, what they turn into, and which items their units want."""

from jccgym.analysis.collect import collect_games, load_games, save_games
from jccgym.analysis.items import best_builds, best_from_components, craftable, logged_items
from jccgym.analysis.lineups import signature, stage_winners, tier_list, transitions
from jccgym.analysis.report import build, to_markdown

__all__ = ["best_builds", "best_from_components", "build", "collect_games", "craftable", "load_games", "logged_items", "save_games",
           "signature", "stage_winners", "tier_list", "to_markdown", "transitions"]  # fmt: skip
