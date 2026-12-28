"""Environments: the eight-player game (PettingZoo), lineup building (Gymnasium), and the batch fight evaluator."""

from jccgym.envs.evaluator import FightEvaluator, FightStats, fight_stats, spec_from_json, spec_to_json
from jccgym.envs.game_env import JccGameEnv
from jccgym.envs.lineup_env import LineupEnv, random_board
from jccgym.envs.rewards import RewardConfig, RoundRewards

__all__ = ["FightEvaluator", "FightStats", "JccGameEnv", "LineupEnv", "RewardConfig", "RoundRewards", "fight_stats", "random_board", "spec_from_json", "spec_to_json"]
