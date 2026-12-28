"""Model architectures and the registry that makes them interchangeable."""

from jccgym.models import policy as _policy  # noqa: F401 - registers the built-in architectures
from jccgym.models import scorer as _scorer  # noqa: F401
from jccgym.models.base import POLICIES, SCORERS, build_policy, build_scorer, register_policy, register_scorer
from jccgym.models.policy import BagPolicy, ModernBertDecoderPolicy, act
from jccgym.models.scorer import BagScorer, score

__all__ = ["POLICIES", "SCORERS", "BagPolicy", "BagScorer", "ModernBertDecoderPolicy", "act", "build_policy", "build_scorer", "register_policy", "register_scorer", "score"]
