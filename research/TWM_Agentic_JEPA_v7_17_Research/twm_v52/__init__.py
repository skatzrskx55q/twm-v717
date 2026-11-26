"""TWM v5.2: experimental rule-conditioned neural edit prediction.

The approved conceptual manifesto remains unchanged. This package does not
replace the v5.0/v5.1 models and does not claim open-world understanding.
"""
from .model import RuleConditionedModel
from .inference import predict, rollout, encode_query

__all__ = ['RuleConditionedModel', 'predict', 'rollout', 'encode_query']
