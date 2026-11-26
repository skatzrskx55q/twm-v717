"""Public v2.3 demonstration input type (inference-safe; no training oracle)."""
from dataclasses import dataclass
from twm.schema import World, Action

@dataclass(frozen=True)
class Demonstration:
    before: World
    action: Action
    after: World
