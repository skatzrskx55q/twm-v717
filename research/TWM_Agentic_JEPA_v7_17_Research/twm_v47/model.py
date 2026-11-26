"""v4.7 inference-safe validated wrapper of the trained v4.6 relational net.

The v4.6 'predicate rename failure' originated in a malformed test: the source
Demonstration.action had accidentally been replaced with the target action.
That silently removed the source alignment anchor. This version rejects such
malformed inputs explicitly, without using world rules or an oracle.

The original v4.6 weights are loaded unchanged. This is a validation / test
release, NOT retraining or a new claim of architecture-level generalization.
"""
from pathlib import Path
from twm_v46.model import AnalogicalGraphTransition, TransitionPrediction
from twm_v46.model import transition_predict as _predict
from twm_v46.train import load as _load_v46
from twm.schema import validate_world


class InputContractError(ValueError):
    """Malformed representation, not a predicted invalid world action."""


class ValidatedGraphTransition(AnalogicalGraphTransition):
    def align(self, demo, target, action):
        # Syntax-only input integrity: malformed demonstrations must not
        # masquerade as a neural invariance error or produce fabricated edits.
        if demo.action.name != action.name:
            raise InputContractError('action name differs between support and target')
        if len(demo.action.args) != len(action.args):
            raise InputContractError('action role count differs between support and target')
        try:
            validate_world(demo.before, demo.action)
            validate_world(demo.after)
            validate_world(target, action)
        except ValueError as exc:
            raise InputContractError(str(exc)) from exc
        if not demo.before.entities or not target.entities:
            raise InputContractError('empty entity set')
        if demo.before.entities != demo.after.entities:
            raise InputContractError('support before/after have inconsistent entities')
        return super().align(demo, target, action)


def load(path='checkpoints/twm_v46_graph.pt'):
    original = _load_v46(path)
    model = ValidatedGraphTransition(hops=original.hops, hidden=original.scorer[0].out_features)
    model.load_state_dict(original.state_dict())
    model.eval()
    return model


def transition_predict(model, demo, target, action, **kwargs):
    try:
        return _predict(model, demo, target, action, **kwargs)
    except InputContractError as exc:
        # Invalid source / action schema is a refusal, not a semantic invalid
        # action decision and never changes facts.
        return TransitionPrediction(world=target.copy(),status='abstained',changes=(),
                                    confidence=0.,diagnostics={'reason':'invalid_input', 'detail':str(exc)})
