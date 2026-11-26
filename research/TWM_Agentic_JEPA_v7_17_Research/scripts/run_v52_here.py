"""Human-readable v5.2 demo, inference only: no synthetic teacher import."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from twm.schema import Atom, Action, Rule, World
from twm_v52.model import RuleConditionedModel
from twm_v52.inference import predict, rollout



def main():
    path = ROOT / 'checkpoints' / 'v52_rule_conditioned.pt'
    stored = torch.load(path, map_location='cpu', weights_only=True)
    model = RuleConditionedModel(**stored['config'])
    model.load_state_dict(stored['state_dict'])
    model.eval()
    world = World({'Anna': 'person', 'red_key': 'key', 'blue_key': 'key',
                   'north': 'door', 'west': 'door'},
                  frozenset({Atom('near', ('Anna', 'red_key')),
                             Atom('near', ('Anna', 'north')),
                             Atom('fits', ('red_key', 'north')),
                             Atom('fits', ('blue_key', 'west')),
                             Atom('locked', ('north',)),
                             Atom('locked', ('west',))}),
                  {'take': Rule('take', ('who', 'what'),
                                (Atom('near', ('who', 'what')),),
                                (Atom('holds', ('who', 'what')),), ()),
                   'unlock': Rule('unlock', ('who', 'key', 'door'),
                                  (Atom('holds', ('who', 'key')),
                                   Atom('fits', ('key', 'door')),
                                   Atom('near', ('who', 'door'))),
                                  (), (Atom('locked', ('door',)),))})
    actions = [Action('unlock', ('Anna', 'red_key', 'north')),
               Action('take', ('Anna', 'red_key')),
               Action('unlock', ('Anna', 'red_key', 'north'))]
    prev = world
    for index, action in enumerate(actions, 1):
        nxt, log = predict(model, prev, action)
        changes = [(edit, f'{a.pred}{a.args}') for a, edit in log['edits'].items()]
        print(f'{index}: {action.name}{action.args} => {changes or "no change"}')
        prev = nxt
    print('north door locked:', Atom('locked', ('north',)) in prev.facts)
    print('west door locked:', Atom('locked', ('west',)) in prev.facts)
    return prev


if __name__ == '__main__':
    main()
