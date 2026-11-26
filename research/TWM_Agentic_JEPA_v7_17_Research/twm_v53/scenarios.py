"""Human-readable fixed scenario only; no ground-truth transition engine."""
from twm.schema import Atom, Rule, World, Action


def seven_action_story():
    world = World(
        {'Anna':'person','Ben':'person','red':'key','blue':'key','north':'door','west':'door'},
        frozenset({Atom('near', ('Anna', 'red')),
                   Atom('near', ('Anna', 'north')),
                   Atom('near', ('Ben', 'west')),
                   Atom('near', ('Ben', 'north')),
                   Atom('fits', ('red', 'north')),
                   Atom('fits', ('red', 'west')),
                   Atom('locked', ('north',)),
                   Atom('locked', ('west',)),
                   Atom('near', ('Anna', 'blue'))}),
        {'take':Rule('take', ('a','k'), (Atom('near', ('a','k')),),
                     (Atom('holds', ('a','k')),), ()),
         'unlock':Rule('unlock', ('a','k','d'),
                       (Atom('holds', ('a','k')), Atom('fits', ('k','d')),
                        Atom('near', ('a','d'))), (), (Atom('locked', ('d',)),)),
         'transfer':Rule('transfer', ('a','b','k'),
                         (Atom('holds', ('a','k')),),
                         (Atom('holds', ('b','k')),),
                         (Atom('holds', ('a','k')),))})
    actions = [Action('unlock', ('Anna','red','north')),
               Action('take', ('Anna','red')),
               Action('unlock', ('Anna','red','north')),
               Action('transfer', ('Anna','Ben','red')),
               Action('unlock', ('Anna','red','west')),
               Action('unlock', ('Ben','red','west')),
               Action('take', ('Anna','blue'))]
    return world, actions
