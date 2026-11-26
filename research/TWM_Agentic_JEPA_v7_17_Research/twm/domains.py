"""Explicit alternate domains. Do NOT treat success on these without training as established.
All examples share the same generic Atom/Rule/Action schema, no code for
warehouse or factory transitions is introduced into the neural model.
"""
from .schema import World, Atom as A, Rule, Action


def warehouse():
    e = {'RB9':'robot', 'Cargo77':'crate', 'ZoneA':'loading_bay', 'ZoneB':'storage_area'}
    rules = {
        'lift': Rule('lift', ('worker','cargo','zone'),
                     (A('at',('worker','zone')), A('at',('cargo','zone')),
                      A('can_lift',('worker','cargo'))),
                     (A('carrying',('worker','cargo')),),
                     (A('at',('cargo','zone')),)),
        'drop': Rule('drop', ('worker','cargo','zone'),
                     (A('carrying',('worker','cargo')), A('at',('worker','zone')),
                      A('allowed_at',('cargo','zone'))),
                     (A('at',('cargo','zone')),),
                     (A('carrying',('worker','cargo')),)),
    }
    facts=frozenset({A('at',('RB9','ZoneA')), A('at',('Cargo77','ZoneA')),
                     A('can_lift',('RB9','Cargo77')), A('allowed_at',('Cargo77','ZoneB'))})
    return World(e,facts,rules), Action('lift',('RB9','Cargo77','ZoneA'))


def factory():
    e = {'Assembler42':'machine','Ingot2':'raw_material','Grid':'power_source'}
    rules = {'start': Rule('start',('machine','material','power'),
                           (A('feeds',('material','machine')), A('supplies',('power','machine')),
                            A('ready',('machine',))),
                           (A('running',('machine',)),), (A('ready',('machine',)),))}
    facts=frozenset({A('feeds',('Ingot2','Assembler42')),
                     A('supplies',('Grid','Assembler42')), A('ready',('Assembler42',))})
    return World(e,facts,rules), Action('start',('Assembler42','Ingot2','Grid'))
