"""Deterministic synthetic relational worlds. NO physics in inference modules."""
import random
from twm.schema import Atom, Action, World
from .world import RelationalRule


def sample(seed, family='mixed', targets=6, *, n_clauses=None, arity4=False, force=None):
    r = random.Random(seed)
    if family == 'mixed':
        family = r.choice(('keys', 'warehouse', 'arbitrary'))
    # Unique instance IDs; arbitrary renamings are intentionally used everywhere.
    if family == 'keys':
        prefix = 'key_world_'
    elif family == 'warehouse':
        prefix = 'storage_'
    else:
        prefix = 'x' + str(r.randrange(1_000_000)) + '_'
    actor, tool = prefix + 'actor', prefix + 'instrument'
    target_ids = [prefix + f'entity_{i}_{r.randrange(1_000_000)}' for i in range(targets)]
    extras = [prefix + f'decoy_{i}' for i in range(r.randrange(1, 4))]
    all_ids = [actor, tool] + target_ids + extras
    r.shuffle(all_ids)
    entities = {name: r.choice(('character', 'object', 'place', 'mechanism')) for name in all_ids}
    templates = [
        ('tool', 'target'), ('actor', 'target'), ('target',),
        ('target', 'tool'), ('actor', 'tool', 'target'),
        ('target', 'actor'), ('tool', 'target', 'actor'),
        ('target', 'tool', 'actor'),
        ('actor', 'tool', 'target', 'actor') if arity4 else ('tool', 'actor', 'target'),
    ]
    # IDs and predicate names do not encode operational roles.
    r.shuffle(templates)
    if n_clauses is None:
        n_clauses = r.randint(1, 4)
    chosen = templates[:n_clauses]
    conds = tuple(Atom(prefix + 'rel_' + str(i) + '_' + str(r.randrange(10_000)), tpl)
                  for i, tpl in enumerate(chosen))
    # Optional globally shared clause: represents refusal applying to all targets.
    if r.random() < .2 and n_clauses < 5:
        conds += (Atom(prefix + 'global_' + str(r.randrange(10_000)), ('actor','tool')),)
    add = (Atom(prefix + 'enabled', ('target',)),)
    rem = (Atom(prefix + 'blocked', ('target',)),) if r.random() < .5 else ()
    rule = RelationalRule('operate', ('actor', 'tool'), 'target', conds, add, rem)
    act = Action('operate', (actor, tool))
    binding = {'actor':actor, 'tool':tool}
    def ground(template, target):
        bind = dict(binding, target=target)
        return Atom(template.pred, tuple(bind[a] for a in template.args))
    facts = set()
    if force is True:
        number = r.randint(1, min(targets, 3))
    elif force is False:
        number = 0
    else:
        number = r.choices(range(4), weights=(22, 38, 25, 15))[0]
    positive = set(r.sample(target_ids, min(number,targets)))
    # Populate relations with near-miss distractors; never give the network a
    # complete grounded condition truth vector.
    for tgt in target_ids + extras + [actor, tool]:
        for idx, clause in enumerate(conds):
            if 'target' not in clause.args:
                continue
            put = (tgt in positive) or (r.random() < .62)
            if put:
                facts.add(ground(clause, tgt))
        if tgt in target_ids and tgt not in positive:
            free_clauses = [c for c in conds if 'target' in c.args]
            drop = r.choice(free_clauses)
            facts.discard(ground(drop, tgt))
    for clause in conds:
        if 'target' not in clause.args:
            if r.random() < (.99 if force is True else .85):
                facts.add(ground(clause, target_ids[0]))
    # Generate closely related but imperfect facts with the SAME predicates.
    for clause in conds:
        for _ in range(r.randrange(2, 8)):
            args = tuple(r.choice(all_ids) for _ in clause.args)
            facts.add(Atom(clause.pred, args))
    for target in target_ids:
        if r.random() < .5:
            facts.add(ground(add[0], target))
        if rem and r.random() < .7:
            facts.add(ground(rem[0], target))
    # Irrelevant facts must be preserved and present under different identities.
    for _ in range(r.randrange(2, 6)):
        facts.add(Atom(prefix + 'other_' + str(r.randrange(4)),
                       (r.choice(all_ids),r.choice(all_ids))))
    return World(entities, frozenset(facts), {act.name:rule}), act


def eight_step_story():
    """Independent multi-action world; actor/key/door selection varies by step."""
    ids = ('Anna','Ben','red','blue','north','west','east','south')
    take = RelationalRule('take', ('actor',), 'target',
                          (Atom('key_near', ('actor','target')),
                           Atom('available', ('target',))),
                          (Atom('holds', ('actor','target')),),
                          (Atom('available', ('target',)),))
    transfer = RelationalRule('transfer', ('giver','receiver'), 'target',
                              (Atom('holds', ('giver','target')),
                               Atom('allowed', ('receiver','target'))),
                              (Atom('holds', ('receiver','target')),),
                              (Atom('holds', ('giver','target')),))
    unlock = RelationalRule('unlock', ('actor','tool'), 'target',
                            (Atom('holds', ('actor','tool')),
                             Atom('fits', ('tool','target')),
                             Atom('near', ('actor','target'))),
                            (Atom('opened', ('target',)),),
                            (Atom('locked', ('target',)),))
    facts = {Atom('key_near', ('Anna','red')),Atom('available',('red',)),
             Atom('key_near', ('Ben','blue')),Atom('available',('blue',)),
             Atom('allowed', ('Ben','red')),
             Atom('fits', ('red','north')),Atom('fits', ('red','west')),
             Atom('fits', ('blue','east')),
             Atom('near', ('Anna','north')),Atom('near', ('Ben','west')),
             Atom('near', ('Ben','east')),
             *(Atom('locked',(x,)) for x in ('north','west','east','south'))}
    world=World({v:'entity' for v in ids},frozenset(facts),
                {'take':take,'transfer':transfer,'unlock':unlock})
    actions=[Action('unlock',('Anna','red')),
             Action('take',('Anna',)),
             Action('unlock',('Anna','red')),
             Action('transfer',('Anna','Ben')),
             Action('unlock',('Anna','red')),
             Action('unlock',('Ben','red')),
             Action('take',('Ben',)),
             Action('unlock',('Ben','blue'))]
    return world,actions
