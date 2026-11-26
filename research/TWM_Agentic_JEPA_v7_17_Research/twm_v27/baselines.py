"""Non-neural baselines. Intended to expose what an ordinary algorithm solves."""
from .model import candidate_table

def intersection_minus_controls(observations):
    """Observed in *every* acted pair and *no* negative control."""
    patterns,change_sets=candidate_table(observations)
    positives=[changes for obs,changes in zip(observations,change_sets) if obs.performed]
    controls=[changes for obs,changes in zip(observations,change_sets) if not obs.performed]
    return frozenset(p for p in patterns if all(p in cs for cs in positives)
                     and all(p not in cs for cs in controls))

def majority_difference(observations):
    """More frequent in acted than unacted pairs; no trained parameters."""
    patterns,change_sets=candidate_table(observations)
    positives=[changes for obs,changes in zip(observations,change_sets) if obs.performed]
    controls=[changes for obs,changes in zip(observations,change_sets) if not obs.performed]
    return frozenset(p for p in patterns if
                     sum(p in cs for cs in positives)/len(positives)>.5 and
                     sum(p in cs for cs in positives)/len(positives) >
                     (sum(p in cs for cs in controls)/len(controls) if controls else 0))


def paired_difference(observations, min_fraction=.51):
    """Strong symbolic baseline: action-only changes in matched experiments."""
    patterns,sets=candidate_table(observations)
    paired={}
    for i,obs in enumerate(observations):
        if obs.group_id is not None:
            paired.setdefault(obs.group_id,{})[obs.performed]=i
    complete=[x for x in paired.values() if True in x and False in x]
    if not complete: return frozenset()
    return frozenset(p for p in patterns if sum(
        p in sets[x[True]] and p not in sets[x[False]] for x in complete
    )/len(complete) >=min_fraction)

def paired_any_difference(observations):
    """Strong symbolic upper baseline under *perfectly matched* background.

    Every action-only difference in any paired trial is selected. In real
    experiments, measurement noise / imperfect matching breaks this assumption.
    """
    patterns,sets=candidate_table(observations)
    groups={}
    for i,o in enumerate(observations):
        if o.group_id is not None:groups.setdefault(o.group_id,{})[o.performed]=i
    complete=[g for g in groups.values() if True in g and False in g]
    return frozenset(p for p in patterns if any(
        p in sets[g[True]] and p not in sets[g[False]] for g in complete))
