"""Training-only counterfactual relation-mode families; no runtime oracle.

Every base world/action/numeric-law is held fixed while the relation policy is
varied over all modes. Gold next states are produced only for learning/evaluation.
"""
import numpy as np
from twm_v61.scenarios import sample
from twm_v63.world import JointLaw, REL_MODES
from twm_v63.teacher import reference_next


def contrastive_cases(seed: int, base_worlds: int, nlo=5, nhi=12):
    rng = np.random.default_rng(seed)
    cases=[]
    for i in range(base_worlds):
        world,action,numeric_law=sample(rng,nlo,nhi,1,5,
                                         desired=(i % 2 == 0),rare_names=True)
        for mode in REL_MODES:
            law=JointLaw(numeric_law,mode)
            next_world,accept=reference_next(world,action,law)
            cases.append((world,action,law,next_world,accept))
    return cases
