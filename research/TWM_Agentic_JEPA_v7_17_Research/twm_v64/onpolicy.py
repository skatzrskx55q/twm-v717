"""On-policy *training-only* data collection (DAgger-style expert relabeling).

The teacher is called solely to create labels from neural model's own world.
Invalid model predictions terminate that episode; they are NOT repaired.
Inference uses the unchanged twm_v63.inference.predict() without teacher.
"""
import numpy as np
from twm_v61.scenarios import sample
from twm_v61.world import NumericAction,NumericLaw, OPS, validate
from twm_v63.world import JointLaw, REL_MODES
from twm_v63.teacher import reference_next
from twm_v63.inference import predict


def action_and_law(rng,n):
    actor,source,destination=(int(v) for v in rng.choice(n,3,replace=False))
    a=NumericAction(actor,source,destination,int(rng.integers(1,6)),str(rng.choice(OPS)))
    l=JointLaw(NumericLaw(*[bool(v) for v in (rng.random(3)<[0.25,0.22,0.22])]),
               str(rng.choice(REL_MODES)))
    return a,l


def collect(model,seed=710001,target=900,horizon=12,positive_sampling=False):
    """Collect all labeled model-visited states before any invalid neural prediction.

    An expert can choose balanced training actions, but never computes runtime effects.
    No calls into the teacher's transition code are made by the runtime.
    """
    rng=np.random.default_rng(seed)
    cases=[]; stats=dict(episodes=0,model_steps=0,invalid_episodes=0,changed_labels=0,
                        model_vs_teacher_errors=0,initial_states=0)
    while len(cases)<target:
        state,_,_=sample(rng,7,11,1,5)
        stats['episodes']+=1
        stats['initial_states']+=1
        for _ in range(horizon):
            a,l=action_and_law(rng,len(state.stocks))
            if positive_sampling:
                # Training-only selection for more informative positive and negative actions.
                # Always evaluate oracle from model's current state, never from gold history.
                want=bool(rng.random()<.65)
                for _ in range(25):
                    trial_a,trial_l=action_and_law(rng,len(state.stocks))
                    trial_t,_=reference_next(state,trial_a,trial_l)
                    if (trial_t!=state)==want:
                        a,l=trial_a,trial_l
                        break
            gold,event=reference_next(state,a,l)
            cases.append((state,a,l,gold,event))
            stats['changed_labels']+=int(gold!=state)
            next_state=predict(model,state,a,l)
            stats['model_steps']+=1
            stats['model_vs_teacher_errors']+=int(next_state!=gold)
            try:
                validate(next_state,a,l.numeric)
            except ValueError:
                stats['invalid_episodes']+=1
                break
            state=next_state
            if len(cases)>=target:break
    return cases,stats
