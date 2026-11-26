"""Independent active-learning benchmark; oracle only in twm_v33.data.

All strategies use identical hidden rules and observations. Neural inference
is supplied a fixed candidate list, not the true hypothesis label.
"""
from __future__ import annotations
import argparse,json,random,time
from pathlib import Path
import torch
from twm_v30.model import load
from .active import ActiveWorldLearner,Outcome
from twm.schema import World
from twm.oracle import step  # symbolic reference ONLY in evaluation harness
from .data import generate


class SymbolicReference(ActiveWorldLearner):
    """EVAL ONLY: exact hypothesis predictions using oracle rule interpreter.

    It shares the same Bayesian information-gain chooser with the neural
    active learner. Never called by inference-time twm_v33.active.
    """
    def _one_prediction(self,hyp,probe):
        key=(hyp.name,probe.name)
        if key not in self._cache:
            w=World(dict(self.world.entities),frozenset(self.world.facts),dict(hyp.rules))
            post,valid=step(w,probe.action)
            self._cache[key]=Outcome(bool(valid),frozenset(post.facts))
        return self._cache[key]


def run_episode(model,episode,policy='information',seed=0,budget=6.,max_steps=5):
    learner_type=SymbolicReference if policy=='symbolic_information' else ActiveWorldLearner
    agent=learner_type(model,episode.initial,episode.hypotheses,episode.probes)
    rng=random.Random(seed)
    steps=0;spent=0.;mismatch=0
    trace=[]
    while steps<max_steps and spent<budget:
        if agent.best()[1]>=.95:break
        proposal=agent.suggest(budget=budget-spent,rng=rng,strategy=('information' if policy=='symbolic_information' else policy))
        if proposal.probe is None:break
        measured=episode.measure(proposal.probe)
        # Here the EVAL harness is the external experimental environment.
        st=agent.observe(proposal.probe,measured)
        mismatch+=int(st=='model_mismatch')
        spent+=proposal.probe.cost
        steps+=1
        trace.append({'probe':proposal.probe.name,'information_bits':round(proposal.expected_information,5),
                      'status':st,'true_outcome_in_predictions':measured in proposal.predictions.values(),
                      'best_probability':round(agent.best()[1],5)})
        if st=='model_mismatch':break
    guess,confidence=agent.best()
    solved=(guess==episode.hypotheses[episode.truth_index].name and confidence>=.95)
    return {'solved':solved,'steps':steps,'cost':round(spent,3),'confidence':round(confidence,5),
            'entropy_bits':round(agent.summary()['entropy_bits'],5),'mismatch':mismatch,
            'trace':trace}


def benchmark(seed=33001,n=60,budget=6.,max_steps=5,save=None,challenge=False):
    torch.set_num_threads(1)
    model=load('checkpoints/twm_v30_rules.pt')
    clock=time.time()
    policies=('information','random','cheapest','symbolic_information')
    results={k:[] for k in policies}
    episodes=[]
    for i in range(n):
        ep=generate(seed+1009*i,n_hypotheses=(3,4,5,6,7)[i%5],
                    n_probes=(6,7,8)[i%3],distractors=(1,2,3)[i%3],split='eval',
                    challenge=challenge)
        episodes.append(ep)
        for policy in policies:
            results[policy].append(run_episode(model,ep,policy,seed+7*i,budget,max_steps))
    summary={}
    for policy,cases in results.items():
        solved=sum(a['solved'] for a in cases)
        summary[policy]={'solved':solved,'n':n,'solved_rate':round(solved/n,4),
                         'mean_steps':round(sum(a['steps'] for a in cases)/n,3),
                         'mean_cost':round(sum(a['cost'] for a in cases)/n,3),
                         'mismatches':sum(a['mismatch'] for a in cases),
                         'mean_final_entropy_bits':round(sum(a['entropy_bits'] for a in cases)/n,4)}
    obj={'seed':seed,'tasks':n,'budget':budget,'max_steps':max_steps,
         'candidate_hypotheses':'3..7 explicit alternatives supplied (no hypothesis invention)',
         'challenge_unseen_arity_four':challenge,
         'oracle_usage':'benchmark feedback and a separate explicit symbolic reference; never in inference',
         'planning':'analytical information gain from learned v3.0 neural transitions; no learned acquisition network',
         'world_generator':'different hidden rule combinations, same synthetic typed rule grammar',
         'results':summary,'elapsed_seconds':round(time.time()-clock,3)}
    if save:
        p=Path(save);p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf-8')
    return obj

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--n',type=int,default=60)
    ap.add_argument('--seed',type=int,default=33001)
    ap.add_argument('--budget',type=float,default=6.)
    ap.add_argument('--save',default='results_v33/benchmark_seed_a.json')
    ap.add_argument('--challenge',action='store_true')
    args=ap.parse_args()
    result=benchmark(args.seed,args.n,args.budget,save=args.save,challenge=args.challenge)
    print(json.dumps(result,indent=2,ensure_ascii=False))
