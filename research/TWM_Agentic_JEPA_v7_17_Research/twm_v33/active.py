"""Active experiments with neural candidate-world predictions.

Input contract: user supplies a finite set of *hypothesized explicit rule sets*,
public initial facts, and a resettable menu of probes. v3.0 produces predicted
outcomes for each hypothesis. Bayesian bookkeeping measures partition entropy
and updates weights using EXTERNALLY OBSERVED outcomes. The simulator/oracle is
never imported here. No claims of automatically inventing hypotheses.

Crucial caveat: information gain and posterior normalization are mathematical
planning infrastructure, NOT a trained neural policy; only transition semantics
are predicted by the learned RuleConditionedTransition.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections import defaultdict
from typing import Dict,Tuple,Sequence,Optional
import math, random
from twm.schema import World, Action, Rule, Atom
from twm_v30.model import predict as neural_transition


@dataclass(frozen=True)
class Hypothesis:
    name: str
    rules: Dict[str, Rule]


@dataclass(frozen=True)
class Probe:
    name: str
    action: Action
    cost: float = 1.0
    def __post_init__(self):
        if self.cost <= 0 or not math.isfinite(self.cost):
            raise ValueError('Probe cost must be finite and positive')


@dataclass(frozen=True)
class Outcome:
    valid: bool
    facts: frozenset[Atom]
    @classmethod
    def from_prediction(cls, prediction):
        return cls(bool(prediction.valid), frozenset(prediction.state.facts))


@dataclass(frozen=True)
class Proposal:
    probe: Optional[Probe]
    expected_information: float
    information_per_cost: float
    status: str
    predictions: Dict[str,Outcome]


def entropy(weights:Sequence[float]):
    return -sum(w*math.log(w,2) for w in weights if w>0)


class ActiveWorldLearner:
    """Belief state across resettable counterfactual experiments.

    - Each candidate has its own hypothesized rules, but same public facts.
    - Neural transitions are queried as hypotheses, never executed as truth.
    - With no informative available experiment, report unidentifiable.
    - External observations are required to update beliefs.
    - If an observation is predicted by no candidate, report model_mismatch.
    """
    def __init__(self, predictor, world:World, hypotheses:Sequence[Hypothesis],
                 probes:Sequence[Probe], prior=None, observation_noise=.02):
        if len(hypotheses)<2 or len(set(h.name for h in hypotheses))!=len(hypotheses):
            raise ValueError('Need >=2 uniquely named hypotheses')
        if len(set(p.name for p in probes))!=len(probes):
            raise ValueError('Duplicate probe names')
        if not probes:raise ValueError('No probes')
        if not 0<observation_noise<.5:raise ValueError('noise must be in (0,.5)')
        self.predictor=predictor
        self.world=world.copy()
        self.hypotheses=tuple(hypotheses)
        self.probes=tuple(probes)
        self.belief=([1/len(hypotheses)]*len(hypotheses)) if prior is None else list(prior)
        self._normalize_belief()
        self.noise=observation_noise
        self.used=set()
        self.history=[]
        self._cache={}

    def _normalize_belief(self):
        if len(self.belief)!=len(self.hypotheses) or any((not math.isfinite(p) or p<0) for p in self.belief):
            raise ValueError('Invalid prior')
        z=sum(self.belief)
        if z<=0:raise ValueError('Empty prior support')
        self.belief=[p/z for p in self.belief]

    def _one_prediction(self,hyp:Hypothesis,probe:Probe):
        key=(hyp.name,probe.name)
        if key not in self._cache:
            w=World(dict(self.world.entities),frozenset(self.world.facts),dict(hyp.rules))
            self._cache[key]=Outcome.from_prediction(neural_transition(self.predictor,w,probe.action))
        return self._cache[key]

    def predictions(self,probe:Probe):
        return {h.name:self._one_prediction(h,probe) for h in self.hypotheses}

    def partition(self,probe:Probe):
        d=defaultdict(float)
        for h,w in zip(self.hypotheses,self.belief):
            if w>0:d[self._one_prediction(h,probe)]+=w
        return dict(d)

    def information(self,probe:Probe):
        # Under deterministic hypothesis-specific neural predictions, mutual
        # information I(H; next_state | probe) equals H(predicted outcome).
        return entropy(list(self.partition(probe).values()))

    def suggest(self,budget=float('inf'),rng:Optional[random.Random]=None,strategy='information'):
        options=[p for p in self.probes if p.name not in self.used and p.cost<=budget]
        if not options:return Proposal(None,0.,0.,'no_available_probe',{})
        gain=[(self.information(p),p) for p in options]
        viable=[(g,p) for g,p in gain if g>1e-10]
        if not viable:
            return Proposal(None,0.,0.,'unidentifiable',{})
        if strategy=='information':
            gain_value,probe=max(viable,key=lambda gp:(gp[0]/gp[1].cost,gp[0],-gp[1].cost))
        elif strategy=='random':
            probe=(rng or random).choice(options)
            gain_value=self.information(probe)
        elif strategy=='cheapest':
            probe=min(options,key=lambda p:(p.cost,p.name))
            gain_value=self.information(probe)
        else:raise ValueError('unknown strategy')
        return Proposal(probe,gain_value,gain_value/probe.cost,
                        'informative' if gain_value>1e-10 else 'uninformative',
                        self.predictions(probe))

    def observe(self,probe:Probe,outcome:Outcome):
        if probe.name in self.used:raise ValueError('Probe already executed')
        if probe.name not in {p.name for p in self.probes}:raise ValueError('Unknown probe')
        if not isinstance(outcome,Outcome):raise TypeError('Need explicitly supplied observation')
        predictions=[self._one_prediction(h,probe) for h in self.hypotheses]
        # No hypothesis even approximately agrees with the observation: do not
        # hallucinate a new rule or overconfidently commit to a wrong candidate.
        matches=[(x==outcome) for x in predictions]
        if not any(matches):
            self.history.append({'probe':probe.name,'status':'model_mismatch',
                                 'prior':list(self.belief)})
            return 'model_mismatch'
        old=list(self.belief)
        distinct=len(set(predictions))
        wrong=self.noise/max(1,distinct-1)
        unnorm=[prior*((1-self.noise) if match else wrong)
                for prior,match in zip(old,matches)]
        z=sum(unnorm)
        self.belief=[v/z for v in unnorm]
        self.used.add(probe.name)
        self.history.append({'probe':probe.name,'status':'updated',
                             'prior':old,'posterior':list(self.belief),
                             'observed_valid':outcome.valid,'observed_count':len(outcome.facts)})
        return 'updated'

    def best(self):
        index=max(range(len(self.belief)),key=lambda i:self.belief[i])
        return self.hypotheses[index].name,self.belief[index]

    def summary(self):
        return {'hypotheses':{h.name:round(p,6) for h,p in zip(self.hypotheses,self.belief)},
                'best':self.best(),'entropy_bits':entropy(self.belief),
                'number_experiments':len(self.used), 'history':self.history}
