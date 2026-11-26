"""Noise-aware behavioral correspondence with repeated *external* measurements.

This inference module does not import any simulator, hidden world law, or target
truth map. A controlled probe is an explicit affordance supplied by a real or
synthetic external environment, never computed during inference.

The planner is a transparent Bayesian information-gain algorithm. The trainable
network is a secondary evidence quality gate, not the causal experiment policy.
The symbolic Bayesian control can use exactly the same posterior without it.
"""
from collections import defaultdict
from dataclasses import dataclass
from itertools import permutations
import math
import numpy as np
import torch
from torch import nn
from twm_v410.model import (BehavioralSession,ProbeRequest,SemanticDecision,
                            CONTEXTS,read_probe,relation_endpoints,VerifiedTransfer)
from twm_v47.model import transition_predict as graph_predict
from twm.schema import Atom

FEATURE_DIM=36


def repeat_features(source,history):
    """Features are computed strictly from recorded measurements.

    history: {context_index: [bit from independent observation, ...]}.
    """
    vals=[float(sum(history.get(i,[])))/max(1,len(history.get(i,[]))) for i in range(8)]
    masks=[float(bool(history.get(i,[]))) for i in range(8)]
    counts=[min(1.,len(history.get(i,[]))/5.) for i in range(8)]
    total=sum(len(v) for v in history.values())
    disagree=sum(abs(int(x)-int(source[i])) for i,obs in history.items() for x in obs)
    conflict=sum(min(sum(obs),len(obs)-sum(obs)) for obs in history.values())
    extra=[disagree/max(1,total),sum(masks)/8.,min(1.,total/32.),conflict/max(1,total)]
    return torch.tensor([*map(float,source),*vals,*masks,*counts,*extra],dtype=torch.float32)


class RepeatEvidenceNet(nn.Module):
    def __init__(self,hidden=48):
        super().__init__();self.hidden=hidden
        self.net=nn.Sequential(nn.Linear(FEATURE_DIM,hidden),nn.GELU(),
                               nn.Linear(hidden,hidden),nn.GELU(),nn.Linear(hidden,1))
    def forward(self,x):return self.net(x).squeeze(-1)


@dataclass(frozen=True)
class Posterior:
    hypotheses: tuple
    weights: np.ndarray
    labels: tuple
    main_probs: dict
    novel_prob: float


def _entropy(v):
    v=np.asarray(v,dtype=float)
    return float(-(v[v>1e-15]*np.log2(v[v>1e-15])).sum())


class RepairSession(BehavioralSession):
    """Posteriors over injective mappings + an explicit unknown-law option.

    An 'unknown' hypothesis drops the source effect relation entirely: no
    existing target relation can be safely substituted for it. Since source
    profiles are fully measured, there are at most 4! + 4! hypotheses.
    """
    def __init__(self,model,source_demo,source_observations,target,action,
                 error_rate=.06,novel_prior=.20,decision_threshold=.91,
                 min_observations=1,min_distinct_contexts=5):
        if not 0.<error_rate<.5:raise ValueError('error_rate must be in (0,.5)')
        if not 0.<novel_prior<1.:raise ValueError('novel_prior must be in (0,1)')
        super().__init__(model,source_demo,source_observations,target,action,
                         min_observations=min_observations)
        self.error_rate=float(error_rate)
        self.novel_prior=float(novel_prior)
        self.decision_threshold=float(decision_threshold)
        self.min_distinct_contexts=int(min_distinct_contexts)
        self.measurements=defaultdict(lambda:defaultdict(list))
        self._observation_objects=[]
        self.relations=tuple(sorted(self.target_links))
        self.laws=tuple(sorted(self.source_profiles))
        n=len(self.relations)
        if n>6:raise ValueError('maximum six candidate relations')
        self.assignments=[]
        self.classes=[]
        self.priors=[]
        # All normal one-to-one assignments are considered.
        for perm in permutations(self.laws):
            mapping=tuple(perm)
            self.assignments.append(mapping)
            self.classes.append(self.relations[mapping.index(self.source_main)])
            self.priors.append((1.-self.novel_prior)/math.factorial(n))
        # Entirely new effect: the source-main law has no target equivalent.
        others=tuple(x for x in self.laws if x!=self.source_main)
        for absent in range(n):
            for perm in permutations(others):
                mapping=list(perm);mapping.insert(absent,None)
                self.assignments.append(tuple(mapping))
                self.classes.append(None)
                self.priors.append(self.novel_prior/math.factorial(n))
        self.assignments=tuple(self.assignments)
        self.classes=tuple(self.classes)
        self.priors=np.asarray(self.priors,dtype=np.float64)
        # Class array (hypotheses, candidate relation, context) for planning.
        self.bits=np.asarray([[[self.source_profiles[l][idx] if l is not None else .5
                                  for idx in range(8)] for l in m]
                              for m in self.assignments],dtype=np.float64)

    def update(self,observation):
        if any(observation is seen for seen in self._observation_objects):
            raise ValueError('same measurement object cannot be counted twice')
        base_target={a for a in self.target.facts if not a.pred.startswith('ctx_')}
        if observation.before.entities!=self.target.entities or {
            a for a in observation.before.facts if not a.pred.startswith('ctx_')
        }!=base_target:raise ValueError('target probe world differs from target state')
        idx,val=read_probe(observation,self.anchor)
        relation=observation.request.relation
        if relation not in self.target_links:raise ValueError('unknown target relation')
        self._observation_objects.append(observation)
        self.measurements[relation][idx].append(int(val))
        # Keep legacy target_evidence limited to majority summaries, not raw data.
        self.target_evidence[relation][idx]=int(sum(self.measurements[relation][idx])*2>=len(self.measurements[relation][idx]))
        self.probe_history.append((relation,idx,val))

    def _predictive_bits(self,rel,idx):
        """One-step predictive probability under every mapping hypothesis.

        An unrepresented law has a FIXED, initially unknown response bit per
        context, rather than an independent fair coin at every replicate.
        Repeated target measurements update the posterior on that latent bit.
        """
        j=self.relations.index(rel)
        b=self.bits[:,j,idx]
        p=b*(1.-self.error_rate)+(1.-b)*self.error_rate
        unknown=(b==.5)
        if np.any(unknown):
            observed=self.measurements[rel].get(idx,[])
            ones=sum(observed);zeros=len(observed)-ones
            e=self.error_rate
            a=ones*math.log(1-e)+zeros*math.log(e)
            z=ones*math.log(e)+zeros*math.log(1-e)
            p_latent=math.exp(a-np.logaddexp(a,z))
            p=np.where(unknown,p_latent*(1-e)+(1-p_latent)*e,p)
        return p

    def posterior(self):
        logp=np.log(self.priors)
        eps=self.error_rate
        for j,rel in enumerate(self.relations):
            for idx,observations in self.measurements[rel].items():
                b=self.bits[:,j,idx]
                pred_p=b*(1.-eps)+(1.-b)*eps
                ones=sum(observations);zeros=len(observations)-ones
                known=ones*np.log(pred_p)+zeros*np.log(1.-pred_p)
                # Integrate over a single latent bit, fixed across repeated
                # measurements. Without this correction, extra replicates
                # systematically punish a coherent unknown law.
                a=ones*math.log(1-eps)+zeros*math.log(eps)
                z=ones*math.log(eps)+zeros*math.log(1-eps)
                unknown=float(np.logaddexp(a,z)-math.log(2.))
                logp+=np.where(b==.5,unknown,known)
        weights=np.exp(logp-logp.max());weights/=weights.sum()
        marginal={r:float(sum(w for w,c in zip(weights,self.classes) if c==r))
                  for r in self.relations}
        novel=float(sum(w for w,c in zip(weights,self.classes) if c is None))
        return Posterior(self.assignments,weights,self.classes,marginal,novel)

    def plan(self,available_contexts=CONTEXTS,policy='falsify',allow_repeats=True):
        """Maximize expected entropy reduction about WHICH target link is source-main.

        With independent measurement noise, repeating a noisy experiment carries
        information. No truth table for target is consulted.
        """
        allowed=tuple(sorted({CONTEXTS.index(tuple(b)) for b in available_contexts}))
        if not allowed:return None
        post=self.posterior()
        classes=tuple(self.relations)+(None,)
        current=np.array([post.main_probs[r] for r in self.relations]+[post.novel_prob])
        baseline=_entropy(current)
        full_entropy=_entropy(post.weights)
        current_best=max(post.main_probs,key=post.main_probs.get)
        current_prob=post.main_probs[current_best]
        best=None
        for j,rel in enumerate(self.relations):
            for idx in allowed:
                count=len(self.measurements[rel][idx])
                if not allow_repeats and count:continue
                p=self._predictive_bits(rel,idx)
                pred1=float(np.dot(post.weights,p))
                pred0=1.-pred1
                ig=baseline
                full_ig=full_entropy
                for result,pr in ((1,pred1),(0,pred0)):
                    if pr<=1e-12:continue
                    updated=(post.weights*(p if result else 1.-p))/pr
                    masses=np.asarray([sum(w for w,c in zip(updated,post.labels) if c==key)
                                       for key in classes])
                    ig-=pr*_entropy(masses)
                    full_ig-=pr*_entropy(updated)
                ig=.70*ig+.30*full_ig
                # Falsification coverage: test the *currently preferred* match
                # in distinct unobserved contexts, even if a repeat seems to
                # increase posterior confidence faster. This is a deliberate
                # cost of safeguarding against an unrepresented causal law.
                if policy=='falsify' and rel==current_best and current_prob>.50:
                    unique=sum(bool(self.measurements[rel][z]) for z in allowed)
                    if unique<self.min_distinct_contexts and count==0:
                        ig+=.24
                # Tiny incentive to revisit a conflicting measurement instead of
                # indiscriminately collecting many contexts; no truth used.
                if policy=='falsify':
                    top=max(post.main_probs,key=post.main_probs.get)
                    if rel==top and count:
                        vals=self.measurements[rel][idx]
                        discord=min(sum(vals),len(vals)-sum(vals))
                        ig+=.002*discord/(count+1)
                elif policy!='information_gain':raise ValueError('invalid planning policy')
                # Stable tie-break by index/relation; avoids name affecting score.
                candidate=(float(ig),-count,-idx,-j)
                if best is None or candidate>best[0]:best=(candidate,rel,idx)
        return ProbeRequest(best[1],CONTEXTS[best[2]]) if best else None

    @torch.no_grad()
    def decision(self,neural_gate=True,threshold=None):
        post=self.posterior()
        best=max(post.main_probs,key=post.main_probs.get)
        confidence=post.main_probs[best]
        requirement=self.decision_threshold if threshold is None else threshold
        if sum(len(v) for v in self.measurements[best].values())<self.min_observations:
            return SemanticDecision('abstained',None,confidence,{'reason':'insufficient_observations',
                'novel_probability':post.novel_prob})
        if len(self.measurements[best])<self.min_distinct_contexts:
            return SemanticDecision('abstained',None,confidence,{'reason':'incomplete_falsification_coverage',
                'unique_contexts':len(self.measurements[best]),'novel_probability':post.novel_prob})
        if confidence<requirement:
            return SemanticDecision('abstained',None,confidence,{'reason':'posterior_uncertainty',
                'novel_probability':post.novel_prob})
        support=None
        if neural_gate:
            self.model.eval()
            features=repeat_features(self.source_profiles[self.source_main],self.measurements[best])
            support=float(self.model(features[None]).sigmoid().item())
            if support<.45:
                return SemanticDecision('abstained',None,confidence,{'reason':'neural_reliability_veto',
                    'neural_support':support,'novel_probability':post.novel_prob})
        return SemanticDecision('matched',best,confidence,{'neural_support':support,
            'novel_probability':post.novel_prob,'probe_count':len(self.probe_history)})

    @torch.no_grad()
    def predict(self,graph_net,context,neural_gate=True,**kwargs):
        dec=self.decision(neural_gate=neural_gate)
        if dec.status!='matched':
            return VerifiedTransfer('abstained',self.target.copy(),(),dec.confidence,dec.diagnostic)
        if tuple(context) not in CONTEXTS:raise ValueError('invalid context')
        declared={Atom(f'ctx_{i}',(self.anchor,)) for i,b in enumerate(context) if b}
        actual={a for a in self.target.facts if a.pred.startswith('ctx_')}
        if actual!=declared:
            return VerifiedTransfer('abstained',self.target.copy(),(),0.,{'reason':'context_state_mismatch'})
        idx=CONTEXTS.index(tuple(context))
        if self.source_profiles[self.source_main][idx]==0:
            return VerifiedTransfer('unchanged',self.target.copy(),(),dec.confidence,dec.diagnostic)
        normalized={Atom(self.source_main,a.args) if a.pred==dec.relation and len(a.args)>=2
                    else a for a in self.target.facts}
        res=graph_predict(graph_net,self.demo,self.target.with_facts(normalized),self.action,**kwargs)
        if res.status!='predicted':
            return VerifiedTransfer('abstained',self.target.copy(),(),min(dec.confidence,res.confidence),
                                    {'reason':'graph_transfer_rejected','graph_status':res.status})
        facts=set(self.target.facts)
        for atom,sign in res.changes:
            if sign>0:facts.add(atom)
            else:facts.discard(atom)
        return VerifiedTransfer('predicted',self.target.with_facts(facts),res.changes,
            min(dec.confidence,res.confidence),{'target_probes':len(self.probe_history),
                'relation_found_via':'noise_aware_measured_interventions',**dec.diagnostic})


def load(path='checkpoints/twm_v411_reliability.pt'):
    data=torch.load(path,map_location='cpu',weights_only=True)
    if data.get('version')!='v411' or data.get('feature_dim')!=FEATURE_DIM:
        raise ValueError('wrong checkpoint version')
    model=RepeatEvidenceNet(data['hidden'])
    model.load_state_dict(data['state_dict']);model.eval()
    return model
