"""v4.13: restricted, explicit causal-program hypothesis induction from interventions.

Inference uses only externally supplied before/after measurements. It does NOT
import synthetic truth or execute experiments. Program enumeration and active
experimental design are SYMBOLIC; ProgramRecognitionNet is actually trained.
Only three observed Boolean context inputs and a small transparent grammar are
supported; novel/unidentifiable laws are not magically recovered.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections import defaultdict
from itertools import combinations, product
import math
import numpy as np
import torch
from torch import nn
from twm_v410.model import CONTEXTS, SemanticDecision
from twm_v412.model import (JointDiscoverySession, _latent_log_evidence,
                             _posterior_bit, _entropy)

@dataclass(frozen=True)
class Law:
    name: str
    truth: tuple[int,...]
    complexity: int

def _make_laws():
    found={}
    for n in (1,2,3):
        for dims in combinations(range(3),n):
            for flips in product((0,1),repeat=n):
                for op in ('and','or','xor','majority'):
                    if op=='majority' and n!=3:continue
                    if op in ('and','or') and n==1 and any(flips):pass
                    truth=[]
                    for ctx in CONTEXTS:
                        z=[ctx[i]^f for i,f in zip(dims,flips)]
                        if op=='and':result=int(all(z))
                        elif op=='or':result=int(any(z))
                        elif op=='xor':result=sum(z)%2
                        else:result=int(sum(z)>=2)
                        truth.append(result)
                    bits=tuple(truth)
                    cname=op+'('+','.join(('~' if f else '')+f'c{i}' for i,f in zip(dims,flips))+')'
                    complexity=n+sum(flips)+(op=='majority')
                    if bits not in found or (complexity,cname)<(found[bits].complexity,found[bits].name):
                        found[bits]=Law(cname,bits,complexity)
    return tuple(sorted(found.values(),key=lambda x:(x.complexity,x.name)))

LAWS=_make_laws()
N_LAWS=len(LAWS)
TRUTH=np.asarray([law.truth for law in LAWS],dtype=np.float64)
# Explicit, documented description-length prior; NO oracle-derived prior.
PRIOR=np.array([math.exp(-.28*(law.complexity-1)) for law in LAWS],dtype=float)
PRIOR/=PRIOR.sum()
LOG_PRIOR=np.log(PRIOR)
GRAMMAR_MASS=.91
FEATURE_DIM=24

class ProgramRecognitionNet(nn.Module):
    """Amortized neural law classifier trained on incomplete noisy traces."""
    def __init__(self,hidden=96):
        super().__init__();self.hidden=hidden
        self.net=nn.Sequential(nn.Linear(FEATURE_DIM,hidden),nn.GELU(),
               nn.Linear(hidden,hidden),nn.GELU(),nn.Linear(hidden,N_LAWS))
    def forward(self,x):return self.net(x)

def observation_features(hist):
    """Use only measured bit lists keyed by 0..7. Absent contexts stay masked."""
    mean=[];counts=[];disagreement=[]
    for i in range(8):
        values=hist.get(i,[])
        mean.append(sum(values)/len(values) if values else .5)
        counts.append(min(len(values)/4.,1.))
        disagreement.append(2*min(sum(values),len(values)-sum(values))/len(values) if values else 0.)
    return torch.tensor([*mean,*counts,*disagreement],dtype=torch.float32)

def _logsumexp(a):
    vals=np.asarray(a,dtype=np.float64)
    mx=vals.max()
    return float(mx+np.log(np.exp(vals-mx).sum()))

def _raw_ll(hist,eps):
    positive=np.zeros(8,dtype=float);negative=np.zeros(8,dtype=float)
    for idx,measurements in hist.items():
        if idx not in range(8):raise ValueError('context must be 0..7')
        if any(v not in (0,1) for v in measurements):raise ValueError('invalid measured bit')
        positive[idx]=sum(measurements)
        negative[idx]=len(measurements)-positive[idx]
    correct=TRUTH@positive + (1-TRUTH)@negative
    wrong=TRUTH@negative + (1-TRUTH)@positive
    return correct*math.log1p(-eps)+wrong*math.log(eps)

def _free_logz(hist,eps):
    return sum(_latent_log_evidence(vals,eps) for vals in hist.values())

def _combine(a,b):
    out=defaultdict(list)
    for h in (a,b):
        for idx,vals in h.items():out[idx].extend(vals)
    return out

@dataclass(frozen=True)
class LawPosterior:
    candidates: tuple
    probability_unstructured: float
    predicted_bit_probabilities: tuple
    entropy: float

class ProgramEvidence:
    def __init__(self,noise=.06,grammar_mass=GRAMMAR_MASS):
        if not 0<noise<.5:raise ValueError('noise must be in (0,0.5)')
        if not 0<grammar_mass<1:raise ValueError('grammar_mass must be in (0,1)')
        self.noise=float(noise);self.grammar_mass=float(grammar_mass)
        self._cache={};self._posterior_cache={}
    @staticmethod
    def _key(hist):
        return tuple(sorted((idx,len(vals),sum(vals)) for idx,vals in hist.items() if vals))
    def _components(self,hist):
        key=self._key(hist)
        if key in self._cache:return self._cache[key]
        log_g=LOG_PRIOR+_raw_ll(hist,self.noise)
        lg=_logsumexp(log_g)
        lu=_free_logz(hist,self.noise)
        z=_logsumexp([math.log(self.grammar_mass)+lg,
                      math.log(1-self.grammar_mass)+lu])
        weights=np.exp(log_g+math.log(self.grammar_mass)-z)
        result=(float(z),weights,float(math.exp(math.log(1-self.grammar_mass)+lu-z)))
        if len(self._cache)>20000:self._cache.clear();self._posterior_cache.clear()
        self._cache[key]=result
        return result
    def evidence(self,hist):return self._components(hist)[0]
    def pair_log_bayes_factor(self,one,other):
        return self.evidence(_combine(one,other))-self.evidence(one)-self.evidence(other)
    def posterior(self,hist,top=6):
        key=(self._key(hist),top)
        if key in self._posterior_cache:return self._posterior_cache[key]
        _,w,novel=self._components(hist)
        free=[_posterior_bit(hist.get(i,[]),self.noise) for i in range(8)]
        probabilities=list(map(float,TRUTH.T@w +novel*np.asarray(free)))
        idx=sorted(range(N_LAWS),key=lambda j:-w[j])[:top]
        candidates=tuple((LAWS[j].name,float(w[j])) for j in idx)
        entropy=_entropy(np.r_[w,novel])
        result=LawPosterior(candidates,novel,tuple(probabilities),entropy)
        self._posterior_cache[key]=result
        return result
    def bit(self,hist,context):
        return self.posterior(hist,top=0).predicted_bit_probabilities[CONTEXTS.index(tuple(context))]

class ProgramDiscoverySession(JointDiscoverySession):
    """Explicit competing program hypotheses, alongside partial graph mapping.

    Does not run experiments. Source *and* target may omit inaccessible contexts.
    Pre-existing v4.12 validation for externally measured outcomes is inherited.
    """
    def __init__(self,model,source_demo,target,action,error_rate=.06,
                 novel_prior=.20,threshold=.88,activation_threshold=.88,
                 min_source_contexts=3,min_target_contexts=2):
        super().__init__(model,source_demo,target,action,error_rate=error_rate,
                         novel_prior=novel_prior,threshold=threshold,
                         min_target_contexts=min_target_contexts,
                         source_bit_threshold=activation_threshold)
        self.programs=ProgramEvidence(error_rate)
        self.activation_threshold=float(activation_threshold)
        self.min_source_contexts=int(min_source_contexts)
        self._predict_cache={}
        # Unlike v4.12, allow multiple simultaneously unmatched causal links.
        # Exhaustive *structural* mapping enumeration is still a restriction.
        from collections import Counter
        assignments=[]
        for perm in product((None,*self.source_relations),repeat=len(self.relations)):
            used=[x for x in perm if x is not None]
            if len(used)!=len(set(used)):continue
            assignments.append(tuple(perm))
        groups=Counter(perm.count(None) for perm in assignments)
        masses=[math.comb(len(self.relations),k)*novel_prior**k*(1-novel_prior)**(len(self.relations)-k)
                for k in range(len(self.relations)+1)]
        weights=[masses[perm.count(None)]/groups[perm.count(None)] for perm in assignments]
        self.assignments=tuple(assignments)
        self.labels=tuple(self.relations[perm.index(self.source_main)] if self.source_main in perm else None
                          for perm in assignments)
        self.priors=np.asarray(weights,dtype=float)
        self.priors/=self.priors.sum()

    def _logs(self):
        lbf={(s,t):self.programs.pair_log_bayes_factor(
                      self.measurements['source'][s],self.measurements['target'][t])
             for s in self.source_relations for t in self.relations}
        logw=np.log(self.priors)
        for i,perm in enumerate(self.assignments):
            logw[i]+=sum(lbf[s,t] for s,t in zip(perm,self.relations) if s is not None)
        return logw

    def update(self,obs):
        super().update(obs)
        self._predict_cache={}

    def _predictive_for_hypothesis(self,side,rel,idx,assignment):
        if side=='source':
            src=rel;dst=self.relations[assignment.index(src)] if src in assignment else None
        else:
            dst=rel;src=assignment[self.relations.index(dst)]
        key=(src,dst)
        if key not in self._predict_cache:
            h=_combine(self.measurements['source'][src],self.measurements['target'][dst]) if (src and dst) else (
              self.measurements['source'][src] if src else self.measurements['target'][dst])
            self._predict_cache[key]=self.programs.posterior(h,top=0).predicted_bit_probabilities
        p=self._predict_cache[key][idx]
        return self.error_rate+(1-2*self.error_rate)*p

    def bit_probability(self,side,relation,context):
        return self.programs.bit(self.measurements[side][relation],context)

    def hypotheses(self,side='source',relation=None,top=6):
        if side not in self.measurements:raise ValueError('unknown side')
        if relation is None and side=='source':relation=self.source_main
        if relation not in self.measurements[side]:raise ValueError('unknown relation')
        return self.programs.posterior(self.measurements[side][relation],top=top)

    def neural_hypotheses(self,side='source',relation=None,top=5):
        """Auxiliary *trained* amortized hypotheses, not guaranteed calibrated."""
        if self.model is None:return ()
        if relation is None and side=='source':relation=self.source_main
        with torch.no_grad():
            logits=self.model(observation_features(self.measurements[side][relation])[None])
            weights=torch.softmax(logits,dim=-1)[0]
            ids=weights.topk(min(top,N_LAWS)).indices.tolist()
        return tuple((LAWS[i].name,float(weights[i])) for i in ids)

    def plan(self,available_source=CONTEXTS,available_target=CONTEXTS,
             policy='program',allow_repeats=True,holdout_source=None):
        if policy in ('joint','uniform'):
            return super().plan(available_source,available_target,
                    policy=policy,allow_repeats=allow_repeats,holdout_source=holdout_source)
        if policy!='program':raise ValueError('unknown policy')
        allowed={'source':tuple(sorted({CONTEXTS.index(tuple(c)) for c in available_source})),
                 'target':tuple(sorted({CONTEXTS.index(tuple(c)) for c in available_target}))}
        post=self.posterior()
        best=None
        for side,rels in (('source',self.source_relations),('target',self.relations)):
            for rel in rels:
                h=self.measurements[side][rel]
                lawpost=self.programs.posterior(h,top=0)
                # Vectorized exact binary mutual information for all 8 contexts
                # and all assignment hypotheses, equivalent to _info_gain.
                predicted=[]
                for assignment in post.assignments:
                    if side=='source':
                        src=rel
                        dst=self.relations[assignment.index(src)] if src in assignment else None
                    else:
                        dst=rel
                        src=assignment[self.relations.index(dst)]
                    key=(src,dst)
                    if key not in self._predict_cache:
                        self._predictive_for_hypothesis(side,rel,0,assignment)
                    predicted.append(self._predict_cache[key])
                pmat=self.error_rate+(1-2*self.error_rate)*np.asarray(predicted)
                marginal=post.weights@pmat
                def bh(q):
                    q=np.clip(q,1e-12,1-1e-12)
                    return -q*np.log2(q)-(1-q)*np.log2(1-q)
                all_mi=np.maximum(0.,bh(marginal)-post.weights@bh(pmat))
                for idx in allowed[side]:
                    count=len(h.get(idx,[]))
                    if count and not allow_repeats:continue
                    p=lawpost.predicted_bit_probabilities[idx]
                    # Epistemic uncertainty is assessed by disagreement among
                    # explicit program hypotheses, not just a 0.5 bit average.
                    law_uncertainty=4*p*(1-p)
                    match_ig=all_mi[idx]
                    other=self.measurements['target' if side=='source' else 'source']
                    overlap=sum(bool(other[r].get(idx)) for r in other)
                    exploration=(.14 if count==0 else 0.)+.06*min(2,overlap)*(count==0)
                    priority=(.22 if side=='source' and rel==self.source_main else 0.)
                    score=.63*match_ig+.27*law_uncertainty/(1+count)+exploration+priority/(1+count)
                    candidate=(score,-count,int(side=='source'),-idx,-rels.index(rel))
                    if best is None or candidate>best[0]:best=(candidate,side,rel,idx)
        if best is None:return None
        from twm_v412.model import CrossProbeRequest
        return CrossProbeRequest(best[1],best[2],CONTEXTS[best[3]])

    def decision(self,context,neural_gate=False):
        post=self.posterior()
        best=max(post.main_probs,key=post.main_probs.get)
        conf=post.main_probs[best]
        idx=CONTEXTS.index(tuple(context))
        h=self.measurements['source'][self.source_main]
        if len([x for x in h.values() if x])<self.min_source_contexts:
            return SemanticDecision('abstained',None,conf,{'reason':'insufficient_source_contexts'})
        src=self.programs.posterior(h)
        bit=src.predicted_bit_probabilities[idx]
        if min(bit,1-bit)>1-self.activation_threshold:
            return SemanticDecision('abstained',None,conf,{
                  'reason':'source_law_ambiguous','source_activation_probability':bit,
                  'competing_hypotheses':src.candidates})
        if sum(bool(v) for v in self.measurements['target'][best].values())<self.min_target_contexts:
            return SemanticDecision('abstained',None,conf,{'reason':'insufficient_target_contexts'})
        if conf<self.threshold:
            return SemanticDecision('abstained',None,conf,{'reason':'mapping_uncertain',
                                        'novel_probability':post.novel_prob})
        if neural_gate and self.model is not None:
            raw=self.neural_hypotheses('source',self.source_main,top=N_LAWS)
            law_by_name={law.name:law for law in LAWS}
            p_neural=sum(weight*law_by_name[name].truth[idx] for name,weight in raw)
            if abs(p_neural-bit)>.54:
                return SemanticDecision('abstained',None,conf,{
                    'reason':'neural_disagreement','neural_bit_probability':p_neural})
        return SemanticDecision('matched',best,conf,{
            'source_activation_probability':bit,'novel_probability':post.novel_prob,
            'source_program_hypotheses':src.candidates})

def load(path='checkpoints/twm_v413_program.pt'):
    data=torch.load(path,map_location='cpu',weights_only=True)
    if data.get('version')!='v413' or data.get('n_laws')!=N_LAWS:
        raise ValueError('wrong program checkpoint')
    m=ProgramRecognitionNet(data['hidden']);m.load_state_dict(data['state_dict'])
    return m.eval()
