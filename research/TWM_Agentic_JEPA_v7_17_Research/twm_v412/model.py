"""TWM v4.12: jointly active, partially observed cross-world correspondence.

Inference deliberately imports no synthetic laboratory or hidden profiles.  Every
source/target probe is REQUESTED here and must be EXECUTED by an external world.
The posterior integrates a persistent unobserved Boolean response separately for
every relation/context; source and target share that response only under a
candidate correspondence.  Planning is mathematical, not neural.
"""
from collections import defaultdict
from dataclasses import dataclass
from itertools import permutations
import math
import numpy as np
import torch
from torch import nn
from twm.schema import Atom
from twm_v46.model import observed_changes
from twm_v410.model import (CONTEXTS, ProbeRequest, ProbeObservation, SemanticDecision,
                             VerifiedTransfer, relation_endpoints, read_probe)
from twm_v47.model import transition_predict as graph_predict

FEATURE_DIM = 44

@dataclass(frozen=True)
class CrossProbeRequest:
    side: str                       # 'source' or 'target'
    relation: str
    context: tuple

@dataclass(frozen=True)
class CrossObservation:
    side: str
    measurement: ProbeObservation

class JointEvidenceNet(nn.Module):
    """Learned partial-evidence similarity diagnostic; not a ground-truth engine."""
    def __init__(self, hidden=64):
        super().__init__()
        self.hidden=hidden
        self.net=nn.Sequential(nn.Linear(FEATURE_DIM,hidden),nn.GELU(),
             nn.Linear(hidden,hidden),nn.GELU(),nn.Linear(hidden,1))
    def forward(self,x):return self.net(x).squeeze(-1)

def evidence_features(source,target):
    # each: context_index -> list of raw measured bits
    def means(h):return [sum(h.get(i,[]))/max(1,len(h.get(i,[]))) for i in range(8)]
    s,t=means(source),means(target)
    a=[min(1.,len(source.get(i,[]))/3.) for i in range(8)]
    b=[min(1.,len(target.get(i,[]))/3.) for i in range(8)]
    overlap=[float(bool(source.get(i)) and bool(target.get(i))) for i in range(8)]
    diff=[abs(s[i]-t[i])*overlap[i] for i in range(8)]
    total=sum(overlap)
    stats=[total/8.,sum(diff)/max(1,total),sum(a)/8.,sum(b)/8.]
    return torch.tensor([*s,*t,*a,*b,*overlap,*stats],dtype=torch.float32)

def _latent_log_evidence(values,eps):
    n1=sum(values);n0=len(values)-n1
    if not values:return 0.
    a=n1*math.log1p(-eps)+n0*math.log(eps)
    b=n1*math.log(eps)+n0*math.log1p(-eps)
    return float(np.logaddexp(a,b)-math.log(2.))

def _posterior_bit(values,eps):
    n1=sum(values);n0=len(values)-n1
    a=n1*math.log1p(-eps)+n0*math.log(eps)
    b=n1*math.log(eps)+n0*math.log1p(-eps)
    return float(math.exp(a-np.logaddexp(a,b)))

def _entropy(probs):
    p=np.asarray(probs,dtype=float);p=p[p>1e-15]
    return float(-(p*np.log2(p)).sum())

@dataclass(frozen=True)
class JointPosterior:
    assignments: tuple
    weights: np.ndarray
    labels: tuple
    main_probs: dict
    novel_prob: float

class JointDiscoverySession:
    """Both worlds start with NO preloaded response tables.

    The only source clue is a before/after demonstration identifying an effect
    endpoint; all causal response bits are learned from external interventions.
    At most 4 addressable relations, 8 contexts: this is still a restricted
    causal hypothesis language, not a general world-model learner.
    """
    def __init__(self,model,source_demo,target,action,error_rate=.06,
                 novel_prior=.2,threshold=.91,min_target_contexts=3,
                 source_bit_threshold=.97):
        if not 0<error_rate<.5:raise ValueError('error_rate must be in (0,0.5)')
        if not 0<novel_prior<1:raise ValueError('novel_prior must be in (0,1)')
        if action.name!=source_demo.action.name or len(action.args)!=len(source_demo.action.args):
            raise ValueError('source and target action schemas differ')
        self.model=model;self.demo=source_demo;self.target=target.copy();self.action=action
        self.source=source_demo.before.copy()
        self.source_anchor=source_demo.action.args[0];self.anchor=action.args[0]
        self.source_links=relation_endpoints(self.source,self.source_anchor)
        self.target_links=relation_endpoints(self.target,self.anchor)
        if not 2<=len(self.source_links)<=4 or len(self.source_links)!=len(self.target_links):
            raise ValueError('need 2..4 candidate relations per world')
        changed=observed_changes(source_demo)
        positive=[a for a,sign in changed if sign>0 and a.pred=='lit' and len(a.args)==1]
        if len(positive)!=1:raise ValueError('demonstration must add one lit fact')
        matches=[r for r,end in self.source_links.items() if end==positive[0].args[0]]
        if len(matches)!=1:raise ValueError('source effect must identify one relation')
        self.source_main=matches[0]
        self.source_relations=tuple(sorted(self.source_links))
        self.relations=tuple(sorted(self.target_links))
        self.error_rate=float(error_rate);self.novel_prior=float(novel_prior)
        self.threshold=float(threshold);self.source_bit_threshold=float(source_bit_threshold)
        self.min_target_contexts=int(min_target_contexts)
        self.measurements={side:{r:defaultdict(list) for r in rels} for side,rels in
             [('source',self.source_relations),('target',self.relations)]}
        self.probe_history=[];self._observed_ids=[]
        n=len(self.relations)
        self.assignments=[];self.labels=[];self.priors=[]
        for perm in permutations(self.source_relations):
            self.assignments.append(perm)
            self.labels.append(self.relations[perm.index(self.source_main)])
            self.priors.append((1.-self.novel_prior)/math.factorial(n))
        others=tuple(r for r in self.source_relations if r!=self.source_main)
        for unused in range(n):
            for perm in permutations(others):
                m=list(perm);m.insert(unused,None)
                self.assignments.append(tuple(m));self.labels.append(None)
                self.priors.append(self.novel_prior/math.factorial(n))
        self.assignments=tuple(self.assignments);self.labels=tuple(self.labels)
        self.priors=np.array(self.priors,dtype=float)

    def update(self,obs):
        if obs.side not in ('source','target'):raise ValueError('unknown probe side')
        if any(obs.measurement is old for old in self._observed_ids):
            raise ValueError('identical measurement object already counted')
        base=self.source if obs.side=='source' else self.target
        anchor=self.source_anchor if obs.side=='source' else self.anchor
        measurement=obs.measurement
        if measurement.before.entities!=base.entities or {
             a for a in measurement.before.facts if not a.pred.startswith('ctx_')
           }!={a for a in base.facts if not a.pred.startswith('ctx_')}:
            raise ValueError('probe world differs from registered world')
        if measurement.request.relation not in self.measurements[obs.side]:
            raise ValueError('relation is not addressable on this side')
        idx,bit=read_probe(measurement,anchor)
        self._observed_ids.append(measurement)
        self.measurements[obs.side][measurement.request.relation][idx].append(int(bit))
        self.probe_history.append((obs.side,measurement.request.relation,idx,int(bit)))

    def _logs(self):
        # The fully factorized source-only and target-only latent-evidence
        # contributions are constant across mappings and may be dropped.
        # Only linked source-target contexts contribute a Bayes factor.
        lbf={}
        for s in self.source_relations:
            for t in self.relations:
                val=0.
                for c in range(8):
                    a=self.measurements['source'][s].get(c,[])
                    b=self.measurements['target'][t].get(c,[])
                    if a and b:
                        val+=(_latent_log_evidence(a+b,self.error_rate)
                              -_latent_log_evidence(a,self.error_rate)
                              -_latent_log_evidence(b,self.error_rate))
                lbf[s,t]=val
        logw=np.log(self.priors)
        for i,perm in enumerate(self.assignments):
            logw[i]+=sum(lbf[s,t] for s,t in zip(perm,self.relations) if s is not None)
        return logw

    def posterior(self):
        logw=self._logs();w=np.exp(logw-logw.max());w/=w.sum()
        probs={r:float(sum(weight for weight,key in zip(w,self.labels) if key==r))
               for r in self.relations}
        novel=float(sum(weight for weight,key in zip(w,self.labels) if key is None))
        return JointPosterior(self.assignments,w,self.labels,probs,novel)

    def bit_probability(self,side,relation,context):
        idx=CONTEXTS.index(tuple(context))
        return _posterior_bit(self.measurements[side][relation].get(idx,[]),self.error_rate)

    def _predictive_for_hypothesis(self,side,rel,idx,assignment):
        if side=='source':
            source=rel
            target=self.relations[assignment.index(source)] if source in assignment else None
            records=list(self.measurements['source'][source].get(idx,[]))
            if target is not None:records+=self.measurements['target'][target].get(idx,[])
        else:
            j=self.relations.index(rel);source=assignment[j]
            records=list(self.measurements['target'][rel].get(idx,[]))
            if source is not None:records+=self.measurements['source'][source].get(idx,[])
        bit=_posterior_bit(records,self.error_rate)
        return self.error_rate+(1.-2*self.error_rate)*bit

    def _info_gain(self,side,rel,idx,post):
        predictions=np.array([self._predictive_for_hypothesis(side,rel,idx,m)
                              for m in post.assignments])
        p1=float(np.dot(post.weights,predictions))
        if not 1e-9<p1<1.-1e-9:return 0.
        h0=_entropy(post.weights)
        w1=post.weights*predictions/p1
        w0=post.weights*(1.-predictions)/(1.-p1)
        # objective includes learning which actual relation is the effect link
        return max(0.,h0-p1*_entropy(w1)-(1-p1)*_entropy(w0))

    def plan(self,available_source=CONTEXTS,available_target=CONTEXTS,policy='joint',
             allow_repeats=True,holdout_source=None):
        """Choose one externally executable probe. Never inspect world truth.

        available_source / available_target are environment-given capabilities.
        The target hidden context must be REMOVED by the caller/evaluator.
        """
        allowed={'source':tuple(sorted({CONTEXTS.index(tuple(c)) for c in available_source})),
                 'target':tuple(sorted({CONTEXTS.index(tuple(c)) for c in available_target}))}
        if policy not in ('joint','uniform'):raise ValueError('unknown policy')
        post=self.posterior() if policy=='joint' else None
        best=None
        for side,rels in (('source',self.source_relations),('target',self.relations)):
            for rel in rels:
                for idx in allowed[side]:
                    count=len(self.measurements[side][rel].get(idx,[]))
                    if count and not allow_repeats:continue
                    if policy=='uniform':
                        score=1./(1.+count)*.02 -len(self.measurements[side][rel])*.01
                    else:
                        info=self._info_gain(side,rel,idx,post)
                        other='target' if side=='source' else 'source'
                        across=(sum(bool(self.measurements[other][r].get(idx,[]))
                           for r in self.measurements[other]))
                        # Joint source-target overlap is essential for identifying
                        # a mapping; no information without shared contexts.
                        new=not count
                        coverage=.055*new+.034*min(2,across)*new
                        # Anchor source-main heldout must be measured to evaluate
                        # causal activation; this is not the forbidden TARGET probe.
                        anchor=0.
                        if side=='source' and rel==self.source_main and holdout_source is not None \
                           and tuple(CONTEXTS[idx])==tuple(holdout_source):
                            anchor=max(0,2-count)*1.0
                        score=info+coverage+anchor +.025/(1.+count)
                    # Stable tie break. Prefers source on exact ties.
                    candidate=(float(score),-count,int(side=='source'),-idx,-rels.index(rel))
                    if best is None or candidate>best[0]:best=(candidate,side,rel,idx)
        return CrossProbeRequest(best[1],best[2],CONTEXTS[best[3]]) if best else None

    @torch.no_grad()
    def decision(self,context,neural_gate=False):
        post=self.posterior()
        best=max(post.main_probs,key=post.main_probs.get)
        conf=post.main_probs[best]
        idx=CONTEXTS.index(tuple(context))
        bit=self.bit_probability('source',self.source_main,context)
        if not (bit>=self.source_bit_threshold or bit<=1.-self.source_bit_threshold):
            return SemanticDecision('abstained',None,conf,{'reason':'source_effect_unidentified',
                 'source_activation_probability':bit})
        if sum(bool(v) for v in self.measurements['target'][best].values())<self.min_target_contexts:
            return SemanticDecision('abstained',None,conf,{'reason':'insufficient_target_contexts'})
        if conf<self.threshold:
            return SemanticDecision('abstained',None,conf,{'reason':'mapping_uncertain',
                 'novel_probability':post.novel_prob})
        support=None
        if neural_gate and self.model is not None:
            self.model.eval()
            x=evidence_features(self.measurements['source'][self.source_main],
                                self.measurements['target'][best])
            support=float(self.model(x[None]).sigmoid().item())
            # Calibrated veto ONLY, not the source of posterior or law inference.
            if support<.25:
                return SemanticDecision('abstained',None,conf,{'reason':'neural_veto',
                     'neural_support':support})
        return SemanticDecision('matched',best,conf,{'source_activation_probability':bit,
                  'novel_probability':post.novel_prob,'neural_support':support})

    def predict(self,graph_net,context,neural_gate=False):
        if tuple(context) not in CONTEXTS:raise ValueError('invalid context')
        dec=self.decision(context,neural_gate=neural_gate)
        if dec.status!='matched':
            return VerifiedTransfer('abstained',self.target.copy(),(),dec.confidence,dec.diagnostic)
        idx=CONTEXTS.index(tuple(context))
        bit=self.bit_probability('source',self.source_main,context)
        if bit<.5:
            return VerifiedTransfer('unchanged',self.target.copy(),(),dec.confidence,dec.diagnostic)
        expected={Atom(f'ctx_{i}',(self.anchor,)) for i,b in enumerate(context) if b}
        actual={a for a in self.target.facts if a.pred.startswith('ctx_')}
        if actual!=expected:
            return VerifiedTransfer('abstained',self.target.copy(),(),0.,{'reason':'context_mismatch'})
        facts={Atom(self.source_main,a.args) if a.pred==dec.relation else a for a in self.target.facts}
        output=graph_predict(graph_net,self.demo,self.target.with_facts(facts),self.action)
        if output.status!='predicted':
            return VerifiedTransfer('abstained',self.target.copy(),(),
                   min(dec.confidence,output.confidence),{'reason':'graph_transfer_rejected'})
        final=set(self.target.facts)
        for atom,sign in output.changes:
            if sign>0:final.add(atom)
            else:final.discard(atom)
        return VerifiedTransfer('predicted',self.target.with_facts(final),output.changes,
            min(dec.confidence,output.confidence),{'source_and_target_probes':len(self.probe_history),
             **dec.diagnostic})

def load(path='checkpoints/twm_v412_joint.pt'):
    data=torch.load(path,map_location='cpu',weights_only=True)
    if data.get('version')!='v412' or data.get('features')!=FEATURE_DIM:
        raise ValueError('wrong joint checkpoint')
    model=JointEvidenceNet(data['hidden']);model.load_state_dict(data['state_dict'])
    return model.eval()
