"""Neural candidate generation from observed interventions, without a fixed law catalog.

Inference receives observed transitions, a query world and (optionally) a frozen
neural cross-graph aligner. It NEVER receives source law IDs, test labels,
future target state, or synthetic data generators. A resulting bit table is a
*partial empirical hypothesis*, not an arbitrary Boolean law proven true.

Scope: 1 action, 2 binary context features, fixed object set, observed effect
predicates, no joint effect interactions, relabeled but structurally alignable
relations, and no autonomous unobserved physics.
"""
from __future__ import annotations
from dataclasses import dataclass
from itertools import product
from pathlib import Path
import torch
from torch import nn
from twm.schema import Atom, Action, World, validate_world
from twm_v23.types import Demonstration
from twm_v25.train import load as load_aligner
from twm_v29.predictor import GroundingConfidence, feature_rows

MODES = tuple(product((False,True), repeat=3))

@dataclass(frozen=True)
class EffectEvidence:
    templates: tuple
    features: torch.Tensor          # effect x 8 x 3 (frequency, mask, count)
    counts: tuple                    # effect x mode x (positive, total)


def collect(observations, context_predicates):
    """Read ONLY witnessed before/after differences, including remote objects."""
    observations=tuple(observations)
    if not observations:raise ValueError('No observations')
    signature=(observations[0].action.name,len(observations[0].action.args))
    if any((o.action.name,len(o.action.args))!=signature for o in observations):
        raise ValueError('Incompatible observed action signatures')
    if len(context_predicates)!=2 or len(set(context_predicates))!=2:
        raise ValueError('Need two distinct context predicates')
    changes=[];indices=[]
    for o in observations:
        before=set(o.before.facts);after=set(o.after.facts)
        changes.append({('add',f) for f in after-before}|
                       {('remove',f) for f in before-after})
        bits=[]
        for name in context_predicates:
            matching=[f for f in before if f.pred==name]
            if len(matching)>1:raise ValueError('Ambiguous context marker '+name)
            bits.append(bool(matching))
        indices.append(MODES.index((bool(o.attempted),*bits)))
    templates=tuple(sorted(set().union(*changes)))
    counts=[];features=[]
    for templ in templates:
        c=[[0,0] for _ in MODES]
        for mode_ix,change in zip(indices,changes):
            c[mode_ix][1]+=1
            c[mode_ix][0]+=int(templ in change)
        # An unmeasured mode is not silently treated as a negative observation.
        features.append([[(p/n if n else .5),float(n>0),min(n,6)/6] for p,n in c])
        counts.append(tuple(tuple(z) for z in c))
    return EffectEvidence(templates,torch.tensor(features,dtype=torch.float32).reshape(-1,8,3),tuple(counts))


class OpenLawNet(nn.Module):
    """Trainable permutation-of-observations invariant empirical law learner.

    Observations for each mode are summarized as sufficient count statistics.
    A shared per-mode decoder proposes probabilities. Novelty head learns
    whether measurements contradict the former finite family of laws; the
    family table is TRAINING LABEL ONLY and is never imported at inference.
    """
    def __init__(self, width=128):
        super().__init__()
        self.width=int(width)
        self.context=nn.Sequential(nn.Linear(24,width),nn.GELU(),
                                   nn.Linear(width,width),nn.GELU())
        self.effect=nn.Sequential(nn.Linear(width+3,width//2),nn.GELU(),
                                  nn.Linear(width//2,1))
        self.novelty=nn.Sequential(nn.Linear(width,width//2),nn.GELU(),
                                   nn.Linear(width//2,1))

    def forward(self,x):
        if x.ndim!=3 or x.shape[-2:]!=(8,3):raise ValueError('Expected [batch,8,3]')
        z=self.context(x.flatten(1))
        out=self.effect(torch.cat([z[:,None,:].expand(-1,8,-1),x],dim=-1)).squeeze(-1)
        flag=self.novelty(z).flatten()
        return out,flag

@dataclass
class OpenPrediction:
    world:World
    status:str
    applied:int
    abstained:tuple
    diagnostics:dict


class OpenWorldPredictor:
    """Composes NEW open-law learned decoder with FROZEN graph neural aligner."""
    def __init__(self, open_law, graph=None, confidence=None, *, effect_threshold=.5,
                 evidence_minimum=1,pointer_margin=.1,confidence_threshold=.5):
        self.net=open_law.eval();self.graph=graph.eval() if graph is not None else None
        self.confidence=confidence.eval() if confidence is not None else None
        self.effect_threshold=float(effect_threshold)
        self.evidence_minimum=int(evidence_minimum)
        self.pointer_margin=float(pointer_margin)
        self.confidence_threshold=float(confidence_threshold)

    @torch.no_grad()
    def infer_laws(self,obs,contexts):
        ev=collect(obs,contexts)
        if len(ev.templates)==0:return ev,[],[]
        logits,flags=self.net(ev.features)
        return ev,logits.sigmoid().cpu().tolist(),flags.sigmoid().cpu().tolist()

    @torch.no_grad()
    def propose_hypotheses(self, observations, contexts):
        """Empirical effect hypotheses. None means no supporting intervention.

        Mode ordering is lexicographic [attempted, context1, context2]. Each
        probability is a neural prediction. `established` is only a COVERAGE
        indication, NOT scientific certainty about the underlying law.
        """
        evidence,probabilities,mismatch=self.infer_laws(observations,contexts)
        output=[]
        for i,(operation,atom) in enumerate(evidence.templates):
            observed=[int(n) for _,n in evidence.counts[i]]
            output.append({'operation':operation,'atom':atom,
                           'neural_probs':tuple(float(p) for p in probabilities[i]),
                           'observed_counts':tuple(observed),
                           'measured_outcomes':tuple((None if n==0 else positive/n)
                                                     for positive,n in evidence.counts[i]),
                           'catalog_mismatch_probability':float(mismatch[i])})
        return output

    @torch.no_grad()
    def propose_probe(self, observations, contexts, allowed=None):
        """Proposal only: external environment MUST execute chosen intervention.

        Search for unobserved context combinations, then prefer high predictive
        entropy; repeated noisy observations are allowed once all have coverage.
        This selection heuristic is NOT a learned planner.
        """
        obs=tuple(observations)
        ev,probs,_=self.infer_laws(obs,contexts)
        allowed=tuple(MODES if allowed is None else allowed)
        if not set(allowed).issubset(MODES):raise ValueError('Unsupported intervention')
        if not allowed:return None
        counts=[0]*8
        for o in obs:
            bits=[]
            for pred in contexts:
                markers=[atom for atom in o.before.facts if atom.pred==pred]
                if len(markers)>1:raise ValueError('Ambiguous context marker '+pred)
                bits.append(bool(markers))
            counts[MODES.index((bool(o.attempted),*bits))]+=1
        # No effect observed YET is not evidence that no new experiment matters.
        # Ask an uncovered mode even when the effect-template list is empty.
        def priority(ix):
            n=counts[ix]
            uncertainty=(sum(abs(p[ix]-.5) for p in probs)/len(probs)) if probs else .5
            return (-int(n==0),n,uncertainty,ix)
        selected=min((MODES.index(m) for m in allowed),key=priority)
        return MODES[selected]

    @torch.no_grad()
    def predict(self,observations,target:World,action:Action,contexts,attempted=True):
        obs=tuple(observations)
        validate_world(target,action)
        if not obs:raise ValueError('No observations')
        if any(o.action.name!=action.name or len(o.action.args)!=len(action.args) for o in obs):
            raise ValueError('Action signature differs from observed experiments')
        if len(contexts)!=2:raise ValueError('Need two context predicates')
        context_bits=[]
        for predicate in contexts:
            marker=[f for f in target.facts if f.pred==predicate]
            if len(marker)>1:raise ValueError('Ambiguous target context marker '+predicate)
            context_bits.append(bool(marker))
        mode=(bool(attempted),*context_bits)
        index=MODES.index(mode)
        ev,probs,flags=self.infer_laws(obs,contexts)
        if not ev.templates:
            measured={}
            for o in obs:
                bits=tuple(any(f.pred==p for f in o.before.facts) for p in contexts)
                key=(bool(o.attempted),*bits)
                measured[key]=measured.get(key,0)+1
            status='complete' if mode in measured else 'insufficient_evidence'
            return OpenPrediction(target.copy(),status,0,(),
                                  {'mode':mode,'reason':'no_observed_effect_templates',
                                   'measured_query':mode in measured})
        unknown=[];selected=[]
        for i,templ in enumerate(ev.templates):
            positive,n=ev.counts[i][index]
            # No authority to act on an unmeasured context, even if MLP has a guess.
            if n<self.evidence_minimum:
                unknown.append((templ[0],templ[1].pred,'unmeasured_context'))
                continue
            if 0 < positive < n and abs(positive/n-.5)<.30:
                unknown.append((templ[0],templ[1].pred,'conflicting_observations'))
                continue
            if probs[i][index]>=self.effect_threshold:selected.append(templ)
        if unknown:
            return OpenPrediction(target.copy(),'insufficient_evidence',0,tuple(unknown),
                                  {'mode':mode,'unknown':len(unknown),
                                   'catalog_mismatch_probability':flags})
        if not selected:
            return OpenPrediction(target.copy(),'complete',0,(),
                                  {'mode':mode,'catalog_mismatch_probability':flags})
        # No ground truth, correct target or reference endpoint is ever accepted.
        if self.graph is None:
            return OpenPrediction(target.copy(),'needs_graph_aligner',0,
                                  tuple((op,atom.pred,'no_aligner') for op,atom in selected),
                                  {'mode':mode})
        # Anchor a source from the observations where selected effects occurred.
        # This is necessary for moving a remote argument by neural graph alignment.
        reference=None
        for o in obs:
            actual=({('add',f) for f in o.after.facts-o.before.facts}|
                    {('remove',f) for f in o.before.facts-o.after.facts})
            if any(templ in actual for templ in selected):
                reference=o;break
        if reference is None:
            return OpenPrediction(target.copy(),'insufficient_evidence',0,(),{'mode':mode})
        src_ids,dst_ids,logits,state=self.graph(
            Demonstration(reference.before,reference.action,reference.after),
            target,action,force_full=True)
        src_idx={entity:i for i,entity in enumerate(src_ids)}
        anchors=dict(zip(reference.action.args,action.args))
        proposed=[];fail=[]
        for op,atom in selected:
            arguments=[];valid=True
            for src in atom.args:
                if src in anchors:
                    arguments.append(anchors[src]);continue
                if src not in src_idx:
                    valid=False;break
                row=logits[src_idx[src]]
                vals,ids=row.topk(min(2,len(dst_ids)))
                margin=float(vals[0]-vals[1]) if len(vals)>1 else float('inf')
                if margin<self.pointer_margin:
                    valid=False;break
                if self.confidence is not None:
                    rows=feature_rows((src_ids,dst_ids,logits,state),(src,),
                                      set(reference.action.args),reference.before,target)
                    if rows:
                        p=float(self.confidence(torch.tensor(rows,dtype=torch.float32)).sigmoid()[0])
                        if p<self.confidence_threshold:
                            valid=False;break
                arguments.append(dst_ids[int(ids[0])])
            if valid:proposed.append((op,Atom(atom.pred,tuple(arguments))))
            else:fail.append((op,atom.pred,'ambiguous_graph_binding'))
        facts=set(target.facts)
        for op,atom in proposed:
            if op=='add':facts.add(atom)
            else:facts.discard(atom)
        status='partial_abstention' if fail else 'complete'
        return OpenPrediction(target.with_facts(facts),status,len(proposed),tuple(fail),
                              {'mode':mode,'catalog_mismatch_probability':flags,
                               'graph_steps':state['used_steps']})


def save(net,path):
    torch.save({'format':'twm_v40_open_law_v1','width':net.width,'state':net.state_dict()},path)


def load_net(path):
    state=torch.load(path,map_location='cpu',weights_only=True)
    if state.get('format')!='twm_v40_open_law_v1':raise ValueError('Invalid open law checkpoint')
    net=OpenLawNet(state['width']);net.load_state_dict(state['state'])
    return net.eval()


def load(checkpoints='checkpoints'):
    cp=Path(checkpoints)
    net=load_net(cp/'twm_v40_open_law.pt')
    aligner=load_aligner(str(cp/'twm_v25_anytime.pt'),early_stop=False).aligner
    data=torch.load(str(cp/'twm_v39_grounding.pt'),map_location='cpu',weights_only=True)
    confidence=GroundingConfidence();confidence.load_state_dict(data['state'])
    return OpenWorldPredictor(net,aligner,confidence)
