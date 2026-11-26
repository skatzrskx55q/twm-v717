"""Inference-only v3.9: infer effects from witnessed interventions and ground in a new graph.

Uses frozen pre-trained v3.8 causal posterior and v2.5 cross-graph neural aligner.
Neither a simulator nor an oracle, a ground-truth mapping, or a target next-state
is available here. Exact predicate/argument-position matching within graph
message passing is an inductive representation bias inherited from v2.5.

Scope: observed effect relation names only; bounded 17 functions of action and
TWO observable binary contexts; existing objects (no creation), arity <=4;
new graphs must preserve an identifiable structural correspondence. This is
NOT an end-to-end trained world model nor a proof of causal understanding.
"""
from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import nn
from twm.schema import Atom, Action, World, validate_world
from twm_v23.types import Demonstration
from twm_v38.model import MODES, neural_infer, load as load_causal
from twm_v25.train import load as load_aligner
from twm_v29.predictor import GroundingConfidence, feature_rows


class LearnedOutcomeDecoder(nn.Module):
    """Direct neural effect predictor: (observed evidence, posterior, query mode) -> P(effect).

    No formula truth table is consulted in inference. Training supervision is
    synthetic and finite-grammar; this does NOT generalize to arbitrary laws.
    """
    def __init__(self, hidden=96):
        super().__init__()
        self.hidden=hidden
        self.net=nn.Sequential(nn.Linear(24+17+8,hidden),nn.GELU(),
                               nn.Linear(hidden,hidden//2),nn.GELU(),
                               nn.Linear(hidden//2,1))

    def forward(self, evidence, posterior, mode_index:int):
        if len(evidence)!=len(posterior):raise ValueError('Mismatched causal evidence')
        onehot=torch.zeros((len(evidence),8),device=evidence.device)
        onehot[:,mode_index]=1.
        return self.net(torch.cat([evidence,posterior,onehot],-1)).flatten()


@dataclass
class Prediction:
    world: World
    status: str
    proposed: int
    applied: int
    abstained: tuple
    diagnostics: dict


class CrossWorldPredictor:
    def __init__(self, causal_net, graph_aligner, outcome_decoder, confidence_net, *, gate=.5, pointer_margin=.1, confidence_threshold=.5,
                 require_full_evidence=False):
        self.causal=causal_net.eval()
        self.outcome_decoder=outcome_decoder.eval()
        self.confidence_net=confidence_net.eval()
        self.confidence_threshold=float(confidence_threshold)
        self.graph=graph_aligner.eval()
        self.gate=float(gate)
        self.pointer_margin=float(pointer_margin)
        self.require_full_evidence=bool(require_full_evidence)

    @torch.no_grad()
    def predict(self,observations,target:World,action:Action,context_predicates,
                attempted=True, *, disable_causal=False,disable_graph=False):
        """Only observed transitions, graph and requested action are read.

        `disable_*` are named ablations for evaluation, never used in production.
        An abstention means the returned state is NOT a complete prediction.
        """
        observations=tuple(observations)
        validate_world(target,action)
        if not observations:raise ValueError('Need prior observations')
        if len(context_predicates)!=2:raise ValueError('Need two context predicates')
        if any(o.action.name!=action.name or len(o.action.args)!=len(action.args) for o in observations):
            raise ValueError('Action signature differs from observed experiments')
        if not any(o.attempted and o.succeeded for o in observations):
            raise ValueError('Require at least one witnessed successful action')
        modes=[]
        for predicate in context_predicates:
            facts=[f for f in target.facts if f.pred==predicate]
            if len(facts)>1:raise ValueError('Ambiguous target context predicate '+predicate)
            modes.append(bool(facts))
        mode=(bool(attempted),*modes)
        mode_ix=MODES.index(mode)
        ev,post=neural_infer(observations,context_predicates,self.causal)
        posterior=torch.tensor(post,dtype=torch.float32)
        event_logits=self.outcome_decoder(ev.features,posterior,mode_ix)
        learned_probs=event_logits.sigmoid().cpu().tolist()
        if len(ev.templates)==0:
            return Prediction(target.copy(),'no_observed_effects',0,0,(),{'mode':mode})
        observed={(o.attempted,tuple(bool(any(f.pred==p for f in o.before.facts))
                            for p in context_predicates)) for o in observations}
        if self.require_full_evidence and len(observed)<len(MODES):
            return Prediction(target.copy(),'insufficient_interventions',0,0,(),{'observed_modes':len(observed)})
        # A reference from a successful fully enabled experiment: all 17
        # declared formulae fire in mode (A,C1,C2)=(1,1,1). Observed change
        # is used only as structural evidence for graph alignment.
        sources=[o for o in observations if o.attempted and o.succeeded]
        reference=next((o for o in sources if all(any(f.pred==p for f in o.before.facts)
                              for p in context_predicates)),sources[0])
        src_ids, dst_ids, logits, state=self.graph(
            Demonstration(reference.before,reference.action,reference.after),
            target,action,force_full=True)
        src_idx={id:i for i,id in enumerate(src_ids)}
        anchors=dict(zip(reference.action.args,action.args))
        proposed=[];abstained=[]
        details=[]
        for (operation,atom),chance_pred in zip(ev.templates,learned_probs):
            assert operation in ('add','remove')
            # The learned outcome decoder generates probability directly.
            # The synthetic truth table is NOT imported by this module.
            chance=1.0 if disable_causal else float(chance_pred)
            details.append({'effect_pred':atom.pred,'chance':chance})
            if chance<self.gate:continue
            args=[];good=True
            for src in atom.args:
                if src in anchors:
                    args.append(anchors[src]);continue
                if disable_graph:
                    # Ablation: cannot move a remote referent to another world.
                    good=False;break
                if src not in src_idx:
                    good=False;break
                row=logits[src_idx[src]]
                values,indices=row.topk(min(len(dst_ids),2))
                gap=float(values[0]-values[1]) if len(values)>1 else float('inf')
                if gap<self.pointer_margin:
                    good=False;break
                # Confidence is learned from source and target graph evidence;
                # it has no ground-truth mapping at inference.
                rows=feature_rows((src_ids,dst_ids,logits,state),
                                  (src,),set(reference.action.args),
                                  reference.before,target)
                if rows:
                    p=float(self.confidence_net(torch.tensor(rows,dtype=torch.float32)).sigmoid()[0])
                    if p < self.confidence_threshold:
                        good=False;break
                args.append(dst_ids[int(indices[0])])
            if not good:
                abstained.append((operation,atom.pred,'ambiguous_or_missing_graph_binding'))
                continue
            proposed.append((operation,Atom(atom.pred,tuple(args))))
        facts=set(target.facts)
        for op,atom in proposed:
            if op=='add':facts.add(atom)
            else:facts.discard(atom)
        # The sparse patch itself is deterministic representation plumbing.
        status='partial_abstention' if abstained else 'complete'
        return Prediction(target.with_facts(facts),status,len(proposed)+len(abstained),
                          len(proposed),tuple(abstained),
                          {'mode':mode,'graph_steps':state['used_steps'],
                           'source_effect_candidates':len(ev.templates),'details':details})


def load(checkpoints='checkpoints',pointer_margin=.1,gate=.5):
    from pathlib import Path
    cp=Path(checkpoints)
    causal=load_causal(str(cp/'twm_v38_multifactor.pt'))
    graph=load_aligner(str(cp/'twm_v25_anytime.pt'),early_stop=False).aligner
    state=torch.load(str(cp/'twm_v39_outcome.pt'),map_location='cpu',weights_only=True)
    if state.get('format')!='twm_v39_outcome_v1':raise ValueError('Invalid v3.9 outcome decoder')
    decoder=LearnedOutcomeDecoder(state['hidden'])
    decoder.load_state_dict(state['state'])
    data=torch.load(str(cp/'twm_v39_grounding.pt'),map_location='cpu',weights_only=True)
    if data.get('format')!='twm_v39_grounding_v1':raise ValueError('Invalid grounding calibrator')
    confidence=GroundingConfidence();confidence.load_state_dict(data['state'])
    return CrossWorldPredictor(causal,graph,decoder,confidence,gate=gate,pointer_margin=pointer_margin)
