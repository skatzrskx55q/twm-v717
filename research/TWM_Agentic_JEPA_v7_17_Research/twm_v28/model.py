"""TWM v2.8: remotely grounded causal effects from MULTIPLE observations.

Only public input: observations with action/control flags and world graphs,
requested action and target graph. Two learned components:
  (1) frozen/pretrained sparse recurrent graph aligner (v2.5),
  (2) separately trainable causal selector initialized from v2.7.

Structure/readout and atom construction are explicitly deterministic *plumbing*.
No target outcome labels, hidden mapping, synthetic world generators, ground
truth, oracle or rule effect interpreter may be imported in this module.

LIMITATION: a candidate must be observed at least once in a selected acted
source; new relation names can be TRANSFERRED, not invented ex nihilo.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections import defaultdict
from typing import Sequence
import torch
from torch import nn
from twm.schema import Atom, Action, World
from twm_v23.types import Demonstration
from twm_v27.model import Observation, CausalEffectSelector

@dataclass(frozen=True, order=True)
class RemoteEdit:
    operation: str
    atom: Atom


def observed_edits(o:Observation):
    if set(o.before.entities)!=set(o.after.entities):
        raise ValueError('Entity creation/deletion is not supported in v2.8')
    return frozenset([RemoteEdit('add',a) for a in o.after.facts-o.before.facts] +
                     [RemoteEdit('remove',a) for a in o.before.facts-o.after.facts])


class NeuralGraphBinder:
    """Neural cross-world entity matching; ambiguous matches trigger abstention.

    We do NOT enumerate graph paths or query a symbolic alignment oracle.
    Relation labels/argument positions are matched syntactically by v2.5.
    """
    def __init__(self, aligner, pointer_margin:float=.1, min_support:float=.0):
        self.aligner=aligner.eval()
        self.pointer_margin=pointer_margin
        self.min_support=min_support
        self.calls=0
        self.cache={}

    def reset_cache(self):
        """A request-scoped cache, never reused after state changes."""
        self.cache.clear()

    @torch.no_grad()
    def map_entities(self,source:Observation,target:World,action:Action,
                     required:Sequence[str]):
        if source.action.name!=action.name or len(source.action.args)!=len(action.args):
            raise ValueError('incompatible action signatures')
        key=(id(source),id(target),action.args)
        if key in self.cache:
            src_ids,dst_ids,scores,evidence=self.cache[key]
        else:
            src_ids,dst_ids,scores,evidence=self.aligner(
                Demonstration(source.before,source.action,source.after),
                target,action,force_full=True)
            self.cache[key]=(src_ids,dst_ids,scores,evidence)
            self.calls+=1
        src_index={o:i for i,o in enumerate(src_ids)}
        anchored=dict(zip(source.action.args,action.args))
        mapping={};margins=[]
        for x in required:
            if x in anchored:
                mapping[x]=anchored[x];margins.append(1.0);continue
            if x not in src_index:return None,0.,evidence['used_steps']
            row=scores[src_index[x]]
            # untrained score logits can be shifted by arbitrary constants;
            # only relative differences are meaningful, not calibrated probs.
            values,indices=row.topk(min(2,len(dst_ids)))
            if len(dst_ids)>1 and float(values[0]-values[1])<self.pointer_margin:
                return None,float(values[0]-values[1]),evidence['used_steps']
            if float(values[0])<self.min_support:
                return None,0.,evidence['used_steps']
            mapping[x]=dst_ids[int(indices[0])]
            margins.append(float(values[0]-values[1]) if len(dst_ids)>1 else 1.)
        return mapping,min(margins) if margins else 1.,evidence['used_steps']


class V28Predictor:
    """Causal selection over graph-grounded delta patterns.

    The network sees only candidate evidence, NOT the target world truth. For
    each candidate prototype, all source observations are grounded via a frozen
    neural graph aligner. This architecture uses multiple passes per episode.
    """
    def __init__(self,binder:NeuralGraphBinder,selector:CausalEffectSelector,
                 threshold:float=.5, require_controls:bool=True,
                 validity_predictor=None):
        self.binder=binder
        self.selector=selector.eval()
        self.threshold=threshold
        self.require_controls=require_controls
        self.validity_predictor=validity_predictor

    @torch.no_grad()
    def evidence(self,observations:Sequence[Observation]):
        obs=tuple(observations)
        if not obs or not any(x.performed for x in obs):raise ValueError('need acted observations')
        action_name=obs[0].action.name
        if any(x.action.name!=action_name or len(x.action.args)!=len(obs[0].action.args) for x in obs):
            raise ValueError('one action signature per evidence batch')
        # Candidate source from ALL acted observations. Dedupe when a prototype
        # grounds to an existing candidate on its anchor's before graph.
        prototypes=[];candidate_refs=[]
        change_sets=[observed_edits(x) for x in obs]
        for oi,o in enumerate(obs):
            if not o.performed:continue
            for ed in sorted(change_sets[oi]):
                duplicate=False
                for src_ix,prior in prototypes:
                    if ed.operation!=prior.operation or ed.atom.pred!=prior.atom.pred or len(ed.atom.args)!=len(prior.atom.args):continue
                    mapping,margin,_=self.binder.map_entities(obs[src_ix],o.before,o.action,prior.atom.args)
                    if mapping is not None and Atom(prior.atom.pred,tuple(mapping[x] for x in prior.atom.args))==ed.atom:
                        duplicate=True;break
                if not duplicate:prototypes.append((oi,ed))
        # For each prototype, infer which OTHER observed deltas refer to the
        # corresponding entities via a pretrained recurrent graph model.
        rows=[];grounded=[]
        acted=[i for i,x in enumerate(obs) if x.performed]
        controls=[i for i,x in enumerate(obs) if not x.performed]
        groups=defaultdict(dict)
        for i,o in enumerate(obs):
            if o.group_id is not None:groups[o.group_id][o.performed]=i
        pair_ix=[pair for pair in groups.values() if True in pair and False in pair]
        for source_ix,ed in prototypes:
            occ=[];ok=[];margins=[]
            for j,o in enumerate(obs):
                if j==source_ix:
                    m={x:x for x in ed.atom.args};margin=1.
                else:
                    m,margin,_=self.binder.map_entities(obs[source_ix],o.before,o.action,ed.atom.args)
                if m is None:occ.append(False);ok.append(False)
                else:
                    candidate=RemoteEdit(ed.operation,Atom(ed.atom.pred,tuple(m[x] for x in ed.atom.args)))
                    occ.append(candidate in change_sets[j]);ok.append(True);margins.append(margin)
            pa=sum(occ[i] for i in acted)/max(len(acted),1)
            pc=sum(occ[i] for i in controls)/max(len(controls),1)
            only_t=sum(occ[x[True]] and not occ[x[False]] for x in pair_ix)/max(len(pair_ix),1)
            only_c=sum(occ[x[False]] and not occ[x[True]] for x in pair_ix)/max(len(pair_ix),1)
            both=sum(occ[x[True]] and occ[x[False]] for x in pair_ix)/max(len(pair_ix),1)
            arity=len(ed.atom.args)
            unique=len(set(ed.atom.args))
            # Identical 16 evidence fields to pretrained selector v2.7,
            # extended to REMOTE candidates via neural graph grounding.
            rows.append([
                pa,pc,pa-pc,min(len(acted),8)/8,min(len(controls),8)/8,
                float(bool(controls)),arity/4,unique/4,float(ed.operation=='add'),
                pa*pa,pc*pc,pa*pc,only_t,only_c,both,float(bool(pair_ix))])
            grounded.append((source_ix,ed,occ,sum(ok)/len(ok),min(margins,default=0.)))
        device=self.selector.net[0].weight.device
        feats=torch.tensor(rows,device=device,dtype=torch.float32) if rows else torch.empty(0,16,device=device)
        return grounded,feats

    @torch.no_grad()
    def predict_audited(self,observations:Sequence[Observation],world:World,action:Action):
        self.binder.reset_cache()
        if self.require_controls and not any(not x.performed for x in observations):
            return world.copy(),None,{'status':'insufficient_controls','applied':0}
        if len(observations)==0:raise ValueError('need observations')
        if self.validity_predictor is not None:
            acted=next(x for x in observations if x.performed)
            out=self.validity_predictor(Demonstration(acted.before,acted.action,acted.after),world,action)
            valid=float(out['validity'].sigmoid())>=.5
            vp=float(out['validity'].sigmoid())
        else:
            valid=True;vp=None  # explicitly assumed, not a validity proof
        if not valid:return world.copy(),False,{'status':'invalid_action','applied':0,'valid_prob':vp}
        candidates,x=self.evidence(observations)
        probabilities=self.selector.net(x).reshape(-1).sigmoid().detach().cpu().tolist() if len(x) else []
        chosen=[];uncertain=[];low=[]
        for (i,ed,_,_,_),p in zip(candidates,probabilities):
            if p<self.threshold:continue
            mapping,margin,steps=self.binder.map_entities(observations[i],world,action,ed.atom.args)
            if mapping is None:
                uncertain.append({'edit':ed,'reason':'ambiguous_graph_grounding','prob':p})
                continue
            chosen.append(RemoteEdit(ed.operation,Atom(ed.atom.pred,tuple(mapping[x] for x in ed.atom.args))))
        if uncertain:
            return world.copy(),True,{'status':'partial_ambiguous','applied':0,'uncertain':len(uncertain),
                                      'candidate_count':len(candidates),'valid_prob':vp}
        # Sparse state writer is a pure representation operation; it does not
        # decide the world's semantic laws or consult teacher states.
        facts=set(world.facts)
        for ed in chosen:
            if ed.operation=='add':facts.add(ed.atom)
            else:facts.discard(ed.atom)
        return world.with_facts(facts),True,{'status':'complete','applied':len(chosen),
                    'candidate_count':len(candidates),'valid_prob':vp}


def load(checkpoints='checkpoints',max_steps=10,threshold=.5,validity=False,selector_variant='v27'):
    from pathlib import Path
    from twm_v26.sparse import load as load_v25
    from twm_v27.model import load as load_v27
    root=Path(checkpoints)
    model=load_v25(str(root/'twm_v25_anytime.pt'),early_stop=False)
    model.aligner.max_steps=max_steps
    selector=load_v27(str(root/'twm_v27_multiobs.pt'))
    if selector_variant=='v28':
        save=torch.load(str(root/'twm_v28_selector.pt'),weights_only=True,map_location='cpu')
        if save.get('version')!='twm_v28_selector_finetune':raise ValueError('Wrong v2.8 checkpoint')
        selector.load_state_dict(save['state_dict'])
        selector.eval()
    elif selector_variant!='v27':raise ValueError('selector_variant must be v27/v28')
    return V28Predictor(NeuralGraphBinder(model.aligner),selector,threshold,
                        validity_predictor=model if validity else None)
