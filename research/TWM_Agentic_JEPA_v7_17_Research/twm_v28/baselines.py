"""Strong deterministic graph matching / intervention-difference controls.

NOT used by neural inference. These are deliberately competitive baselines:
traversing all typed relation edges is an ordinary symbolic solution in this
synthetic world; performance parity rules out claiming neural superiority.
"""
from collections import defaultdict,deque
from twm.schema import Atom,World,Action
from .model import NeuralGraphBinder, RemoteEdit, V28Predictor


class SymbolicPathBinder:
    """Graph matching via path labels, with explicit ambiguous match refusal."""
    def __init__(self,max_depth=16):
        self.max_depth=max_depth;self.calls=0
    def reset_cache(self): pass
    @staticmethod
    def edges(w):
        g=defaultdict(list)
        for a in w.facts:
            for i,s in enumerate(a.args):
                for j,t in enumerate(a.args):
                    if i!=j:g[s].append(((a.pred,len(a.args),i,j),t))
        return g
    def map_entities(self,source,target,action,required):
        self.calls+=1
        graph=self.edges(source.before); tg=self.edges(target)
        src_roles=dict(zip(source.action.args,action.args))
        result={}; margins=[]
        for obj in required:
            if obj in src_roles:
                result[obj]=src_roles[obj];margins.append(1.0);continue
            # Shortest signature of directed *typed* relations from any anchor.
            q=deque([(s,(),t) for s,t in src_roles.items()]);found=[];depth=None
            visited={(s,t) for s,t in src_roles.items()}
            while q:
                cur,signature,anchor=q.popleft()
                if depth is not None and len(signature)>depth:break
                if cur==obj:
                    found.append((signature,anchor));depth=len(signature);continue
                if len(signature)>=self.max_depth:continue
                for label,nxt in graph[cur]:
                    key=(nxt,anchor)
                    if key not in visited:
                        visited.add(key);q.append((nxt,signature+(label,),anchor))
            if not found:return None,0.,0
            possibilities=[]
            for signature,root in found:
                nodes={root}
                for label in signature:
                    nodes={v for u in nodes for lab,v in tg[u] if lab==label}
                # exactly correct object type must hold in this baseline
                nodes={x for x in nodes if target.entities[x]==source.before.entities[obj]}
                possibilities.append(nodes)
            inter=set.intersection(*possibilities) if possibilities else set()
            if len(inter)!=1:return None,0.,len(found[0][0])
            result[obj]=next(iter(inter));margins.append(1.)
        return result,1.,max(len(x) for x in result) if result else 0


class SymbolicMatchedDifference:
    """Pure symbolic causal selection: effects appearing only in action arms.

    Uses neural model's public, graph-normalized feature/candidate generation
    ONLY when passed a SymbolicPathBinder. No network scores are used.
    Matched controls are required. Threshold 1.0 means effect must be
    intervention-only in every matched pair, a very strong assumption.
    """
    def __init__(self,predictor:V28Predictor,min_pairs=2,rate=.999):
        if not isinstance(predictor.binder,SymbolicPathBinder):
            raise ValueError('baseline must NOT use a neural graph binder')
        self.predictor=predictor;self.min_pairs=min_pairs;self.rate=rate

    def predict_audited(self,observations,world,action):
        self.predictor.binder.reset_cache()
        pair_ids={o.group_id for o in observations if o.group_id is not None}
        if len(pair_ids)<self.min_pairs:
            return world.copy(),None,{'status':'insufficient_paired_controls','applied':0}
        candidates,features=self.predictor.evidence(observations)
        selected=[]
        for (source_ix,ed,occ,_,_),row in zip(candidates,features.cpu().tolist()):
            # row[12] = intervention-only occurrence rate; row[13] opposite.
            if row[12]>=self.rate and row[13]==0.:
                m,_,_=self.predictor.binder.map_entities(observations[source_ix],world,action,ed.atom.args)
                if m is None:
                    return world.copy(),True,{'status':'partial_ambiguous','applied':0}
                selected.append(RemoteEdit(ed.operation,Atom(ed.atom.pred,tuple(m[x] for x in ed.atom.args))))
        facts=set(world.facts)
        for ed in selected:
            if ed.operation=='add':facts.add(ed.atom)
            else:facts.discard(ed.atom)
        return world.with_facts(facts),True,{'status':'complete','applied':len(selected)}
