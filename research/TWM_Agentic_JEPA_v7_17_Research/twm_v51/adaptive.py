"""Fast per-world trainable residual on the *unified v5.0 neural world model*.

No oracle imports. During adaptation, only explicit (before, externally observed
next-state) pairs are used. The base v5.0 weights stay frozen. The locally
trained residual corrects per-entity edit logits using hidden graph features.
No hand-written transition law, candidate-law table or effect locations in this
inference code. The previous state is NOT silently replaced with labels.
"""
from dataclasses import dataclass
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from twm_v50.representation import GraphState, encode_graphs


@dataclass(frozen=True)
class Observation:
    before: GraphState
    after: tuple[int, ...]

    def __post_init__(self):
        if len(self.after) != len(self.before.bits) or any(v not in (0,1) for v in self.after):
            raise ValueError('Observed next state must have one binary fact per object')


class LocalNeuralWorldModel:
    """Per-world differentiable learner atop one frozen neural transition model.

    API: observe() -> fit() -> predict(). fit() alters trainable coefficients
    for *this particular world*; it never receives a rule/program name.
    """
    def __init__(self, base, *, threshold=.5, dim=32, lr=.006,
                 regularization=.003, seed=42):
        torch.manual_seed(seed)
        self.base = base.eval()
        for p in self.base.parameters():
            p.requires_grad_(False)
        feature_dim = self.base.edit_head[0].in_features
        self.residual = nn.Sequential(nn.Linear(feature_dim, dim), nn.Tanh(), nn.Linear(dim, 1))
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)
        self.threshold = float(threshold)
        self.lr = float(lr)
        self.regularization = float(regularization)
        self._records = []
        self._signature = None
        self._base_weight_snapshot = {k: v.detach().clone() for k,v in self.base.state_dict().items()}
        self.residual.eval()

    @staticmethod
    def _signature_for(graph):
        return (graph.types, tuple(sorted(graph.edges)), graph.ids)

    def observe(self, before: GraphState, after):
        observation = Observation(before, tuple(after))
        signature = self._signature_for(before)
        if self._signature is not None and signature != self._signature:
            raise ValueError('Adaptation observations must belong to one fixed graph and naming')
        self._signature = signature
        self._records.append(observation)

    @property
    def observations(self):
        return len(self._records)

    def _features(self, batch):
        f, e, old, nxt, mask = encode_graphs(batch)
        captured = []
        hook = self.base.edit_head[0].register_forward_pre_hook(lambda mod, inputs: captured.append(inputs[0].detach()))
        try:
            with torch.no_grad():
                initial = self.base(f,e,mask)['flip_logits'].detach()
        finally:
            hook.remove()
        assert len(captured) == 1
        return captured[0], initial, old, nxt, mask

    def fit(self, steps=80, *, verbose=False):
        if steps < 0: raise ValueError('steps must be nonnegative')
        if not self._records: raise ValueError('Cannot adapt without externally observed outcomes')
        features, original, old, target, mask = self._features([(r.before,r.after) for r in self._records])
        correct_edits = old.ne(target).float()
        opt = torch.optim.Adam(self.residual.parameters(),lr=self.lr)
        self.residual.train()
        losses = []
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            change = self.residual(features).squeeze(-1)
            corrected = original + change
            # Equalize sparse edit labels while regularizing changes to the pretrained model.
            error = F.binary_cross_entropy_with_logits(corrected, correct_edits, reduction='none',
                                                        pos_weight=torch.tensor(3.0))
            objective = (error*mask).sum()/mask.sum().clamp_min(1) + self.regularization*((change**2)*mask).sum()/mask.sum().clamp_min(1)
            objective.backward()
            torch.nn.utils.clip_grad_norm_(self.residual.parameters(), 5.)
            opt.step()
            losses.append(float(objective.detach()))
        self.residual.eval()
        if verbose: print('adaptation-loss',losses[-1] if losses else 'none')
        return {'observations':self.observations,'gradient_steps':steps,
                'final_loss':losses[-1] if losses else None}

    @torch.no_grad()
    def predict(self, graph: GraphState, *, threshold=None):
        if self._signature is not None and self._signature_for(graph) != self._signature:
            raise ValueError('Local adapter is valid only on the graph it observed')
        features, initial, old, _, mask = self._features([(graph,graph.bits)])
        corrections = self.residual(features).squeeze(-1)
        probability = torch.sigmoid(initial + corrections)[0,:len(graph.bits)]
        flips = (probability >= (self.threshold if threshold is None else threshold)).int()
        out = tuple((old[0,:len(graph.bits)].int() ^ flips).tolist())
        return graph.new_bits(out), tuple(float(x) for x in probability.tolist())

    def save(self, path):
        if not self._records: raise ValueError('Cannot save unadapted context')
        path = Path(path)
        path.parent.mkdir(parents=True,exist_ok=True)
        torch.save({'residual':self.residual.state_dict(), 'threshold':self.threshold,
                    'signature':self._signature,'dim':self.residual[0].out_features,
                    'observations':self.observations},path)

    @classmethod
    def load(cls, base, path):
        chk=torch.load(path,map_location='cpu',weights_only=True)
        obj=cls(base,threshold=chk['threshold'],dim=chk['dim'])
        obj.residual.load_state_dict(chk['residual'])
        obj._signature=(tuple(chk['signature'][0]),tuple(tuple(t) for t in chk['signature'][1]),tuple(chk['signature'][2]))
        obj.residual.eval()
        return obj

class LocalFineTunedWorldModel:
    """True gradient-based adaptation of ONE unified v5.0 transition network.

    Fine tuning uses only external state-before/state-after examples and makes
    a private copy of the baseline network. ``mode=full`` updates online graph
    encoder, transition and effect decoder jointly; ``mode=decoder`` updates
    just the final edit MLP as an ablation. Neither uses a causal rule table.
    """
    def __init__(self, pretrained, *, threshold=.5, lr=.001, seed=0,
                 mode='full', positive_weight=3.):
        import copy
        if mode not in ('full','decoder'):
            raise ValueError('mode must be full or decoder')
        torch.manual_seed(seed)
        self.model = copy.deepcopy(pretrained).eval()
        self.threshold = threshold
        self.lr = lr
        self.mode = mode
        self.positive_weight = positive_weight
        self._observations = []
        self._signature = None
        for name, parameter in self.model.named_parameters():
            parameter.requires_grad_(
                not name.startswith(('target.','latent_head.')) and
                (mode == 'full' or name.startswith('edit_head.'))
            )

    def observe(self, before: GraphState, after):
        o = Observation(before, tuple(after))
        signature = LocalNeuralWorldModel._signature_for(before)
        if self._signature is not None and self._signature != signature:
            raise ValueError('All support observations must describe one fixed graph')
        self._signature = signature
        self._observations.append(o)

    @property
    def observations(self):
        return len(self._observations)

    def fit(self, steps=35):
        if not self._observations:
            raise ValueError('Must observe at least one external transition first')
        if steps<0: raise ValueError('steps must be nonnegative')
        torch.set_num_threads(1)
        data = [(o.before,o.after) for o in self._observations]
        features,edges,before,after,mask = encode_graphs(data)
        target = before.ne(after).float()
        optimizer = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad],
                                       lr=self.lr,weight_decay=1e-5)
        self.model.train()
        last = None
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            logits = self.model(features,edges,mask)['flip_logits']
            errors = F.binary_cross_entropy_with_logits(logits,target,reduction='none',
                          pos_weight=torch.tensor(self.positive_weight))
            loss = (errors*mask).sum()/mask.sum().clamp_min(1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in self.model.parameters() if p.requires_grad],2.)
            optimizer.step()
            last=float(loss.detach())
        self.model.eval()
        return {'support':self.observations,'steps':steps,'final_bce':last,'mode':self.mode}

    @torch.no_grad()
    def predict(self, graph: GraphState):
        features,edges,old,_,mask=encode_graphs([(graph,graph.bits)])
        predicted,prob=self.model.predict_bits(features,edges,mask,threshold=self.threshold)
        return graph.new_bits(tuple(int(x) for x in predicted[0,:len(graph.bits)].tolist())), \
               tuple(float(x) for x in prob[0,:len(graph.bits)].tolist())

    def rollout(self, graph: GraphState, actions):
        state=graph
        states=[]
        for kind,node in actions:
            predicted, _ = self.predict(state.with_action(kind,node))
            states.append(predicted)
            state=predicted
        return states

    def save(self,path):
        if not self._observations:
            raise ValueError('Cannot save an adaptation without observations')
        path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
        torch.save({'state_dict':self.model.state_dict(),'config':{
            'dim':self.model.action_embed.out_features,
            'graph_depth':len(self.model.transition),
            'state_depth':len(self.model.online.layers)},
            'mode':self.mode,'threshold':self.threshold,'lr':self.lr,
            'support_count':len(self._observations)},path)

    @classmethod
    def load(cls,pretrained,path):
        data=torch.load(path,map_location='cpu',weights_only=True)
        obj=cls(pretrained,mode=data['mode'],threshold=data['threshold'],lr=data['lr'])
        obj.model.load_state_dict(data['state_dict'])
        obj.model.eval()
        return obj

class ValidatedWorldAdapter:
    """Hold-out gated per-world fine-tuning.

    Reserves genuine external observations *not used for gradients* and accepts
    fine-tuning only when per-entity transition log-loss on these observations
    decreases by a minimum amount. It does NOT guarantee out-of-distribution
    safety or detect all unknown laws.
    """
    def __init__(self, pretrained, *, threshold=.5, calibration_fraction=.25,
                 minimum_gain=.01, lr=.001, seed=0):
        if not 0 < calibration_fraction < .5:
            raise ValueError('Calibration fraction must be between zero and one half')
        self.pretrained=pretrained
        self.threshold=threshold
        self.calibration_fraction=calibration_fraction
        self.minimum_gain=minimum_gain
        self.lr=lr
        self.seed=seed
        self.observations=[]
        self._signature=None
        self.model=pretrained
        self.adopted=False

    def observe(self, before, after):
        o=Observation(before,tuple(after))
        s=LocalNeuralWorldModel._signature_for(before)
        if self._signature is not None and s!=self._signature:
            raise ValueError('All observations must describe the same graph')
        self._signature=s
        self.observations.append(o)

    @staticmethod
    @torch.no_grad()
    def _calibration_loss(model,validation):
        features,edges,old,nxt,mask=encode_graphs([(r.before,r.after) for r in validation])
        logits=model(features,edges,mask)['flip_logits']
        edit=old.ne(nxt).float()
        err=F.binary_cross_entropy_with_logits(logits,edit,reduction='none',
                    pos_weight=torch.tensor(3.))
        return float((err*mask).sum()/mask.sum().clamp_min(1))

    def fit(self,steps=35):
        if len(self.observations)<8:
            raise ValueError('Need >= 8 observations to withhold independent validation')
        n_cal=max(4,round(len(self.observations)*self.calibration_fraction))
        learn=self.observations[:-n_cal]
        validation=self.observations[-n_cal:]
        candidate=LocalFineTunedWorldModel(self.pretrained,threshold=self.threshold,
                   lr=self.lr,seed=self.seed)
        for record in learn:
            candidate.observe(record.before,record.after)
        candidate.fit(steps=steps)
        original_loss=self._calibration_loss(self.pretrained,validation)
        adapted_loss=self._calibration_loss(candidate.model,validation)
        self.adopted=adapted_loss + self.minimum_gain < original_loss
        self.model=candidate.model if self.adopted else self.pretrained
        return {'adopted':self.adopted,'support_train':len(learn),
                'calibration_observations':n_cal,
                'baseline_validation_bce':original_loss,
                'adapted_validation_bce':adapted_loss}

    @torch.no_grad()
    def predict(self,graph):
        features,edges,_,_,mask=encode_graphs([(graph,graph.bits)])
        bits, scores=self.model.predict_bits(features,edges,mask,threshold=self.threshold)
        return graph.new_bits(tuple(int(v) for v in bits[0,:len(graph.bits)].tolist())), \
               tuple(float(v) for v in scores[0,:len(graph.bits)].tolist())


def majority_observations(observations, *, minimum_repeats=3):
    """Reduce independently repeated noisy *external* measurements.

    All measurements of the same (graph state, action) are grouped; if there
    are fewer than minimum_repeats or a vote ties, refuse to manufacture a
    state. No simulator, causal law or ground-truth answers are consulted.
    """
    if minimum_repeats < 2:
        raise ValueError('At least two independent measurements are required')
    groups={}
    for o in observations:
        if not isinstance(o,Observation):
            raise TypeError('Expected Observation instances')
        key=(o.before.types,tuple(sorted(o.before.edges)),o.before.ids,
             o.before.bits,o.before.action)
        groups.setdefault(key,[]).append(o)
    result=[]
    for measurements in groups.values():
        if len(measurements)<minimum_repeats:
            raise ValueError('Too few independent measurements for majority')
        bits=[]
        for i in range(len(measurements[0].after)):
            count=sum(o.after[i] for o in measurements)
            if count*2==len(measurements):
                raise ValueError('Unresolved tied sensor votes')
            bits.append(int(count*2>len(measurements)))
        result.append(Observation(measurements[0].before,tuple(bits)))
    return result
