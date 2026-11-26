"""TWM v2: a learnable, relational, rule-conditioned state transition.

Inference does NOT import or call oracle.step, or a symbolic rule executor.
It does ground rule literals syntactically and generate candidate facts from the
stated effects. Its pair features reveal ONLY string/object *identity* and types.
A trainable matcher must learn fact membership and the transition model must
learn how evidence and rule effects determine validity and edits.

Boundary: this is an intentionally constrained first-stage structured world
model. It does NOT generate effects that are absent from a supplied rule.
"""
import copy
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
from twm.model import StateEncoder
from twm.schema import Atom, Action, Rule, World, bind_pattern, candidate_atoms

MAX_ARITY = 4
FEATURES = 2 + 3 * MAX_ARITY


def paired_features(a: Atom, b: Atom, entities: dict):
    """Pure representation: identity/arity/type of two relational tuples.

    No world-fact membership, rule satisfaction, rule execution or semantic
    effect application is decided here. Predicates are treated as opaque names.
    """
    features = [float(a.pred == b.pred), float(len(a.args) == len(b.args))]
    for i in range(MAX_ARITY):
        both = i < len(a.args) and i < len(b.args)
        features += [float(both),
                     float(both and a.args[i] == b.args[i]),
                     float(both and entities.get(a.args[i]) == entities.get(b.args[i]))]
    return features


@dataclass
class MatchBatch:
    evidence: torch.Tensor
    pair_logits: torch.Tensor
    pair_labels: torch.Tensor


class NeuralFactMatcher(nn.Module):
    """Learned comparison + differentiable OR across a set of world facts."""
    def __init__(self, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(FEATURES, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, 1))

    def forward(self, queries, facts, entities):
        device = self.net[0].weight.device
        if not queries:
            return MatchBatch(torch.empty(0, device=device),
                              torch.empty(0, device=device), torch.empty(0, device=device))
        if not facts:
            return MatchBatch(torch.zeros(len(queries), device=device),
                              torch.empty(0, device=device), torch.empty(0, device=device))
        pairs = [(q, fact) for q in queries for fact in facts]
        features = torch.tensor([paired_features(a, b, entities) for a,b in pairs],
                                dtype=torch.float32, device=device)
        logits = self.net(features).flatten().reshape(len(queries), len(facts))
        # max is a learned existential aggregator; the neural scores determine
        # whether each pair matches. This is not a hard equality lookup.
        evidence = logits.sigmoid().amax(dim=1)
        labels = torch.tensor([float(a == b) for a,b in pairs], device=device)
        return MatchBatch(evidence, logits.flatten(), labels)


class RelationalTransition(nn.Module):
    """Predictions from neural precondition evidence and neural effect matching."""
    def __init__(self, dim=64):
        super().__init__()
        self.matcher = NeuralFactMatcher(dim)
        self.rule_summary = nn.Sequential(nn.Linear(6, dim), nn.GELU(),
                                          nn.Linear(dim, dim), nn.GELU())
        self.valid_head = nn.Linear(dim, 1)
        self.edit_head = nn.Sequential(nn.Linear(dim + 3, dim), nn.GELU(),
                                       nn.Linear(dim, 3))

    def forward(self, world: World, action: Action):
        rule = world.rules.get(action.name)
        good_signature = rule is not None and len(rule.params) == len(action.args)
        if good_signature:
            grounded_conditions = [bind_pattern(c, rule, action) for c in rule.conditions]
            add_effects = [bind_pattern(a, rule, action) for a in rule.additions]
            remove_effects = [bind_pattern(a, rule, action) for a in rule.removals]
        else:
            grounded_conditions, add_effects, remove_effects = [], [], []
        facts = sorted(world.facts)
        candidates = candidate_atoms(world, action)
        c = self.matcher(grounded_conditions, facts, world.entities)
        ea = self.matcher(candidates, add_effects, world.entities)
        er = self.matcher(candidates, remove_effects, world.entities)
        device = self.valid_head.weight.device
        if len(c.evidence):
            mean, minimum, maximum = c.evidence.mean(), c.evidence.min(), c.evidence.max()
        else:
            # Lack of a rule is separate from an unconditional (empty precondition) rule.
            mean = minimum = maximum = torch.ones((), device=device)
        summary = torch.stack([mean, minimum, maximum, mean * minimum,
                               torch.tensor(float(good_signature),device=device),
                               torch.tensor(min(len(grounded_conditions),8)/8, device=device)])
        z = self.rule_summary(summary)
        validity = self.valid_head(z).squeeze(-1)
        present = torch.tensor([float(a in world.facts) for a in candidates],device=device)
        edit_features = torch.stack([present, ea.evidence, er.evidence],dim=-1)
        edits = self.edit_head(torch.cat([z.unsqueeze(0).expand(len(candidates),-1),
                                          edit_features],dim=-1))
        return dict(validity=validity, edits=edits, candidates=candidates,
                    context=z, condition_evidence=c.evidence,
                    matcher_batches=(c,ea,er))


class TWM_JEPA_V2(nn.Module):
    def __init__(self, dim=64, layers=1, heads=4, ema=.995):
        super().__init__()
        self.transition = RelationalTransition(dim)
        self.online = StateEncoder(dim, layers, heads)
        self.target = copy.deepcopy(self.online)
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.predictor = nn.Sequential(nn.Linear(2*dim, 2*dim), nn.GELU(),
                                       nn.Linear(2*dim, dim))
        self.ema = ema

    def forward(self, world, action, truth=None):
        out = self.transition(world, action)
        if truth is not None:
            z = self.online(world)
            out['predicted_z'] = self.predictor(torch.cat([z, out['context']],dim=0))
            with torch.no_grad():
                out['target_z'] = self.target(truth)
        return out

    @torch.no_grad()
    def update_ema(self):
        for p_t,p_o in zip(self.target.parameters(),self.online.parameters()):
            p_t.lerp_(p_o, 1-self.ema)
        for b_t,b_o in zip(self.target.buffers(), self.online.buffers()):
            b_t.copy_(b_o)

    @torch.no_grad()
    def predict(self, world, action, threshold=.5):
        self.eval()
        out = self.transition(world,action)
        prob = out['validity'].sigmoid().item()
        if prob < threshold:
            return world.copy(), False, prob
        facts = set(world.facts)
        for atom,edit in zip(out['candidates'],out['edits'].argmax(-1).tolist()):
            if edit == 1: facts.add(atom)
            elif edit == 2: facts.discard(atom)
        return world.with_facts(facts), True, prob


def loss_components(out,world,truth,valid,matcher_weight=.20,jepa_weight=.10):
    device=out['validity'].device
    vl=F.binary_cross_entropy_with_logits(out['validity'],torch.tensor(float(valid),device=device))
    target_edits=[]
    for atom in out['candidates']:
        present=atom in world.facts
        afterward=atom in truth.facts
        target_edits.append(0 if present==afterward else 1 if afterward else 2)
    edit_labels=torch.tensor(target_edits,dtype=torch.long,device=device)
    dl=F.cross_entropy(out['edits'],edit_labels,weight=torch.tensor([.35,2.,2.],device=device))
    matcher_terms=[]
    for batch in out['matcher_batches']:
        if batch.pair_labels.numel():
            # Syntactic identity is a self-supervised supervision signal, NOT
            # action applicability or world-transition labels.
            matcher_terms.append(F.binary_cross_entropy_with_logits(
                batch.pair_logits,batch.pair_labels,pos_weight=torch.tensor(5.,device=device)))
    ml=torch.stack(matcher_terms).mean() if matcher_terms else torch.zeros((),device=device)
    jl=(1-F.cosine_similarity(out['predicted_z'][None],out['target_z'][None]).mean())\
         if 'target_z' in out else torch.zeros((),device=device)
    total=vl+dl+matcher_weight*ml+jepa_weight*jl
    return total,dict(valid=vl.item(),edit=dl.item(),matcher=ml.item(),jepa=jl.item())
