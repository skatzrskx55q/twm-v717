"""Research prototype: neural, permutation-invariant fact/rule-conditioned world transitions.

Never imports oracle. Entity IDs are used only for equality and local fact references,
NOT as input embedding features. There are no world-specific action handlers here.
"""
import copy
import torch
from torch import nn
from torch.nn import functional as F
from .schema import Atom, Action, World, candidate_atoms

MAX_ARITY = 4


class Strings(nn.Module):
    """Open-vocabulary UTF-8 byte-composition encoder; unseen names are accepted.
    Acceptance != understanding unseen concepts; verify OOD performance.
    """
    def __init__(self, dim):
        super().__init__()
        self.bytes = nn.Embedding(257, dim)
        self.linear = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))

    def forward(self, word: str):
        indices = list(word.encode('utf-8')[:64]) or [256]
        token = torch.tensor(indices, device=self.bytes.weight.device, dtype=torch.long)
        return self.linear(self.bytes(token).mean(dim=0))


class FactEmbedding(nn.Module):
    KINDS = ['fact', 'candidate', 'precondition', 'addition', 'removal', 'entity', 'action']

    def __init__(self, dim):
        super().__init__()
        self.names = Strings(dim)
        self.role = nn.Embedding(MAX_ARITY, dim)
        self.action_match = nn.Embedding(MAX_ARITY + 1, dim)
        self.kinds = nn.Embedding(len(self.KINDS), dim)
        self.presence = nn.Embedding(2, dim)
        self.norm = nn.LayerNorm(dim)

    def name(self, word, cache):
        if word not in cache:
            cache[word] = self.names(word)
        return cache[word]

    def make(self, atom: Atom, entities, kind: str, cache, action=None,
             rule=None, present=None):
        val = self.name(atom.pred, cache) + self.kinds.weight[self.KINDS.index(kind)]
        for role, arg in enumerate(atom.args):
            if role >= MAX_ARITY:
                raise ValueError('MAX_ARITY exceeded')
            if rule is None:
                match = (action.args.index(arg) + 1) if action and arg in action.args else 0
                role_vec = self.name(entities[arg], cache) + self.action_match.weight[match]
            else:
                # Rule patterns carry variables, not object IDs. Their indices correspond
                # to the action role. Generic variable-role binding is *not* rule execution.
                match = rule.params.index(arg) + 1
                role_vec = self.action_match.weight[match]
            val = val + (role_vec + self.role.weight[role]) / (max(1, len(atom.args)) ** .5)
        if present is not None:
            val = val + self.presence.weight[int(present)]
        return self.norm(val)

    def action_token(self, action, entities, cache):
        val = self.name(action.name, cache) + self.kinds.weight[self.KINDS.index('action')]
        for i, obj in enumerate(action.args):
            val = val + (self.name(entities[obj], cache) + self.action_match.weight[i + 1]
                         + self.role.weight[i]) / (len(action.args) ** .5)
        return self.norm(val)


class StateEncoder(nn.Module):
    def __init__(self, dim=64, layers=2, heads=4):
        super().__init__()
        self.embed = FactEmbedding(dim)
        self.cls = nn.Parameter(torch.randn(dim) * .02)
        block = nn.TransformerEncoderLayer(dim, heads, dim * 3, dropout=0.0, batch_first=True,
                                           norm_first=False)
        self.transformer = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)

    def forward(self, world: World):
        cache = {}
        tokens = [self.cls]
        tokens += [self.embed.name(kind, cache) + self.embed.kinds.weight[5]
                   for kind in world.entities.values()]
        tokens += [self.embed.make(fact, world.entities, 'fact', cache)
                   for fact in world.facts]
        encoded = self.transformer(torch.stack(tokens, 0).unsqueeze(0))[0]
        return self.norm(encoded[0])


class TransitionEncoder(nn.Module):
    def __init__(self, dim=64, layers=2, heads=4):
        super().__init__()
        self.embed = FactEmbedding(dim)
        self.cls = nn.Parameter(torch.randn(dim) * .02)
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 3, dropout=0.0, batch_first=True,
                                           norm_first=False)
        self.transformer = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.valid_head = nn.Linear(dim, 1)
        self.edit_head = nn.Sequential(nn.Linear(dim * 2, dim), nn.GELU(), nn.Linear(dim, 3))

    def forward(self, world: World, action: Action):
        cache = {}
        candidates = candidate_atoms(world, action)
        t = [self.cls, self.embed.action_token(action, world.entities, cache)]
        # Rules are given to the model as INPUT facts; never evaluated in inference.
        rule = world.rules.get(action.name)
        if rule is not None and len(rule.params) == len(action.args):
            for kind, patterns in (('precondition', rule.conditions),
                                   ('addition', rule.additions), ('removal', rule.removals)):
                t.extend(self.embed.make(p, world.entities, kind, cache, action, rule)
                         for p in patterns)
        t.extend(self.embed.make(f, world.entities, 'fact', cache, action=action)
                 for f in world.facts)
        start = len(t)
        t.extend(self.embed.make(f, world.entities, 'candidate', cache,
                                 action=action, present=(f in world.facts)) for f in candidates)
        x = self.transformer(torch.stack(t, dim=0).unsqueeze(0))[0]
        cls = x[0]
        candidate_features = x[start:]
        edit = self.edit_head(torch.cat((candidate_features, cls.expand(len(candidates), -1)), -1))
        return self.valid_head(cls).squeeze(-1), edit, cls, candidates


class TWM_JEPA(nn.Module):
    def __init__(self, dim=64, layers=2, heads=4, ema=0.995):
        super().__init__()
        self.online = StateEncoder(dim, layers, heads)
        self.target = copy.deepcopy(self.online)
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.transition = TransitionEncoder(dim, layers, heads)
        self.predictor = nn.Sequential(nn.Linear(2 * dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))
        self.ema = ema

    def forward(self, world: World, action: Action, target_world=None):
        validity, edits, context, candidates = self.transition(world, action)
        z = self.online(world)
        predicted_z = self.predictor(torch.cat([z, context], dim=-1))
        out = dict(validity=validity, edits=edits, candidates=candidates, predicted_z=predicted_z)
        if target_world is not None:
            with torch.no_grad():
                out['target_z'] = self.target(target_world)
        return out

    @torch.no_grad()
    def update_ema(self):
        for t, s in zip(self.target.parameters(), self.online.parameters()):
            t.lerp_(s, 1 - self.ema)
        for t, s in zip(self.target.buffers(), self.online.buffers()):
            t.copy_(s)

    @torch.no_grad()
    def predict(self, world, action, threshold=0.5):
        self.eval()
        res = self(world, action)
        probability = res['validity'].sigmoid().item()
        if probability < threshold:
            return world.copy(), False, probability
        facts = set(world.facts)
        for atom, label in zip(res['candidates'], res['edits'].argmax(dim=-1).tolist()):
            # 0 KEEP, 1 ADD, 2 REMOVE; purely NEURAL decisions
            if label == 1:
                facts.add(atom)
            if label == 2:
                facts.discard(atom)
        return world.with_facts(facts), True, probability


def objective(res, world, truth, valid):
    device = res['validity'].device
    label = torch.tensor(float(valid), device=device)
    valid_loss = F.binary_cross_entropy_with_logits(res['validity'], label)
    classes = []
    for candidate in res['candidates']:
        before = candidate in world.facts
        after = candidate in truth.facts
        classes.append(0 if before == after else 1 if after else 2)
    labels = torch.tensor(classes, device=device, dtype=torch.long)
    delta_loss = F.cross_entropy(res['edits'], labels,
                                 weight=torch.tensor([.45, 1.7, 1.7], device=device))
    latent_loss = 1 - F.cosine_similarity(res['predicted_z'][None], res['target_z'][None]).mean()
    return valid_loss + delta_loss + 0.2 * latent_loss, {
        'valid': valid_loss.item(), 'delta': delta_loss.item(), 'jepa': latent_loss.item()}
