"""Deterministic demo: neural autoregressive 3-step world evolution."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from twm_v50.data import make_graph
from twm_v50.api import predict
from twm_v50.train import load


def main():
    model, saved = load(ROOT/'checkpoints'/'jepa.pt')
    g = make_graph(9102, split='test')
    print('TWM v5.0 | objects:',len(g.types),'relations:',len(g.edges),
          '| threshold (validation):',saved['threshold'])
    print('Note: model never accesses ground-truth oracle in inference.')
    for step, (kind, valid_type) in enumerate(((0,0),(1,1),(0,0))):
        actor = next(i for i,typ in enumerate(g.types) if typ == valid_type)
        g = g.with_action(kind, actor)
        world, action = g.to_world()
        predicted, edits = predict(model, world, action, threshold=saved['threshold'])
        g = g.new_bits(tuple(1 if any(a.pred==('armed','open','lit')[typ] and a.args==(name,)
                                          for a in predicted.facts) else 0
                                  for typ,name in zip(g.types,g.ids)))
        print('step',step+1,action.name,action.args,'edits:',len(edits['added'])+len(edits['removed']),
              'world_state:',g.bits)

if __name__ == '__main__':
    main()
