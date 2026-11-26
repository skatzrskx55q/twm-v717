"""Standalone v5.4 demo: inference on its OWN recursively predicted states.

Teacher modules are intentionally not imported. Run from repository root:
  python scripts/run_v54_here.py
"""
from pathlib import Path
import sys
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twm_v54.scenarios import eight_step_story
from twm_v54.model import RelationalPointer
from twm_v54.inference import predict


def main():
    torch.set_num_threads(1)
    root=Path(__file__).resolve().parents[1]
    ck=torch.load(root/'checkpoints/v54_seed55_pretrained.pt',map_location='cpu',weights_only=True)
    model=RelationalPointer(**ck['config'])
    model.load_state_dict(ck['state_dict'])
    model.eval()
    world, actions=eight_step_story()
    print('TWM v5.4 — 8 autonomous action steps, no oracle in inference')
    for i, action in enumerate(actions,1):
        world, info=predict(model, world, action)
        print(f'{i}: {action.name}{action.args} -> pointers={info["selected"]}, edits={info["edits"]}')
    print('Final relevant facts:')
    for fact in sorted(world.facts):
        if fact.pred in ('opened','locked','holds','available'):
            print(' ',fact)


if __name__=='__main__':
    main()
