"""Autonomous inference demo; NO teacher imported, no oracle intermediate states."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from twm_v54.scenarios import eight_step_story
from twm_v55.model import JointTransition
from twm_v55.inference import predict

root=Path(__file__).resolve().parents[1]
model=JointTransition()
model.load_state_dict(torch.load(root/'checkpoints/v55_seed57_template.pt',
                                 map_location='cpu',weights_only=True)['state_dict'])
model.eval()
torch.set_num_threads(1)
world, actions=eight_step_story()
print('TWM v5.5 — neural addresses + neural edit decisions')
print(f'Initial world: {len(world.entities)} entities, {len(world.facts)} facts')
for i,action in enumerate(actions,1):
    world,detail=predict(model,world,action)
    print(f'Step {i}: {action.name}{action.args} -> edits={detail["edits"]}')
print('Final facts:')
for fact in sorted(world.facts):print(' ',fact)
