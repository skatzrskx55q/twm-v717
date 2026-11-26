"""No reference-model import: the typed writer intentionally retains bad predictions."""
from twm_v77.world import write_joint

def diagnose(model,world):return write_joint(world,model.selection(world))

def predict(model,world):return diagnose(model,world)[:2]
