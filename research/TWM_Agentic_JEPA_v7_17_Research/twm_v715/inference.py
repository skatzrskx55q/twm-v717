"""Teacher-free inference: select a learned candidate subset and write its edits."""
from twm_v77.world import write_joint

def predict(model, world):
    return write_joint(world, model.selection(world))[:2]

def diagnose(model, world):
    return write_joint(world, model.selection(world))
