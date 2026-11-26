"""Inference-only. Typed serialization does not validate or repair choices."""
from twm_v77.world import write_joint

def predict(model,world):
    return write_joint(world,model.selection(world))[:2]

def diagnose(model,world):
    return write_joint(world,model.selection(world))
