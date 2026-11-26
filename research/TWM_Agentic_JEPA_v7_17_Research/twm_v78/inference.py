"""Inference: neural subset argmax, then typed effect serialization.

Importantly, no reference/teacher call, legal checks, programmed conflict
resolution, priority sorting, resource clamping or repair is performed here.
"""
from twm_v77.world import write_joint

def select(model,world):
    return model.selection(world)

def predict(model,world):
    return write_joint(world,select(model,world))[:2]

def diagnose(model,world):
    return write_joint(world,select(model,world))
