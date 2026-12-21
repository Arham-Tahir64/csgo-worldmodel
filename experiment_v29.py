"""Calibrate only the action projection while preserving V28 scene synthesis."""
from correspondence import action_objective
from experiment_v25 import build
from experiment_v27 import run
from train_v20 import checkpoint


def actions_only(parent):
    assert parent["arm"] == "joint" and parent["model_kind"] == "video_v28"
    model = build(parent).requires_grad_(False)
    model.action.requires_grad_(True)
    return model


def motion_loss(net, b, target, frame):
    return action_objective(net, b, target, relations=False)


def correspondence_loss(net, b, target, frame):
    return action_objective(net, b, target, relations=True)


if __name__ == "__main__":
    run(29, {"calibration": motion_loss, "relations": correspondence_loss},
        base=checkpoint("joint", 27, 28), factory=actions_only)
