"""Hasan's B4: ACT whose robot-state input gets two more numbers, sigma_t / 5 cm and sigma_r / 5 degrees."""
import torch
from models.act import ACTPolicy

TOLD = {"sigma": (0.0, 0.0)}    # in rollouts: set before each episode
WIDER = ("model.encoder_joint_proj.weight", "model.input_proj_robot_state.weight")


class InputSigmaACT(ACTPolicy):
    def __call__(self, data):
        qpos = data["qpos"]
        assert qpos.shape[1] == 7
        sigma = data["sigma"] if "sigma" in data else torch.tensor([TOLD["sigma"]] * len(qpos))
        return super().__call__({**data, "qpos": torch.cat([qpos, sigma.to(qpos.device, qpos.dtype) / 5.0], dim=1)})


def widen(state):
    """B2's weights with zeros for the two new inputs, so the start is an exact copy of B2."""
    out = dict(state)
    for name in WIDER:
        old = state[name]
        assert old.shape[1] == 7
        out[name] = torch.cat([old, old.new_zeros(old.shape[0], 2)], dim=1)
    return out
