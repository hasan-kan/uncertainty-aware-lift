"""B4: ACT that is told how wrong the camera pose may be (sigma_t in cm, sigma_r in degrees, per axis).

Sigma changes how the ray map is read (it scales and shifts the map's features) and is added to the robot-state token.
Both parts start at zero and have no bias, so the network starts as an exact copy of B2, and sigma = 0 always means "no change"."""
import torch
import torch.nn as nn
from models.act import ACTPolicy

LIMIT = 5.0                     # largest sigma in training; larger values are passed on as 5
TOLD = {"sigma": (0.0, 0.0)}    # in rollouts: set before each episode


class SigmaACT(ACTPolicy):
    def __init__(self, args):
        super().__init__(args)
        self.film = nn.Sequential(nn.Linear(2, 64, bias=False), nn.ReLU(), nn.Linear(64, 1024, bias=False))
        self.token = nn.Linear(2, args.hidden_dim, bias=False)
        nn.init.zeros_(self.film[2].weight)
        nn.init.zeros_(self.token.weight)
        self.optimizer.add_param_group({"params": [*self.film.parameters(), *self.token.parameters()]})
        self.sigma01 = None
        self.model.backbone.plucker_encoder.register_forward_hook(self._read_map)
        self.model.input_proj_robot_state.register_forward_hook(self._add_token)

    def _read_map(self, module, inputs, features):
        scale, shift = self.film(self.sigma01)[:, :, None, None].chunk(2, dim=1)
        return features * (1 + scale) + shift

    def _add_token(self, module, inputs, token):
        return token + self.token(self.sigma01)

    def __call__(self, data):
        qpos = data["qpos"]
        sigma = data["sigma"] if "sigma" in data else torch.tensor([TOLD["sigma"]] * len(qpos))
        self.sigma01 = (sigma.to(qpos.device, torch.float32) / LIMIT).clamp(0, 1)
        return super().__call__(data)
