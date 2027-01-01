import torch
import torch.nn as nn  # noqa: PLR0402

batch_size = 256
buffer_size = 320_000


class ActorMLP(nn.Module):
    def __init__(self, obs_dim, n_actions):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features = obs_dim, out_features =           256), nn.ReLU(),
            nn.Linear(in_features = 256,     out_features =           256), nn.ReLU(),
            nn.Linear(in_features = 256,     out_features = 2 * n_actions)
        )

    def forward(self, state):
        out:  torch.Tensor = self.net(state)
        mean: torch.Tensor
        std:  torch.Tensor
        mean, std = out.chunk(chunks = 2, dim = -1)
        std = nn.functional.softplus(input = std) + 1e-5
        return mean, std


class CriticMLP(nn.Module):
    def __init__(self, obs_dim, n_actions):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features = obs_dim + n_actions, out_features = 256), nn.ReLU(),
            nn.Linear(in_features = 256,                 out_features = 256), nn.ReLU(),
            nn.Linear(in_features = 256,                 out_features =   1)
        )

    def forward(self, state, action):
        out: torch.Tensor = self.net(torch.cat(tensors = [state, action], dim = -1))
        return out