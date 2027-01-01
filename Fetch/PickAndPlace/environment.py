import gymnasium_robotics  # noqa: F401
import torch
from torchrl.envs import (
    CatTensors,
    Compose,
    DoubleToFloat,
    EnvBase,
    GymEnv,
    TransformedEnv,
)


def create_env(device: torch.device, render_mode: str | None = None) -> EnvBase:
    environment = GymEnv("FetchPickAndPlace-v4", device = device, render_mode = render_mode)
    return TransformedEnv(
        environment,
        Compose(transforms = [
            DoubleToFloat(),
            CatTensors(
                in_keys = ["observation", "desired_goal"],
                out_key = "state",
                del_keys = False,
                sort = False,
                )
            ])
        )

def create_envs() -> EnvBase:
    return create_env(device=torch.device(device = "cpu"))