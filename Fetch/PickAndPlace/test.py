from pathlib import Path

import torch
from environment import create_env
from tensordict import TensorDictBase
from torchrl.envs.utils import ExplorationType, set_exploration_type
from train import actor

checkpoint = Path(__file__).parent / "actor.pt"
n_episodes = 10
device = torch.device(device = "cpu")

actor.load_state_dict(state_dict = torch.load(f = checkpoint, map_location = device))
actor.to(device).eval()

env = create_env(device = device, render_mode = "human")
env.set_seed(seed = 0)

successes: list[bool]  = []
rewards:   list[float] = []
lifted:    list[bool]  = []

with torch.inference_mode(), set_exploration_type(type = ExplorationType.DETERMINISTIC):
    for episode in range(n_episodes):
        
        rollout: TensorDictBase = env.rollout(max_steps = 50, policy = actor)
        success: bool           = rollout["next", "reward"][-1].item() == 0.0

        successes.append(success)
        rewards.append(rollout["next", "reward"].mean().item())

        # We log lifted since it's harder because it require to close the robot's claw
        lifted.append((rollout["desired_goal"][0, 2] - rollout["achieved_goal"][0, 2]).item() > 0.05)

env.close()

def rate(values: list[bool]):
    return f"{100 * sum(values) / len(values):.1f} %"

print(f"success rate  : {rate(values = successes)}")
print(f"goal in air   : {rate(values = [s for s, air in zip(successes, lifted, strict = True) if air])}")
print(f"goal on table : {rate(values = [s for s, air in zip(successes, lifted, strict = True) if not air])}")
print(f"mean reward   : {sum(rewards) / len(rewards):.3f}")
