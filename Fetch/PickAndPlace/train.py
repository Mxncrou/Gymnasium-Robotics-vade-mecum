from pathlib import Path

import torch
from environment import create_envs
from network import ActorMLP, CriticMLP
from tensordict import TensorDictBase
from tensordict.nn import InteractionType, TensorDictModule
from torch.utils.tensorboard import SummaryWriter
from torchrl.collectors import Collector
from torchrl.data import Bounded, HERReplayBuffer, LazyTensorStorage
from torchrl.modules import ProbabilisticActor, TanhNormal, ValueOperator
from torchrl.objectives import SACLoss, SoftUpdate
from torchrl.objectives.value.advantages import ValueEstimators
from tqdm import tqdm

# ----- config and hparams -----
device = torch.device(device = "cuda" if torch.cuda.is_available() else "cpu")
n_envs = 8

n_steps               = 1_000_000
buffer_size           = 1_000_000
frames_per_batch      = 3200
optim_steps_per_batch = 3200
batch_size            = 256
obs_dim               = 28
n_actions             = 4

action_spec = Bounded(
    low    = -1.0,
    high   = 1.0,
    shape  = n_actions,
    dtype  = torch.float32,
    device = device
)

# ----- import network -----
actor: TensorDictModule = ProbabilisticActor(
    module = TensorDictModule(
        module   = ActorMLP(obs_dim = obs_dim, n_actions = n_actions),
        in_keys  = ["state"],
        out_keys = ["loc", "scale"],
    ),
    spec                     = action_spec,
    in_keys                  = ["loc", "scale"],
    distribution_class       = TanhNormal,
    distribution_kwargs      = {"low": -1.0, "high": 1.0},
    return_log_prob          = True,
    default_interaction_type = InteractionType.RANDOM,
    )

qvalue = ValueOperator(
    module  = CriticMLP(obs_dim = obs_dim, n_actions = n_actions),
    in_keys = ["state", "action"],
    )

actor.to(device)
qvalue.to(device)


# ----- SAC Loss & HER Replay Buffer -----
loss_module        = SACLoss(actor_network = actor, qvalue_network = qvalue)
loss_module.make_value_estimator(value_type = ValueEstimators.TD0, gamma = 0.92) # Default is 0.99 which is far too high
target_net_updater = SoftUpdate(loss_module, eps = 0.995)

def reward_fn(tensordict: TensorDictBase) -> torch.Tensor:
    # Recalculate reward for HER
    achieved_goal: torch.Tensor = tensordict["next", "achieved_goal"]
    desired_goal:  torch.Tensor = tensordict["desired_goal"]
    dist:          torch.Tensor = torch.linalg.norm(achieved_goal - desired_goal, dim = -1, keepdim = True)
    return -(dist > 0.05).to(dtype = torch.float32)

replay_buffer = HERReplayBuffer(
    storage           = LazyTensorStorage(max_size = buffer_size, device = "cpu"),
    batch_size        = batch_size,
    her_ratio         = 0.8,
    goal_key          = "desired_goal",
    achieved_goal_key = ("next", "achieved_goal"),
    reward_fn         = reward_fn,
)

optimizer_actor = torch.optim.Adam(params = loss_module.actor_network_params.parameters(),  lr = 3e-4)
optimizer_q     = torch.optim.Adam(params = loss_module.qvalue_network_params.parameters(), lr = 3e-4)
optimizer_alpha = torch.optim.Adam(params = [loss_module.log_alpha],                        lr = 3e-4)

# ----- trajectory collect and train -----

if __name__ == "__main__":

    collector = Collector(
        create_env_fn      = [create_envs] * n_envs,
        policy             = actor,
        frames_per_batch   = frames_per_batch,
        total_frames       = n_steps,
        init_random_frames = frames_per_batch,
        device             = device,
        backend            = "process"
    )

    writer = SummaryWriter(log_dir="runs/sac_her_fetch")

    pbar = tqdm(total=n_steps, desc="training", unit="frames + train per seconds")   # real frames, official style
    collected = 0

    for tensordict_data in collector:
        replay_buffer.extend(tensordict_data)

        n: int = tensordict_data.numel()
        collected += n
        pbar.update(n)

        if len(replay_buffer) >= frames_per_batch:
            replay_buffer._last_cache_key = ()

            for _ in range(optim_steps_per_batch):
                batch = replay_buffer.sample().to(device)
                batch["state"] = torch.cat([batch["observation"], batch["desired_goal"]], dim=-1)
                batch["next", "state"] = torch.cat(
                    [batch["next", "observation"], batch["next", "desired_goal"]], dim=-1)

                loss_vals = loss_module(batch)

                optimizer_actor.zero_grad()
                loss_vals["loss_actor"].backward()
                optimizer_actor.step()

                optimizer_q.zero_grad()
                loss_vals["loss_qvalue"].backward()
                optimizer_q.step()

                optimizer_alpha.zero_grad()
                loss_vals["loss_alpha"].backward()
                optimizer_alpha.step()

                target_net_updater.step()

            collector.update_policy_weights_()
            torch.save(obj = actor.state_dict(), f = Path(__file__).parent / "actor.pt")

            writer.add_scalar(tag = "Loss/Actor",     scalar_value = loss_vals["loss_actor"].item(),  global_step=collected)
            writer.add_scalar(tag = "Loss/Critic_Q",  scalar_value = loss_vals["loss_qvalue"].item(), global_step=collected)
            writer.add_scalar(tag = "Loss/Alpha",     scalar_value = loss_vals["loss_alpha"].item(),  global_step=collected)
            writer.add_scalar(tag = "Train/Entropy",  scalar_value = loss_vals["entropy"].item(),     global_step=collected)
            writer.add_scalar(tag = "Train/Alpha",    scalar_value = loss_vals["alpha"].item(),       global_step=collected)

        # reward logging stays outside: it doesn't depend on loss_vals
        writer.add_scalar(tag = "Rollout/Reward", scalar_value = tensordict_data["next", "reward"].mean().item(), global_step = collected)
        final_rewards = tensordict_data["next", "reward"][tensordict_data["next", "done"]]
        writer.add_scalar(tag = "Rollout/ND_Success_rate", scalar_value = (final_rewards == 0).float().mean().item(), global_step = collected)

    writer.close()
    collector.shutdown()