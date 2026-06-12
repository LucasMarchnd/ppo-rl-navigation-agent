import os
import random
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import tyro
from torch.distributions.normal import Normal
from torch.utils.tensorboard import SummaryWriter

from demo_env import GridNavigationEnv


@dataclass
class Args:
    exp_name: str = "ppo_navigation_demo"
    seed: int = 1
    torch_deterministic: bool = True
    cuda: bool = True
    total_timesteps: int = 100_000
    learning_rate: float = 1e-4
    num_steps: int = 1024
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    num_minibatches: int = 16
    update_epochs: int = 10
    norm_adv: bool = True
    clip_coef: float = 0.2
    ent_coef: float = 0.001
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    save_model: bool = True

    batch_size: int = 0
    minibatch_size: int = 0
    num_iterations: int = 0


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class Agent(nn.Module):
    def __init__(self, env):
        super().__init__()

        obs_space = env.observation_space
        self.map_shape = obs_space["map"].shape
        self.pose_shape = obs_space["robot_pose"].shape

        self.cnn = nn.Sequential(
            layer_init(nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1)),
            nn.ReLU(),
            layer_init(nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1)),
            nn.ReLU(),
            layer_init(nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1)),
            nn.ReLU(),
            nn.Flatten(),
        )

        with torch.no_grad():
            dummy_map = torch.zeros(1, 1, *self.map_shape)
            cnn_output_dim = self.cnn(dummy_map).shape[1]

        combined_input_dim = cnn_output_dim + self.pose_shape[0]

        self.critic = nn.Sequential(
            layer_init(nn.Linear(combined_input_dim, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, 1), std=1.0),
        )

        self.actor_mean = nn.Sequential(
            layer_init(nn.Linear(combined_input_dim, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, np.prod(env.action_space.shape)), std=0.01),
        )
        self.actor_logstd = nn.Parameter(torch.zeros(1, np.prod(env.action_space.shape)))

    def _process_obs(self, obs):
        map_obs = obs["map"].unsqueeze(1).float()
        cnn_out = self.cnn(map_obs)
        return torch.cat([cnn_out, obs["robot_pose"].float()], dim=1)

    def get_value(self, x):
        return self.critic(self._process_obs(x))

    def get_action_and_value(self, x, action=None):
        processed_obs = self._process_obs(x)
        action_mean = self.actor_mean(processed_obs)
        action_logstd = self.actor_logstd.expand_as(action_mean)
        action_std = torch.exp(action_logstd)
        probs = Normal(action_mean, action_std)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action).sum(1), probs.entropy().sum(1), self.critic(processed_obs)


def obs_to_tensor(obs, device):
    return {
        "robot_pose": torch.tensor(obs["robot_pose"], dtype=torch.float32, device=device).unsqueeze(0),
        "map": torch.tensor(obs["map"], dtype=torch.float32, device=device).unsqueeze(0),
    }


def main():
    args = tyro.cli(Args)
    args.batch_size = args.num_steps
    args.minibatch_size = args.batch_size // args.num_minibatches
    args.num_iterations = args.total_timesteps // args.batch_size

    run_name = f"navigation__{args.exp_name}__{args.seed}__{int(time.time())}"
    writer = SummaryWriter(f"runs/{run_name}")
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % "\n".join(f"|{key}|{value}|" for key, value in vars(args).items()),
    )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")
    env = GridNavigationEnv()
    obs_np, _ = env.reset(seed=args.seed)

    agent = Agent(env).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)

    obs = {
        "robot_pose": torch.zeros((args.num_steps,) + env.observation_space["robot_pose"].shape, device=device),
        "map": torch.zeros((args.num_steps,) + env.observation_space["map"].shape, device=device),
    }
    actions = torch.zeros((args.num_steps,) + env.action_space.shape, device=device)
    logprobs = torch.zeros((args.num_steps,), device=device)
    rewards = torch.zeros((args.num_steps,), device=device)
    dones = torch.zeros((args.num_steps,), device=device)
    values = torch.zeros((args.num_steps,), device=device)

    global_step = 0
    start_time = time.time()
    next_obs = obs_to_tensor(obs_np, device)
    next_done = torch.zeros(1, device=device)

    for iteration in range(1, args.num_iterations + 1):
        if args.anneal_lr:
            frac = 1.0 - (iteration - 1.0) / args.num_iterations
            optimizer.param_groups[0]["lr"] = frac * args.learning_rate

        episodic_return = 0.0
        for step in range(args.num_steps):
            global_step += 1
            obs["robot_pose"][step] = next_obs["robot_pose"].squeeze(0)
            obs["map"][step] = next_obs["map"].squeeze(0)
            dones[step] = next_done

            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(next_obs)
                values[step] = value.flatten()
            actions[step] = action
            logprobs[step] = logprob

            obs_np, reward, terminated, truncated, _ = env.step(action.cpu().numpy().flatten())
            done = terminated or truncated
            episodic_return += reward
            rewards[step] = torch.tensor(reward, device=device)
            next_obs = obs_to_tensor(obs_np, device)
            next_done = torch.tensor([done], dtype=torch.float32, device=device)

            if done:
                writer.add_scalar("charts/episodic_return", episodic_return, global_step)
                obs_np, _ = env.reset()
                next_obs = obs_to_tensor(obs_np, device)
                next_done = torch.zeros(1, device=device)
                episodic_return = 0.0

        with torch.no_grad():
            next_value = agent.get_value(next_obs).reshape(1, -1)
            advantages = torch.zeros_like(rewards, device=device)
            lastgaelam = 0
            for t in reversed(range(args.num_steps)):
                if t == args.num_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - dones[t + 1]
                    nextvalues = values[t + 1]
                delta = rewards[t] + args.gamma * nextvalues * nextnonterminal - values[t]
                advantages[t] = lastgaelam = delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
            returns = advantages + values

        b_obs_pose = obs["robot_pose"].reshape((-1,) + env.observation_space["robot_pose"].shape)
        b_obs_map = obs["map"].reshape((-1,) + env.observation_space["map"].shape)
        b_logprobs = logprobs.reshape(-1)
        b_actions = actions.reshape((-1,) + env.action_space.shape)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)

        b_inds = np.arange(args.batch_size)
        for _ in range(args.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, args.batch_size, args.minibatch_size):
                mb_inds = b_inds[start : start + args.minibatch_size]
                mb_obs = {"robot_pose": b_obs_pose[mb_inds], "map": b_obs_map[mb_inds]}

                _, newlogprob, entropy, newvalue = agent.get_action_and_value(mb_obs, b_actions[mb_inds])
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                mb_advantages = b_advantages[mb_inds]
                if args.norm_adv:
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                newvalue = newvalue.view(-1)
                v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()
                entropy_loss = entropy.mean()
                loss = pg_loss - args.ent_coef * entropy_loss + args.vf_coef * v_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optimizer.step()

        writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
        writer.add_scalar("losses/value_loss", v_loss.item(), global_step)
        writer.add_scalar("losses/policy_loss", pg_loss.item(), global_step)
        writer.add_scalar("losses/entropy", entropy_loss.item(), global_step)
        writer.add_scalar("charts/SPS", int(global_step / (time.time() - start_time)), global_step)

    if args.save_model:
        model_path = f"runs/{run_name}/ppo_navigation_demo.pt"
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        torch.save(agent.state_dict(), model_path)
        print(f"model saved to {model_path}")

    env.close()
    writer.close()


if __name__ == "__main__":
    main()
