import json
import os
from typing import List, Dict, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

from .policy import STATE_KEYS, TriggerPolicyNet, state_dict_to_tensor


def load_transitions(path: str) -> List[Dict]:
    transitions = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            transitions.append(json.loads(line))
    return transitions


class ValueNet(nn.Module):
    """
    Simple value network for trigger-generation PPO.
    Input: 9-dim state vector
    Output: scalar state value
    """

    def __init__(self, input_dim: int = 9, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def transitions_to_batch(
    transitions: List[Dict],
    device: str = "cpu",
) -> Dict[str, torch.Tensor]:
    states = []
    actions = []
    rewards = []
    next_states = []
    dones = []

    for t in transitions:
        state_tensor = state_dict_to_tensor(t["state"], device=device)
        next_state_tensor = state_dict_to_tensor(t["next_state"], device=device)

        action = int(t["action"]["trigger_generation"])
        reward = float(t["reward"])
        done = float(t["done"])

        states.append(state_tensor)
        actions.append(action)
        rewards.append(reward)
        next_states.append(next_state_tensor)
        dones.append(done)

    batch = {
        "states": torch.stack(states, dim=0),  # [B, 9]
        "actions": torch.tensor(actions, dtype=torch.long, device=device),  # [B]
        "rewards": torch.tensor(rewards, dtype=torch.float32, device=device),  # [B]
        "next_states": torch.stack(next_states, dim=0),  # [B, 9]
        "dones": torch.tensor(dones, dtype=torch.float32, device=device),  # [B]
    }
    return batch


def compute_returns_and_advantages(
    rewards: torch.Tensor,
    values: torch.Tensor,
    next_values: torch.Tensor,
    dones: torch.Tensor,
    gamma: float = 0.99,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    First simple version:
    target = r + gamma * V(next_state) * (1 - done)
    advantage = target - V(state)
    """
    targets = rewards + gamma * next_values * (1.0 - dones)
    advantages = targets - values
    return targets.detach(), advantages.detach()


def ppo_update_step(
    policy_net: TriggerPolicyNet,
    value_net: ValueNet,
    batch: Dict[str, torch.Tensor],
    policy_optim: optim.Optimizer,
    value_optim: optim.Optimizer,
    gamma: float = 0.99,
    clip_eps: float = 0.2,
    entropy_coef: float = 0.01,
) -> Dict[str, float]:
    states = batch["states"]
    actions = batch["actions"]
    rewards = batch["rewards"]
    next_states = batch["next_states"]
    dones = batch["dones"]

    with torch.no_grad():
        old_logits = policy_net(states)
        old_dist = Categorical(logits=old_logits)
        old_log_probs = old_dist.log_prob(actions)

        values = value_net(states)
        next_values = value_net(next_states)

        targets, advantages = compute_returns_and_advantages(
            rewards=rewards,
            values=values,
            next_values=next_values,
            dones=dones,
            gamma=gamma,
        )

        adv_mean = advantages.mean()
        adv_std = advantages.std().clamp(min=1e-8)
        advantages = (advantages - adv_mean) / adv_std

    logits = policy_net(states)
    dist = Categorical(logits=logits)
    log_probs = dist.log_prob(actions)
    entropy = dist.entropy().mean()

    values_pred = value_net(states)

    ratio = torch.exp(log_probs - old_log_probs)
    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages
    policy_loss = -torch.min(surr1, surr2).mean()

    value_loss = nn.functional.mse_loss(values_pred, targets)

    total_policy_loss = policy_loss - entropy_coef * entropy

    policy_optim.zero_grad()
    total_policy_loss.backward()
    policy_optim.step()

    value_optim.zero_grad()
    value_loss.backward()
    value_optim.step()

    trigger_rate = (actions.float().mean()).item()

    return {
        "policy_loss": float(policy_loss.item()),
        "value_loss": float(value_loss.item()),
        "entropy": float(entropy.item()),
        "mean_reward": float(rewards.mean().item()),
        "mean_target": float(targets.mean().item()),
        "mean_advantage": float(advantages.mean().item()),
        "trigger_rate": float(trigger_rate),
    }


def train_ppo(
    transition_path: str,
    save_dir: str,
    device: str = "cpu",
    hidden_dim: int = 64,
    policy_lr: float = 1e-3,
    value_lr: float = 1e-3,
    gamma: float = 0.99,
    clip_eps: float = 0.2,
    entropy_coef: float = 0.01,
    num_epochs: int = 20,
) -> Dict[str, float]:
    transitions = load_transitions(transition_path)
    if len(transitions) == 0:
        raise ValueError(f"No transitions found in {transition_path}")

    os.makedirs(save_dir, exist_ok=True)

    batch = transitions_to_batch(transitions, device=device)

    policy_net = TriggerPolicyNet(input_dim=len(STATE_KEYS), hidden_dim=hidden_dim).to(device)
    value_net = ValueNet(input_dim=len(STATE_KEYS), hidden_dim=hidden_dim).to(device)

    policy_optim = optim.Adam(policy_net.parameters(), lr=policy_lr)
    value_optim = optim.Adam(value_net.parameters(), lr=value_lr)

    history = []

    print(f"Loaded {len(transitions)} transitions")
    print(f"Training for {num_epochs} epochs on device={device}")

    last_stats = {}
    for epoch in range(1, num_epochs + 1):
        stats = ppo_update_step(
            policy_net=policy_net,
            value_net=value_net,
            batch=batch,
            policy_optim=policy_optim,
            value_optim=value_optim,
            gamma=gamma,
            clip_eps=clip_eps,
            entropy_coef=entropy_coef,
        )
        stats["epoch"] = epoch
        history.append(stats)
        last_stats = stats

        print(
            f"[Epoch {epoch:03d}] "
            f"policy_loss={stats['policy_loss']:.6f} "
            f"value_loss={stats['value_loss']:.6f} "
            f"entropy={stats['entropy']:.6f} "
            f"mean_reward={stats['mean_reward']:.6f} "
            f"trigger_rate={stats['trigger_rate']:.4f}"
        )

    policy_path = os.path.join(save_dir, "trigger_policy.pt")
    value_path = os.path.join(save_dir, "trigger_value.pt")
    history_path = os.path.join(save_dir, "train_history.json")

    torch.save(policy_net.state_dict(), policy_path)
    torch.save(value_net.state_dict(), value_path)

    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    print(f"\nSaved policy model to: {policy_path}")
    print(f"Saved value model to:  {value_path}")
    print(f"Saved training log to: {history_path}")

    return {
        "num_transitions": float(len(transitions)),
        "final_policy_loss": float(last_stats["policy_loss"]),
        "final_value_loss": float(last_stats["value_loss"]),
        "final_entropy": float(last_stats["entropy"]),
        "final_mean_reward": float(last_stats["mean_reward"]),
        "final_trigger_rate": float(last_stats["trigger_rate"]),
    }


if __name__ == "__main__":
    device = "cpu"
    transition_path = "results/synthetic/shoe/gpt-4o-mini/hyp_20_ppo/ppo_transitions.jsonl"
    save_dir = "results/synthetic/shoe/gpt-4o-mini/hyp_20_ppo/trained_policy"

    final_stats = train_ppo(
        transition_path=transition_path,
        save_dir=save_dir,
        device=device,
        hidden_dim=64,
        policy_lr=1e-3,
        value_lr=1e-3,
        gamma=0.99,
        clip_eps=0.2,
        entropy_coef=0.01,
        num_epochs=20,
    )

    print("\nFinal stats:")
    for k, v in final_stats.items():
        print(f"{k}: {v}")