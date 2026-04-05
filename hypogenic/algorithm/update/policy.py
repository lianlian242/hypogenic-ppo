import torch
import torch.nn as nn
from torch.distributions import Categorical

STATE_KEYS = [
    "best_reward",
    "avg_reward",
    "best_acc",
    "avg_acc",
    "avg_visits",
    "bank_size",
    "wrong_bank_size",
    "num_wrong_hypotheses",
    "progress",
]

STATE_DIM = len(STATE_KEYS)


def state_dict_to_tensor(state: dict, device: str = "cpu") -> torch.Tensor:
    values = [float(state[k]) for k in STATE_KEYS]
    return torch.tensor(values, dtype=torch.float32, device=device)


def tensor_to_action(logits: torch.Tensor, deterministic: bool = False) -> int:
    if deterministic:
        return torch.argmax(logits, dim=-1).item()
    dist = Categorical(logits=logits)
    return dist.sample().item()


class TriggerPolicyNet(nn.Module):
    """
    input: 9-dim state vector
    output: logits over 2 actions
        0 = do not trigger generation
        1 = trigger generation
    """

    def __init__(self, input_dim: int = STATE_DIM, hidden_dim: int = 64):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def save(self, path: str):
        torch.save(
            {
                "state_dict": self.state_dict(),
                "input_dim": self.input_dim,
                "hidden_dim": self.hidden_dim,
            },
            path,
        )

    @classmethod
    def load(cls, path: str, device: str = "cpu"):
        checkpoint = torch.load(path, map_location=device)

        # New format:
        # {
        #   "state_dict": ...,
        #   "input_dim": ...,
        #   "hidden_dim": ...
        # }
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            model = cls(
                input_dim=checkpoint.get("input_dim", STATE_DIM),
                hidden_dim=checkpoint.get("hidden_dim", 64),
            )
            model.load_state_dict(checkpoint["state_dict"])
            model.to(device)
            model.eval()
            return model

        # Old format:
        # directly saved model.state_dict()
        model = cls(input_dim=STATE_DIM, hidden_dim=64)
        model.load_state_dict(checkpoint)
        model.to(device)
        model.eval()
        return model


class TriggerPolicyAdapter:
    """
    Adapter so PPOUpdate can call policy.act(state_dict)
    and still get back the format it already expects.
    """

    def __init__(self, model: TriggerPolicyNet, device: str = "cpu", deterministic: bool = False):
        self.model = model.to(device)
        self.device = device
        self.deterministic = deterministic
        self.model.eval()

    @torch.no_grad()
    def act(self, state: dict, deterministic: bool = None):
        if deterministic is None:
            deterministic = self.deterministic

        x = state_dict_to_tensor(state, self.device).unsqueeze(0)
        logits = self.model(x)
        action = tensor_to_action(logits, deterministic=deterministic)

        return {
            "trigger_generation": int(action)
        }