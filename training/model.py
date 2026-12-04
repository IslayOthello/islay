"""Configuration B: shared 8x64 residual policy/WDL/margin network, encoding v2."""
import torch
from torch import nn

ARCHITECTURE = "b8c64-v2"
ENCODING = "relative-2x8x8-a1-v1"
POLICY = "a1-h8-pass65-v1"
PARAMETERS = 606025

ARCHITECTURE_V3 = "b10c128-se-v3"
ENCODING_V3 = "relative-6x8x8-a1-v1"


class ConvBlock(nn.Sequential):
    def __init__(self, inputs, outputs, kernel):
        super().__init__(nn.Conv2d(inputs, outputs, kernel, padding=kernel // 2, bias=False),
                         nn.BatchNorm2d(outputs, eps=1e-5, momentum=0.1), nn.ReLU())


class SEBlock(nn.Module):
    def __init__(self, channels, reduction=4):
        super().__init__()
        hidden = max(8, channels // reduction)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=True),
            nn.ReLU(),
            nn.Conv2d(hidden, channels, 1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x.mean(dim=(2, 3), keepdim=True))


class ResidualBlock(nn.Module):
    def __init__(self, channels=64, use_se=False):
        super().__init__()
        self.first = ConvBlock(channels, channels, 3)
        self.second = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                                    nn.BatchNorm2d(channels, eps=1e-5, momentum=0.1))
        self.se = SEBlock(channels) if use_se else nn.Identity()

    def forward(self, x):
        return torch.relu(x + self.se(self.second(self.first(x))))


class PolicyValueNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(ConvBlock(2, 64, 3), *(ResidualBlock() for _ in range(8)))
        self.policy = nn.Sequential(ConvBlock(64, 2, 1), nn.Flatten(), nn.Linear(128, 65))
        self.value = nn.Sequential(ConvBlock(64, 1, 1), nn.Flatten(), nn.Linear(64, 64),
                                   nn.ReLU(), nn.Linear(64, 2), nn.Tanh())

    def forward(self, board):
        features = self.trunk(board)
        values = self.value(features)
        return self.policy(features), values[..., 0:1], values[..., 1:2]


class PolicyValueNetV3(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(ConvBlock(6, 128, 3), *(ResidualBlock(128, use_se=True) for _ in range(10)))
        self.policy = nn.Sequential(ConvBlock(128, 4, 1), nn.Flatten(), nn.Linear(256, 65))
        self.value = nn.Sequential(ConvBlock(128, 2, 1), nn.Flatten(), nn.Linear(128, 128),
                                   nn.ReLU(), nn.Linear(128, 2), nn.Tanh())

    def forward(self, board):
        features = self.trunk(board)
        values = self.value(features)
        return self.policy(features), values[..., 0:1], values[..., 1:2]


MODEL_SPECS = {
    ARCHITECTURE: {"cls": PolicyValueNet, "encoding": ENCODING, "planes": 2, "parameters": PARAMETERS},
    ARCHITECTURE_V3: {"cls": PolicyValueNetV3, "encoding": ENCODING_V3, "planes": 6, "parameters": None},
}


def build_model(arch=ARCHITECTURE):
    if arch not in MODEL_SPECS:
        raise ValueError(f"unsupported architecture: {arch}")
    return MODEL_SPECS[arch]["cls"]()


def model_spec(arch=ARCHITECTURE):
    if arch not in MODEL_SPECS:
        raise ValueError(f"unsupported architecture: {arch}")
    return MODEL_SPECS[arch]


def encode(boards):
    """Mover-relative uint64 pairs; row 0 = rank 1, column 0 = file a."""
    planes = []
    for player, opponent in boards:
        if min(player, opponent) < 0 or max(player, opponent) >= 1 << 64 or player & opponent:
            raise ValueError("expected disjoint uint64 bitboards")
        planes.append([[(bits >> sq) & 1 for sq in range(64)] for bits in (player, opponent)])
    return torch.tensor(planes, dtype=torch.float32).reshape(len(boards), 2, 8, 8)


def transform_action(action, symmetry):
    if not 0 <= action <= 64 or not 0 <= symmetry < 8:
        raise ValueError("invalid action or symmetry")
    if action == 64:
        return action
    x, y = action % 8, action // 8
    if symmetry & 1:
        x = 7 - x
    if symmetry & 2:
        y = 7 - y
    if symmetry & 4:
        x, y = y, x
    return y * 8 + x


def transform_policy(policy, symmetry, inverse=False):
    """Move policy/mask with the board; inverse maps predictions to the original board."""
    mapping = torch.tensor([transform_action(a, symmetry) for a in range(65)], device=policy.device)
    if inverse:
        return policy[..., mapping]
    result = torch.empty_like(policy)
    result[..., mapping] = policy
    return result


def policy_value_loss(logits, wdl, margin, target_policy, target_wdl, target_margin, legal,
                      wdl_weight=1.0, margin_weight=1.0):
    """Terminal samples are excluded. Regularization belongs to the optimizer/config."""
    if (logits.ndim != 2 or logits.shape[0] == 0 or logits.shape != target_policy.shape
            or logits.shape != legal.shape or logits.shape[-1] != 65):
        raise ValueError("policy shape mismatch")
    if wdl.shape != target_wdl.shape or margin.shape != target_margin.shape or wdl.shape != (logits.shape[0], 1):
        raise ValueError("value shape mismatch")
    if not torch.isfinite(logits).all() or not torch.isfinite(wdl).all() or not torch.isfinite(margin).all():
        raise ValueError("non-finite network output")
    legal = legal.bool()
    if not legal.any(dim=1).all() or not torch.isfinite(target_policy).all() or (target_policy < 0).any():
        raise ValueError("invalid policy target/mask")
    if (target_policy.masked_select(~legal) != 0).any() or not torch.allclose(
            target_policy.sum(dim=1), torch.ones_like(target_policy[:, 0]), atol=1e-6):
        raise ValueError("target policy must sum to one over legal actions")
    if (not torch.isfinite(target_wdl).all() or not torch.isfinite(target_margin).all() or
            (target_wdl.abs() > 1).any() or (target_margin.abs() > 1).any()):
        raise ValueError("invalid value targets")
    policy, wdl_loss, margin_loss, _ = policy_value_terms(
        logits, wdl, margin, target_policy, target_wdl, target_margin, legal)
    return policy.mean() + wdl_weight * wdl_loss.mean() + margin_weight * margin_loss.mean()


def policy_value_terms(logits, wdl, margin, target_policy, target_wdl, target_margin, legal,
                        include_entropy=True):
    """Per-position terms for already validated batches; avoid per-field GPU synchronization."""
    logp = torch.log_softmax(logits.masked_fill(~legal, -torch.inf), dim=1).masked_fill(~legal, 0)
    probabilities = logp.exp().masked_fill(~legal, 0)
    entropy = -(probabilities * logp).sum(dim=1) if include_entropy else torch.zeros_like(wdl[:, 0])
    return (-(target_policy * logp).sum(dim=1), (wdl - target_wdl).square().flatten(),
            (margin - target_margin).square().flatten(), entropy)
