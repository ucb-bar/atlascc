"""Export one of six modules, with random weights and two input cases, to OUT_DIR.

Usage: python examples/export_ops.py qlinear|attention|relu_after_residual|two_mlp|mlp_cumsum_mlp|mlp_host_mlp OUT_DIR
"""
import sys
from pathlib import Path

import torch
from torch import nn
from transformers.models.llama.modeling_llama import LlamaAttention, LlamaConfig

from export_k32 import export

BF16 = torch.bfloat16


# The bundle check needs panels of 32 rows with different scales, so a module with several has larger weights in one.
class QLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(2048, 256, bias=False, dtype=BF16)
        self.linear.weight.data[:32] *= 4

    def forward(self, x):
        return self.linear(x)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        config = LlamaConfig(hidden_size=128, num_attention_heads=2, attn_implementation="eager")
        self.attn = LlamaAttention(config, layer_idx=0).to(BF16)
        self.attn.q_proj.weight.data[:32] *= 4

    def forward(self, x, cos, sin, mask):
        return self.attn(x, (cos[0], sin[0]), mask)[0]


class ReluAfterResidual(nn.Module):
    def __init__(self):
        super().__init__()
        self.skip = nn.Conv2d(64, 128, 1, stride=2, dtype=BF16)
        self.skip.weight.data[:32] *= 4
        self.head = nn.Linear(6272, 2, dtype=BF16)

    def forward(self, x, y):
        return self.head(torch.relu((self.skip(x) + y).flatten(1)))


class TwoMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(32, 32, dtype=BF16)
        self.fc2 = nn.Linear(32, 32, dtype=BF16)

    def forward(self, x):
        return torch.relu(self.fc2(torch.relu(self.fc1(x))))


class MLPCumsumMLP(TwoMLP):
    def forward(self, x):
        return torch.relu(self.fc2(torch.cumsum(torch.relu(self.fc1(x)), dim=-1)))


# atlas-mlir places a cumulative sum on Atlas only along the last dimension, so this one runs on the host.
class MLPHostMLP(TwoMLP):
    def forward(self, x):
        return torch.relu(self.fc2(torch.cumsum(torch.relu(self.fc1(x)), dim=0)))


def draw(*shapes):
    return [tuple(torch.randn(shape, dtype=BF16) for shape in shapes) for _ in range(2)]


def attention_inputs():
    angles = torch.outer(torch.arange(64.), 10000 ** (-torch.arange(0, 64, 2) / 64)).repeat(1, 2)[None, None]
    mask = torch.full((1, 1, 64, 64), torch.finfo(BF16).min, dtype=BF16).triu(1)
    return [(x, angles.cos().to(BF16), angles.sin().to(BF16), mask.clone()) for x, in draw((1, 64, 128))]


MODULES = {"qlinear": (QLinear, lambda: draw((1, 64, 2048))),
           "attention": (Attention, attention_inputs),
           "relu_after_residual": (ReluAfterResidual, lambda: draw((1, 64, 13, 13), (1, 128, 7, 7))),
           "two_mlp": (TwoMLP, lambda: draw((32, 32))),
           "mlp_cumsum_mlp": (MLPCumsumMLP, lambda: draw((32, 32))),
           "mlp_host_mlp": (MLPHostMLP, lambda: draw((32, 32)))}

if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in MODULES:
        raise SystemExit(__doc__)
    export(*MODULES[sys.argv[1]], Path(sys.argv[2]))
