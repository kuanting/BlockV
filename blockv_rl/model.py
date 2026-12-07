"""Afterstate value network.

Input: a board with no falling piece (the board right after a placement).
Output: one value per piece type p = the expected discounted number of
lines cleared from here on, given that p is the piece to place next. One
forward pass therefore answers "how good is this board for every piece
that could come", which makes exact averaging over the random piece cheap.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .engine import H, NUM_SHAPES, W

VALUE_SCALE = 10.0      # network output 1.0 = 10 lines


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=1)
        self.c2 = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        return x + self.c2(F.relu(self.c1(F.relu(x))))


class ValueNet(nn.Module):
    def __init__(self, channels=64, blocks=6, hidden=256,
                 num_shapes=NUM_SHAPES):
        super().__init__()
        self.config = dict(channels=channels, blocks=blocks, hidden=hidden,
                           num_shapes=num_shapes)
        self.stem = nn.Conv2d(1, channels, 3, padding=1)
        self.blocks = nn.Sequential(*[Block(channels) for _ in range(blocks)])
        self.reduce = nn.Conv2d(channels, 8, 1)
        self.fc1 = nn.Linear(8 * H * W, hidden)
        self.fc2 = nn.Linear(hidden, num_shapes)
        self.register_buffer("bits", torch.arange(W))

    def planes(self, rows):
        """Row bitmasks [B, H] (any integer dtype) -> float planes [B,1,H,W]."""
        cells = (rows.long().unsqueeze(-1) >> self.bits) & 1
        return cells.unsqueeze(1).float()

    def forward(self, rows):
        """Values in lines, [B, num_shapes]; column j is piece id j + 1."""
        x = self.blocks(self.stem(self.planes(rows)))
        x = F.relu(self.reduce(F.relu(x))).flatten(1)
        return self.fc2(F.relu(self.fc1(x))).float() * VALUE_SCALE


def save(net, path, **extra):
    torch.save(dict(config=net.config, state=net.state_dict(), **extra), path)


def load(path, device="cuda"):
    ck = torch.load(path, map_location=device, weights_only=False)
    net = ValueNet(**ck["config"]).to(device)
    net.load_state_dict(ck["state"])
    return net, ck
