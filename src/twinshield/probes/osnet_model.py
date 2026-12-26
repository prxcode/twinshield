# Adapted from torchreid (https://github.com/KaiyangZhou/deep-person-reid).
# Copyright (c) 2018 Kaiyang Zhou, MIT License, see licenses/torchreid.txt
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class ConvBlock(nn.Module):
    def __init__(self, inp: int, out: int, kernel: int = 1, stride: int = 1, relu: bool = True):
        super().__init__()
        self.conv = nn.Conv2d(inp, out, kernel, stride, kernel // 2, bias=False)
        self.bn = nn.BatchNorm2d(out)
        self.relu = nn.ReLU(inplace=True) if relu else nn.Identity()

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class LightConv(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.conv1 = nn.Conv2d(width, width, 1, bias=False)
        self.conv2 = nn.Conv2d(width, width, 3, padding=1, bias=False, groups=width)
        self.bn = nn.BatchNorm2d(width)

    def forward(self, x):
        return F.relu(self.bn(self.conv2(self.conv1(x))), inplace=True)


class ChannelGate(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.fc1 = nn.Conv2d(width, width // 16, 1)
        self.fc2 = nn.Conv2d(width // 16, width, 1)

    def forward(self, x):
        gate = F.relu(self.fc1(F.adaptive_avg_pool2d(x, 1)))
        return x * torch.sigmoid(self.fc2(gate))


class OSBlock(nn.Module):
    """Looks at four sizes of detail at once and mixes them with a shared gate."""

    def __init__(self, inp: int, out: int):
        super().__init__()
        mid = out // 4
        self.conv1 = ConvBlock(inp, mid)
        self.conv2a = LightConv(mid)
        self.conv2b = nn.Sequential(*(LightConv(mid) for _ in range(2)))
        self.conv2c = nn.Sequential(*(LightConv(mid) for _ in range(3)))
        self.conv2d = nn.Sequential(*(LightConv(mid) for _ in range(4)))
        self.gate = ChannelGate(mid)
        self.conv3 = ConvBlock(mid, out, relu=False)
        self.downsample = ConvBlock(inp, out, relu=False) if inp != out else nn.Identity()

    def forward(self, x):
        y = self.conv1(x)
        branches = (self.conv2a, self.conv2b, self.conv2c, self.conv2d)
        mixed = sum(self.gate(branch(y)) for branch in branches)
        return F.relu(self.conv3(mixed) + self.downsample(x))


class OSNet(nn.Module):
    """OSNet x1.0. Layer names match the original so its weights can be loaded."""

    def __init__(self):
        super().__init__()

        def stage(inp: int, out: int, pool: bool) -> nn.Sequential:
            layers = [OSBlock(inp, out), OSBlock(out, out)]
            if pool:
                layers.append(nn.Sequential(ConvBlock(out, out), nn.AvgPool2d(2)))
            return nn.Sequential(*layers)

        self.conv1 = ConvBlock(3, 64, 7, 2)
        self.conv2 = stage(64, 256, pool=True)
        self.conv3 = stage(256, 384, pool=True)
        self.conv4 = stage(384, 512, pool=False)
        self.conv5 = ConvBlock(512, 512)
        self.fc = nn.Sequential(nn.Linear(512, 512), nn.BatchNorm1d(512), nn.ReLU(inplace=True))

    def forward(self, x):
        x = F.max_pool2d(self.conv1(x), 3, 2, 1)
        x = self.conv5(self.conv4(self.conv3(self.conv2(x))))
        return self.fc(x.mean(dim=(2, 3)))


def load_osnet(path) -> OSNet:
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = state.get("state_dict", state)
    state = {k.removeprefix("module."): v for k, v in state.items()}
    # the last layer names the people of the old training set, it is not needed
    state = {k: v for k, v in state.items() if not k.startswith("classifier.")}
    model = OSNet()
    model.load_state_dict(state)
    return model
