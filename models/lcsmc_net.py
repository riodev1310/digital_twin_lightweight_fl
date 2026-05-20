from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthwiseSeparableConv1d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, stride: int = 1) -> None:
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.dw = nn.Conv1d(in_ch, in_ch, kernel_size, stride=stride, padding=padding, groups=in_ch, bias=False)
        self.pw = nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm1d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.pw(self.dw(x))))


class ChannelAttention1d(nn.Module):
    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(4, channels // reduction)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.mean(dim=-1)
        a = F.relu(self.fc1(s), inplace=True)
        a = torch.sigmoid(self.fc2(a)).unsqueeze(-1)
        return x * a


class MultiScaleConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        branch = max(4, out_ch // 3)
        self.b3 = DepthwiseSeparableConv1d(in_ch, branch, 3)
        self.b5 = DepthwiseSeparableConv1d(in_ch, branch, 5)
        self.b7 = DepthwiseSeparableConv1d(in_ch, out_ch - 2 * branch, 7)
        self.fuse = nn.Sequential(
            nn.Conv1d(out_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.attn = ChannelAttention1d(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.cat([self.b3(x), self.b5(x), self.b7(x)], dim=1)
        return self.attn(self.fuse(y))


class LCSMCEncoder(nn.Module):
    def __init__(self, in_channels: int = 1, base_channels: int = 32) -> None:
        super().__init__()
        self.stem = DepthwiseSeparableConv1d(in_channels, base_channels, 3)
        self.block1 = MultiScaleConvBlock(base_channels, base_channels)
        self.block2 = MultiScaleConvBlock(base_channels, base_channels * 2)
        self.block3 = MultiScaleConvBlock(base_channels * 2, base_channels * 2)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.out_dim = base_channels * 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        return self.pool(x).squeeze(-1)


class LCSMCNetClassifier(nn.Module):
    def __init__(self, num_features: int, num_outputs: int, base_channels: int = 32, dropout: float = 0.2) -> None:
        super().__init__()
        self.num_features = int(num_features)
        self.num_outputs = int(num_outputs)
        self.encoder = LCSMCEncoder(1, base_channels)
        self.classifier = nn.Sequential(
            nn.Linear(self.encoder.out_dim, self.encoder.out_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(self.encoder.out_dim, self.num_outputs),
        )

    def to_conv_input(self, x: torch.Tensor) -> torch.Tensor:
        return x.unsqueeze(1) if x.dim() == 2 else x

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(self.to_conv_input(x))

    def forward_head(self, features: torch.Tensor) -> torch.Tensor:
        return self.classifier(features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_head(self.forward_features(x))

    def get_encoder_state_dict(self) -> dict[str, torch.Tensor]:
        return copy.deepcopy(self.encoder.state_dict())

    def get_classifier_state_dict(self) -> dict[str, torch.Tensor]:
        return copy.deepcopy(self.classifier.state_dict())

    def load_split_state_dicts(self, encoder_state: dict[str, torch.Tensor], classifier_state: dict[str, torch.Tensor]) -> None:
        self.encoder.load_state_dict(encoder_state, strict=True)
        self.classifier.load_state_dict(classifier_state, strict=True)


def build_lcsmc_net(num_features: int, num_outputs: int, cfg: Any) -> LCSMCNetClassifier:
    return LCSMCNetClassifier(
        num_features=num_features,
        num_outputs=num_outputs,
        base_channels=cfg.model.base_channels,
        dropout=cfg.model.dropout,
    )

