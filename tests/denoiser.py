"""
Lightweight diffusion-inspired denoiser for adversarial face images.

Architecture: UNet-style convolutional autoencoder with skip connections.
Input/Output: (B, 3, 160, 160) tensors in range [-1, 1].
~930K parameters — trainable on CPU in ~10-15 minutes.
"""

import torch
import torch.nn as nn


class LightweightDenoiser(nn.Module):
    """
    UNet-style denoiser with skip connections.

    Encoder: 3 -> 32 -> 64 -> 128 (conv blocks + MaxPool)
    Bottleneck: 128 -> 128 (2 conv layers)
    Decoder: 128 -> 64 -> 32 -> 3 (ConvTranspose + skip concat)
    Output: Tanh activation ensures [-1, 1] range.
    """

    def __init__(self):
        super().__init__()

        # Encoder
        self.enc1 = self._conv_block(3, 32)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = self._conv_block(32, 64)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = self._conv_block(64, 128)
        self.pool3 = nn.MaxPool2d(2)

        # Bottleneck
        self.bottleneck = nn.Sequential(
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )

        # Decoder with skip connections
        self.up3 = nn.ConvTranspose2d(128, 128, 2, stride=2)
        self.dec3 = self._conv_block(256, 64)   # 128 + 128 skip
        self.up2 = nn.ConvTranspose2d(64, 64, 2, stride=2)
        self.dec2 = self._conv_block(128, 32)   # 64 + 64 skip
        self.up1 = nn.ConvTranspose2d(32, 32, 2, stride=2)
        self.dec1 = self._conv_block(64, 32)    # 32 + 32 skip

        # Output
        self.out_conv = nn.Conv2d(32, 3, 1)
        self.tanh = nn.Tanh()

    def _conv_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)                    # (B, 32, 160, 160)
        e2 = self.enc2(self.pool1(e1))       # (B, 64, 80, 80)
        e3 = self.enc3(self.pool2(e2))       # (B, 128, 40, 40)

        # Bottleneck
        b = self.bottleneck(self.pool3(e3))  # (B, 128, 20, 20)

        # Decoder with skip connections
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))   # (B, 64, 40, 40)
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))  # (B, 32, 80, 80)
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))  # (B, 32, 160, 160)

        return self.tanh(self.out_conv(d1))  # (B, 3, 160, 160)
