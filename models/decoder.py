import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class DecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.conv = DoubleConv(in_channels + skip_channels, out_channels)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        x = self.conv(x)
        return x


class UNetDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder3 = DecoderBlock(256, 256, 256)
        self.decoder2 = DecoderBlock(256, 256, 128)
        self.decoder1 = DecoderBlock(128, 256, 64)
        self.refine = DoubleConv(64, 32)

    def forward(self, features):
        assert len(features) == 4, "UNetDecoder expects four feature maps."
        f1, f2, f3, f4 = features
        d3 = self.decoder3(f4, f3)
        d2 = self.decoder2(d3, f2)
        d1 = self.decoder1(d2, f1)
        out = self.refine(d1)
        out = F.interpolate(out, scale_factor=2, mode="bilinear", align_corners=False)
        out = F.interpolate(out, scale_factor=2, mode="bilinear", align_corners=False)
        return out
