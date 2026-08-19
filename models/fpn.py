import torch.nn as nn
import torch.nn.functional as F


# Conv Block
class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class FeaturePyramidNetwork(nn.Module):
    def __init__(self, in_channels, out_channels=256):
        super().__init__()
        assert len(in_channels) == 4
        self.lateral1 = nn.Conv2d(in_channels[0], out_channels, kernel_size=1)
        self.lateral2 = nn.Conv2d(in_channels[1], out_channels, kernel_size=1)
        self.lateral3 = nn.Conv2d(in_channels[2], out_channels, kernel_size=1)
        self.lateral4 = nn.Conv2d(in_channels[3], out_channels, kernel_size=1)
        self.smooth1 = ConvBlock(out_channels, out_channels)
        self.smooth2 = ConvBlock(out_channels, out_channels)
        self.smooth3 = ConvBlock(out_channels, out_channels)
        self.smooth4 = ConvBlock(out_channels, out_channels)

    def _upsample_add(self, x, y):
        x = F.interpolate(x, size=y.shape[-2:], mode="bilinear", align_corners=False)
        return x + y

    def forward(self, features):
        assert len(features) == 4, "UNetDecoder expects four feature maps."
        c1, c2, c3, c4 = features

        p4 = self.lateral4(c4)
        p3 = self._upsample_add(p4, self.lateral3(c3))
        p2 = self._upsample_add(p3, self.lateral2(c2))
        p1 = self._upsample_add(p2, self.lateral1(c1))

        # Refinement
        p4 = self.smooth4(p4)
        p3 = self.smooth3(p3)
        p2 = self.smooth2(p2)
        p1 = self.smooth1(p1)
        return [p1, p2, p3, p4]
