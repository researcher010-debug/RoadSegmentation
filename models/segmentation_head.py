import torch.nn as nn


class SegmentationHead(nn.Module):
    def __init__(self, in_channels=32, hidden_channels=32, out_channels=1):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(
                in_channels, hidden_channels, kernel_size=3, padding=1, bias=False
            ),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, out_channels, kernel_size=1),
        )

    def forward(self, x):
        return self.head(x)
