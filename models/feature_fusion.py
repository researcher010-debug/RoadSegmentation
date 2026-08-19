import torch
import torch.nn as nn


class FeatureFusionBlock(nn.Module):
    def __init__(self, mamba_channels, swin_channels, out_channels):
        super().__init__()
        self.fusion = nn.Sequential(
            nn.Conv2d(
                mamba_channels + swin_channels, out_channels, kernel_size=1, bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, mamba_feature, swin_feature):
        x = torch.cat([mamba_feature, swin_feature], dim=1)
        x = self.fusion(x)
        return x


class FeatureFusion(nn.Module):
    def __init__(self, mamba_channels, swin_channels, out_channels=256):
        super().__init__()
        assert len(mamba_channels) == 4
        assert len(swin_channels) == 4
        self.level1 = FeatureFusionBlock(
            mamba_channels[0], swin_channels[0], out_channels
        )
        self.level2 = FeatureFusionBlock(
            mamba_channels[1], swin_channels[1], out_channels
        )
        self.level3 = FeatureFusionBlock(
            mamba_channels[2], swin_channels[2], out_channels
        )
        self.level4 = FeatureFusionBlock(
            mamba_channels[3], swin_channels[3], out_channels
        )

    def forward(self, mamba_features, swin_features):
        assert len(mamba_features) == 4
        assert len(swin_features) == 4
        f1 = self.level1(mamba_features[0], swin_features[0])
        f2 = self.level2(mamba_features[1], swin_features[1])
        f3 = self.level3(mamba_features[2], swin_features[2])
        f4 = self.level4(mamba_features[3], swin_features[3])
        return [f1, f2, f3, f4]


# Testing

if __name__ == "__main__":
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    mamba_channels = [96, 192, 384, 576]
    swin_channels = [96, 192, 384, 768]

    mamba = [
        torch.randn(2, 96, 64, 64).to(DEVICE),
        torch.randn(2, 192, 32, 32).to(DEVICE),
        torch.randn(2, 384, 16, 16).to(DEVICE),
        torch.randn(2, 576, 8, 8).to(DEVICE),
    ]

    swin = [
        torch.randn(2, 96, 64, 64).to(DEVICE),
        torch.randn(2, 192, 32, 32).to(DEVICE),
        torch.randn(2, 384, 16, 16).to(DEVICE),
        torch.randn(2, 768, 8, 8).to(DEVICE),
    ]

    model = FeatureFusion(
        mamba_channels=mamba_channels,
        swin_channels=swin_channels,
        out_channels=256,
    ).to(DEVICE)

    model.eval()

    with torch.no_grad():
        outputs = model(mamba, swin)

    print("=" * 60)
    print("Feature Fusion")
    print("=" * 60)
    for i, feature in enumerate(outputs):
        print(f"F{i + 1} :", feature.shape)
