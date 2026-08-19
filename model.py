import torch
import torch.nn as nn
from models.mamba_encoder import MambaEncoder
from models.swin_encoder import SwinEncoder
from models.feature_fusion import FeatureFusion
from models.fpn import FeaturePyramidNetwork
from models.decoder import UNetDecoder
from models.segmentation_head import SegmentationHead


class HybridRoadSegmentationModel(nn.Module):
    def __init__(
        self,
        pretrained=True,
        image_size=256,
    ):
        super().__init__()
        self.mamba_encoder = MambaEncoder(
            model_name="mambaout_small",
            pretrained=pretrained,
        )
        self.swin_encoder = SwinEncoder(
            model_name="swin_tiny_patch4_window7_224",
            pretrained=pretrained,
            img_size=image_size,
        )
        self.fusion = FeatureFusion(
            mamba_channels=self.mamba_encoder.get_channels(),
            swin_channels=self.swin_encoder.get_channels(),
            out_channels=256,
        )
        self.fpn = FeaturePyramidNetwork(
            in_channels=[256, 256, 256, 256], out_channels=256
        )
        self.decoder = UNetDecoder()
        self.segmentation_head = SegmentationHead(
            in_channels=32, hidden_channels=32, out_channels=1
        )

    def forward(self, x):
        mamba_features = self.mamba_encoder(x)
        swin_features = self.swin_encoder(x)
        fused_features = self.fusion(
            mamba_features,
            swin_features,
        )
        pyramid_features = self.fpn(fused_features)
        decoder_output = self.decoder(pyramid_features)
        logits = self.segmentation_head(decoder_output)
        return logits


if __name__ == "__main__":
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    IMAGE_SIZE = 256
    model = HybridRoadSegmentationModel(
        pretrained=True,
        image_size=IMAGE_SIZE,
    ).to(DEVICE)
    model.eval()
    print("=" * 60)
    print("Hybrid Mamba-Swin Road Segmentation Network")
    print("=" * 60)
    x = torch.randn(2, 3, IMAGE_SIZE, IMAGE_SIZE).to(DEVICE)
    with torch.no_grad():
        y = model(x)
    print("\nInput Shape")
    print(x.shape)
    print("\nOutput Shape")
    print(y.shape)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("\nTotal Parameters")
    print(f"{total_params:,}")
    print("\nTrainable Parameters")
    print(f"{trainable_params:,}")
