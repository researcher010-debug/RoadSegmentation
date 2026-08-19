import torch.nn as nn
import timm


class SwinEncoder(nn.Module):
    def __init__(
        self,
        model_name="swin_tiny_patch4_window7_224",
        pretrained=True,
        img_size=256,
        out_indices=(0, 1, 2, 3),
    ):
        super().__init__()
        self.backbone = timm.create_model(
            model_name=model_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=out_indices,
            img_size=img_size,
        )
        self.feature_info = self.backbone.feature_info
        self.channels = self.feature_info.channels()
        self.reductions = self.feature_info.reduction()

    def get_channels(self):
        return self.channels

    def get_reductions(self):
        return self.reductions

    def forward(self, x):
        features = self.backbone(x)
        outputs = []
        for feature in features:
            if feature.ndim != 4:
                raise RuntimeError(f"Unexpected feature shape: {feature.shape}")
            if feature.shape[1] not in self.channels:
                feature = feature.permute(0, 3, 1, 2).contiguous()

            outputs.append(feature)
        return outputs
