import torch.nn as nn
import timm


class MambaEncoder(nn.Module):
    def __init__(
        self, model_name="mambaout_small", pretrained=True, out_indices=(0, 1, 2, 3)
    ):
        super().__init__()
        self.backbone = timm.create_model(
            model_name=model_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=out_indices,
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
            if feature.shape[1] not in self.channels:
                feature = feature.permute(0, 3, 1, 2).contiguous()
            outputs.append(feature)
        return outputs
