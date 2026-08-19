import torch
import torch.nn as nn
import torch.nn.functional as F


class BCELoss(nn.Module):
    """
    Binary Cross Entropy Loss
    Used for optimization.
    """

    def __init__(self):
        super().__init__()
        self.loss = nn.BCEWithLogitsLoss()

    def forward(self, logits, targets):
        targets = targets.float()
        return self.loss(logits, targets)


class DiceLoss(nn.Module):
    """
    Dice Loss
    Used only for monitoring.
    """

    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        probs = probs.view(-1)
        targets = targets.view(-1).float()
        intersection = (probs * targets).sum()
        dice = (2.0 * intersection + self.smooth) / (
            probs.sum() + targets.sum() + self.smooth
        )
        return 1.0 - dice


class BoundaryLoss(nn.Module):
    """
    Simple Boundary Loss
    Computes L1 difference between
    image gradients.
    """

    def __init__(self):
        super().__init__()

    def gradient(self, x):
        dx = torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1])
        dy = torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :])
        return dx, dy

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        targets = targets.float()
        px, py = self.gradient(probs)
        tx, ty = self.gradient(targets)
        loss = F.l1_loss(px, tx) + F.l1_loss(py, ty)
        return loss


class TopologyLoss(nn.Module):
    """
    Lightweight Topology Loss
    Uses Average Pooling to compare
    structural consistency.
    """

    def __init__(self):
        super().__init__()
        self.pool = nn.AvgPool2d(kernel_size=5, stride=1, padding=2)

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        targets = targets.float()
        pred_structure = self.pool(probs)
        gt_structure = self.pool(targets)
        return F.mse_loss(pred_structure, gt_structure)


if __name__ == "__main__":
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    logits = torch.randn(2, 1, 512, 512).to(DEVICE)
    targets = torch.randint(0, 2, (2, 1, 512, 512)).float().to(DEVICE)
    bce = BCELoss().to(DEVICE)
    dice = DiceLoss().to(DEVICE)
    boundary = BoundaryLoss().to(DEVICE)
    topology = TopologyLoss().to(DEVICE)
    print("=" * 60)
    print("Loss Functions")
    print("=" * 60)
    print("BCE Loss      :", bce(logits, targets).item())
    print("Dice Loss     :", dice(logits, targets).item())
    print("Boundary Loss :", boundary(logits, targets).item())
    print("Topology Loss :", topology(logits, targets).item())
