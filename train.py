from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm
import torch
from torch.utils.data import Dataset, DataLoader
from model import HybridRoadSegmentationModel
from losses import (
    BCELoss,
    DiceLoss,
    BoundaryLoss,
    TopologyLoss,
)
import pandas as pd
from reset_random import reset_random

reset_random(42)

DATA_DIR = Path("Data/processed")
TRAIN_IMAGE_DIR = DATA_DIR / "train" / "image"
TRAIN_MASK_DIR = DATA_DIR / "train" / "label"
TEST_IMAGE_DIR = DATA_DIR / "test" / "image"
TEST_MASK_DIR = DATA_DIR / "test" / "label"
MODEL_DIR = Path("trained_models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODEL_DIR / "best_model.pth"
HISTORY_PATH = MODEL_DIR / "history.pth"
HISTORY_CSV_PATH = MODEL_DIR / "training_history.csv"
IMAGE_SIZE = 256
BATCH_SIZE = 4
EPOCHS = 50
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 8
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(42)


class RoadDataset(Dataset):
    def __init__(self, image_dir, mask_dir):
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.images = sorted(
            [file for file in self.image_dir.iterdir() if file.is_file()]
        )

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image_path = self.images[index]
        mask_path = self.mask_dir / image_path.name
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(
            image, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR
        )
        image = image.astype(np.float32)
        image /= 255.0
        image = np.transpose(image, (2, 0, 1))
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(
            mask, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_NEAREST
        )
        mask = mask.astype(np.float32)
        mask /= 255.0
        mask = np.expand_dims(mask, axis=0)
        image = torch.from_numpy(image).float()
        mask = torch.from_numpy(mask).float()
        return (image, mask)


train_dataset = RoadDataset(TRAIN_IMAGE_DIR, TRAIN_MASK_DIR)
test_dataset = RoadDataset(TEST_IMAGE_DIR, TEST_MASK_DIR)
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=True,
    drop_last=False,
)
test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=True,
    drop_last=False,
)


model = HybridRoadSegmentationModel(pretrained=True, image_size=IMAGE_SIZE).to(DEVICE)
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
bce_loss = BCELoss().to(DEVICE)
dice_loss = DiceLoss().to(DEVICE)
boundary_loss = BoundaryLoss().to(DEVICE)
topology_loss = TopologyLoss().to(DEVICE)

optimizer = torch.optim.AdamW(
    model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)


def train_one_epoch(
    model, loader, optimizer, bce_loss, dice_loss, boundary_loss, topology_loss
):
    model.train()
    running_bce = 0.0
    running_dice = 0.0
    running_boundary = 0.0
    running_topology = 0.0
    progress = tqdm(loader, desc="Training", leave=False)
    for images, masks in progress:
        images = images.to(DEVICE, non_blocking=True)
        masks = masks.to(DEVICE, non_blocking=True)
        logits = model(images)
        bce = bce_loss(logits, masks)
        dice = dice_loss(logits, masks)
        boundary = boundary_loss(logits, masks)
        topology = topology_loss(logits, masks)
        optimizer.zero_grad(set_to_none=True)
        bce.backward()
        optimizer.step()
        running_bce += bce.item()
        running_dice += dice.item()
        running_boundary += boundary.item()
        running_topology += topology.item()
        progress.set_postfix(
            BCE=f"{bce.item():.4f}",
            Dice=f"{dice.item():.4f}",
            Boundary=f"{boundary.item():.4f}",
            Topology=f"{topology.item():.4f}",
        )
    num_batches = len(loader)
    epoch_bce = running_bce / num_batches
    epoch_dice = running_dice / num_batches
    epoch_boundary = running_boundary / num_batches
    epoch_topology = running_topology / num_batches
    return (epoch_bce, epoch_dice, epoch_boundary, epoch_topology)


@torch.no_grad()
def validate_one_epoch(
    model, loader, bce_loss, dice_loss, boundary_loss, topology_loss
):

    model.eval()
    running_bce = 0.0
    running_dice = 0.0
    running_boundary = 0.0
    running_topology = 0.0
    progress = tqdm(loader, desc="Validation", leave=False)
    for images, masks in progress:
        images = images.to(DEVICE, non_blocking=True)
        masks = masks.to(DEVICE, non_blocking=True)
        logits = model(images)
        bce = bce_loss(logits, masks)
        dice = dice_loss(logits, masks)
        boundary = boundary_loss(logits, masks)
        topology = topology_loss(logits, masks)
        running_bce += bce.item()
        running_dice += dice.item()
        running_boundary += boundary.item()
        running_topology += topology.item()
        progress.set_postfix(
            BCE=f"{bce.item():.4f}",
            Dice=f"{dice.item():.4f}",
            Boundary=f"{boundary.item():.4f}",
            Topology=f"{topology.item():.4f}",
        )
    num_batches = len(loader)
    epoch_bce = running_bce / num_batches
    epoch_dice = running_dice / num_batches
    epoch_boundary = running_boundary / num_batches
    epoch_topology = running_topology / num_batches
    return (epoch_bce, epoch_dice, epoch_boundary, epoch_topology)


if __name__ == "__main__":
    print("---Hybrid Mamba-Swin Road Segmentation Training---")
    best_loss = float("inf")
    history = {
        "train_bce": [],
        "train_dice": [],
        "train_boundary": [],
        "train_topology": [],
        "val_bce": [],
        "val_dice": [],
        "val_boundary": [],
        "val_topology": [],
        "learning_rate": [],
    }
    for epoch in range(EPOCHS):
        print()
        print("=" * 70)
        print(f"Epoch [{epoch + 1}/{EPOCHS}]")
        print("=" * 70)
        train_bce, train_dice, train_boundary, train_topology = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            bce_loss=bce_loss,
            dice_loss=dice_loss,
            boundary_loss=boundary_loss,
            topology_loss=topology_loss,
        )
        val_bce, val_dice, val_boundary, val_topology = validate_one_epoch(
            model=model,
            loader=test_loader,
            bce_loss=bce_loss,
            dice_loss=dice_loss,
            boundary_loss=boundary_loss,
            topology_loss=topology_loss,
        )
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]
        history["train_bce"].append(train_bce)
        history["train_dice"].append(train_dice)
        history["train_boundary"].append(train_boundary)
        history["train_topology"].append(train_topology)
        history["val_bce"].append(val_bce)
        history["val_dice"].append(val_dice)
        history["val_boundary"].append(val_boundary)
        history["val_topology"].append(val_topology)
        history["learning_rate"].append(current_lr)
        history_df = pd.DataFrame(
            {
                "Epoch": range(1, len(history["train_bce"]) + 1),
                "Train_BCE": history["train_bce"],
                "Train_Dice": history["train_dice"],
                "Train_Boundary": history["train_boundary"],
                "Train_Topology": history["train_topology"],
                "Valid_BCE": history["val_bce"],
                "Valid_Dice": history["val_dice"],
                "Valid_Boundary": history["val_boundary"],
                "Valid_Topology": history["val_topology"],
                "Learning_Rate": history["learning_rate"],
            }
        )

        history_df.to_csv(HISTORY_CSV_PATH, index=False)
        if val_bce < best_loss:
            best_loss = val_bce
            torch.save(model.state_dict(), MODEL_PATH)
            print("\n✓ Best model updated.")
        print()
        print(f"Train BCE      : {train_bce:.6f}")
        print(f"Train Dice     : {train_dice:.6f}")
        print(f"Train Boundary : {train_boundary:.6f}")
        print(f"Train Topology : {train_topology:.6f}")
        print()
        print(f"Valid BCE      : {val_bce:.6f}")
        print(f"Valid Dice     : {val_dice:.6f}")
        print(f"Valid Boundary : {val_boundary:.6f}")
        print(f"Valid Topology : {val_topology:.6f}")
        print()
        print(f"Learning Rate  : {current_lr:.8f}")

    torch.save(history, HISTORY_PATH)
    print("---Training Completed---")
    print(f"\nBest Model     : {MODEL_PATH}")
    print(f"Training History : {HISTORY_PATH}")
    print(f"Best Validation BCE : {best_loss:.6f}")
