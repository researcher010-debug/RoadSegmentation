from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    jaccard_score,
    confusion_matrix,
)
from model import HybridRoadSegmentationModel
from losses import BCELoss, DiceLoss

DATA_DIR = Path("Data/processed")
TRAIN_IMAGE_DIR = DATA_DIR / "train" / "image"
TRAIN_MASK_DIR = DATA_DIR / "train" / "label"
TEST_IMAGE_DIR = DATA_DIR / "test" / "image"
TEST_MASK_DIR = DATA_DIR / "test" / "label"
MODEL_PATH = Path("trained_models/best_model.pth")
OUTPUT_DIR = Path("evaluation_results")
IMAGE_SIZE = 256
BATCH_SIZE = 4
NUM_WORKERS = 2
THRESHOLD = 0.5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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
        image_float = image.astype(np.float32)
        image_float /= 255.0
        image_tensor = np.transpose(image_float, (2, 0, 1))
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(
            mask, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_NEAREST
        )
        mask_float = mask.astype(np.float32)
        mask_float /= 255.0
        mask_tensor = np.expand_dims(mask_float, axis=0)
        return (
            torch.from_numpy(image_tensor).float(),
            torch.from_numpy(mask_tensor).float(),
            image,
            mask,
            image_path.name,
        )


train_dataset = RoadDataset(TRAIN_IMAGE_DIR, TRAIN_MASK_DIR)
test_dataset = RoadDataset(TEST_IMAGE_DIR, TEST_MASK_DIR)
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=True,
)
test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=True,
)

print("---Loading Model---")
model = HybridRoadSegmentationModel(pretrained=False, image_size=IMAGE_SIZE).to(DEVICE)

model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))

model.eval()
print("Model Loaded Successfully.")
bce_loss = BCELoss().to(DEVICE)
dice_loss = DiceLoss().to(DEVICE)


def dice_score(prediction, target):
    prediction = prediction.astype(np.float32)
    target = target.astype(np.float32)
    intersection = np.sum(prediction * target)
    return (2.0 * intersection + 1e-6) / (prediction.sum() + target.sum() + 1e-6)


def specificity(prediction, target):
    tn, fp, fn, tp = confusion_matrix(target, prediction, labels=[0, 1]).ravel()
    return tn / (tn + fp + 1e-6)


def pixel_accuracy(prediction, target):
    return np.mean(prediction == target)


@torch.no_grad()
def evaluate_dataset(loader, dataset_name):
    print(f"---Evaluating {dataset_name.upper()} Dataset---")
    dataset_dir = OUTPUT_DIR / dataset_name
    prediction_dir = dataset_dir / "predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    metrics_csv = dataset_dir / "metrics.csv"
    summary_csv = dataset_dir / "summary.csv"
    metric_rows = []
    running_bce = 0.0
    running_dice = 0.0
    progress = tqdm(loader, desc=f"{dataset_name}", leave=False)
    for images, masks, original_images, original_masks, filenames in progress:
        images = images.to(DEVICE, non_blocking=True)
        masks = masks.to(DEVICE, non_blocking=True)
        logits = model(images)
        probabilities = torch.sigmoid(logits)
        predictions = (probabilities >= THRESHOLD).float()
        bce = bce_loss(logits, masks)
        dice = dice_loss(logits, masks)
        running_bce += bce.item()
        running_dice += dice.item()
        for i in range(images.size(0)):
            filename = filenames[i]
            gt = original_masks[i].numpy()
            prediction = predictions[i, 0].cpu().numpy()
            prediction_uint8 = (prediction * 255).astype(np.uint8)
            groundtruth_uint8 = gt.astype(np.uint8)
            cv2.imwrite(str(prediction_dir / filename), prediction_uint8)
            gt_flat = (groundtruth_uint8 > 127).astype(np.uint8).flatten()
            pred_flat = (prediction_uint8 > 127).astype(np.uint8).flatten()
            tn, fp, fn, tp = confusion_matrix(gt_flat, pred_flat, labels=[0, 1]).ravel()
            correct_bg = (tn / (tn + fp + 1e-6)) * 100
            bg_to_road = (fp / (tn + fp + 1e-6)) * 100
            correct_road = (tp / (tp + fn + 1e-6)) * 100
            road_to_bg = (fn / (tp + fn + 1e-6)) * 100
            pixel_acc = pixel_accuracy(pred_flat, gt_flat)
            precision = precision_score(gt_flat, pred_flat, zero_division=0)
            recall = recall_score(gt_flat, pred_flat, zero_division=0)
            f1 = f1_score(gt_flat, pred_flat, zero_division=0)
            iou = jaccard_score(gt_flat, pred_flat, zero_division=0)
            dice_value = dice_score(pred_flat, gt_flat)
            spec = specificity(pred_flat, gt_flat)
            metric_rows.append(
                {
                    "Image": filename,
                    "Correct BG %": correct_bg,
                    "BG → Road %": bg_to_road,
                    "Correct Road %": correct_road,
                    "Road → BG %": road_to_bg,
                    "Pixel Accuracy": pixel_acc,
                    "Precision": precision,
                    "Recall": recall,
                    "Specificity": spec,
                    "F1 Score": f1,
                    "IoU": iou,
                    "Dice Score": dice_value,
                }
            )

    metric_df = pd.DataFrame(metric_rows)
    metric_df.to_csv(metrics_csv, index=False)
    average_bce = running_bce / len(loader)
    average_dice = running_dice / len(loader)
    return (metric_df, average_bce, average_dice, summary_csv)


def save_summary(
    metric_df,
    average_bce,
    average_dice,
    summary_path,
    dataset_name,
):
    summary = pd.DataFrame(
        {
            "Dataset": [dataset_name],
            "Images": [len(metric_df)],
            "BCE Loss": [average_bce],
            "Dice Loss": [average_dice],
            "Correct BG": [metric_df["Correct BG %"].mean()],
            "Background To Road": [metric_df["BG → Road %"].mean()],
            "Correct Road": [metric_df["Correct Road %"].mean()],
            "Road To Background": [metric_df["Road → BG %"].mean()],
            "Pixel Accuracy": [metric_df["Pixel Accuracy"].mean()],
            "Precision": [metric_df["Precision"].mean()],
            "Recall": [metric_df["Recall"].mean()],
            "Specificity": [metric_df["Specificity"].mean()],
            "F1 Score": [metric_df["F1 Score"].mean()],
            "IoU": [metric_df["IoU"].mean()],
            "Dice Score": [metric_df["Dice Score"].mean()],
        }
    )
    summary.to_csv(summary_path, index=False)


if __name__ == "__main__":
    print("Hybrid Mamba-Swin Road Segmentation Evaluation")
    (train_metric_df, train_bce, train_dice, train_summary_csv) = evaluate_dataset(
        loader=train_loader, dataset_name="train"
    )
    save_summary(
        metric_df=train_metric_df,
        average_bce=train_bce,
        average_dice=train_dice,
        summary_path=train_summary_csv,
        dataset_name="train",
    )
    (
        test_metric_df,
        test_bce,
        test_dice,
        test_summary_csv,
    ) = evaluate_dataset(loader=test_loader, dataset_name="test")
    save_summary(
        metric_df=test_metric_df,
        average_bce=test_bce,
        average_dice=test_dice,
        summary_path=test_summary_csv,
        dataset_name="test",
    )
    print()
    print("Evaluation Completed Successfully")
    print()
    print("Results saved in:")
    print(f"  {OUTPUT_DIR}")
    print()
    print("Folder Structure")
    print("-" * 70)
    print("evaluation_results/")
    print("│")
    print("├── train/")
    print("│   ├── predictions/")
    print("│   ├── metrics.csv")
    print("│   └── summary.txt")
    print("│")
    print("└── test/")
    print("    ├── predictions/")
    print("    ├── metrics.csv")
    print("    └── summary.txt")
    print()
    print("=" * 70)
