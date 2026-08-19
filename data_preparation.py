import random
import shutil
from pathlib import Path
import re

SOURCE_DIR = Path("Data/source")
OUTPUT_DIR = Path("Data/data")
TRAIN_RATIO = 0.70
RANDOM_SEED = 42


def get_number(filename):
    """
    Extracts the last number from a filename.

    example_12.bmp  -> 12
    lab_12.bmp      -> 12
    center_12.bmp   -> 12
    """
    match = re.search(r"(\d+)$", Path(filename).stem)
    if match:
        return match.group(1)
    return None


random.seed(RANDOM_SEED)

for split in ["train", "test"]:
    for folder in ["image", "label"]:
        (OUTPUT_DIR / split / folder).mkdir(parents=True, exist_ok=True)

samples = []

for dataset in ["Train", "Validation", "Test"]:
    image_dir = SOURCE_DIR / dataset / "image"
    label_dir = SOURCE_DIR / dataset / "label"
    for image_path in sorted(image_dir.iterdir()):
        if not image_path.is_file():
            continue
        image_number = get_number(image_path.name)
        label = None
        for f in label_dir.iterdir():
            if get_number(f.name) == image_number:
                label = f
                break
        if label is None:
            print("Skipping (missing files)")
            continue
        samples.append((image_path, label))

print(f"\nTotal samples found : {len(samples)}")

random.shuffle(samples)

train_count = int(len(samples) * TRAIN_RATIO)
train_samples = samples[:train_count]
test_samples = samples[train_count:]

print(f"Training samples : {len(train_samples)}")
print(f"Testing samples  : {len(test_samples)}")


def copy_samples(sample_list, split):
    for image_path, label_path in sample_list:
        image_number = get_number(image_path.name)
        if image_number is None:
            print(f"Skipping {image_path.name} (No numeric ID)")
            continue
        extension = image_path.suffix
        save_name = f"{int(image_number):05d}{extension}"
        shutil.copy2(image_path, OUTPUT_DIR / split / "image" / save_name)
        shutil.copy2(label_path, OUTPUT_DIR / split / "label" / save_name)


copy_samples(train_samples, "train")
copy_samples(test_samples, "test")

print("\nDataset successfully created!")
print("\nOutput structure:")
print(OUTPUT_DIR)
