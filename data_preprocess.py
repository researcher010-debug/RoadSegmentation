from pathlib import Path
import cv2
import numpy as np

INPUT_DIR = Path("Data/data")
OUTPUT_DIR = Path("Data/processed")
IMAGE_SIZE = 512

KERNEL = np.ones((3, 3), np.uint8)

for split in ["train", "test"]:
    for folder in ["image", "label"]:
        (OUTPUT_DIR / split / folder).mkdir(parents=True, exist_ok=True)


def preprocess_image(image):
    image = cv2.medianBlur(image, 3)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    lab = cv2.merge((l, a, b))
    image = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)
    return image


def preprocess_mask(mask):
    mask = cv2.resize(mask, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_NEAREST)
    _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, KERNEL)
    return mask


for split in ["train", "test"]:
    image_dir = INPUT_DIR / split / "image"
    label_dir = INPUT_DIR / split / "label"
    out_image = OUTPUT_DIR / split / "image"
    out_label = OUTPUT_DIR / split / "label"
    image_files = sorted(image_dir.glob("*"))
    print(f"\nProcessing {split.upper()}")
    for image_path in image_files:
        name = image_path.name
        label_path = label_dir / name
        if not label_path.exists():
            print(f"Missing label : {name}")
            continue
        image = cv2.imread(str(image_path))
        label = cv2.imread(str(label_path), cv2.IMREAD_GRAYSCALE)
        image = preprocess_image(image)
        label = preprocess_mask(label)
        cv2.imwrite(str(out_image / name), image)
        cv2.imwrite(str(out_label / name), label)

print("\n===================================")
print("Preprocessing Completed Successfully")
print("===================================")
