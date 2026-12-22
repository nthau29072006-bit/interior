import json
import re
from pathlib import Path

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent

IMAGE_PATH = BASE_DIR / "dataset" / "images" / "room.jpg"
JSON_PATH = BASE_DIR / "dataset" / "missing_items" / "room_missing_items.json"
OUTPUT_DIR = BASE_DIR / "masks"
DEPTH_PATH = BASE_DIR.parent / "Depth_Estimation" / "results" / "pexels-dada-_design-240566386-12277952_depth.npy"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    with open(JSON_PATH, "r", encoding="utf-8") as file:
        data = json.load(file)

    if not data.get("missing_items"):
        raise ValueError("No missing items found.")

    return data


def create_polygon_mask(region, height, width):
    if not isinstance(region, list) or len(region) < 3:
        raise ValueError("Invalid allowed_region.")

    for point in region:
        if len(point) != 2:
            raise ValueError("Each point must contain x and y.")

        x, y = map(float, point)

        if not (0 <= x <= 1 and 0 <= y <= 1):
            raise ValueError("Coordinates must be between 0 and 1.")

    points = np.array([
        [
            round(float(x) * (width - 1)),
            round(float(y) * (height - 1))
        ]
        for x, y in region
    ], dtype=np.int32)

    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [points], 255)

    return mask



def main():
    data = load_data()

    image = cv2.imread(str(IMAGE_PATH))

    if image is None:
        raise FileNotFoundError(f"Cannot read image: {IMAGE_PATH}")

    height, width = image.shape[:2]
        # Load and validate depth map
    if not DEPTH_PATH.is_file():
        raise FileNotFoundError(f"Cannot find depth map: {DEPTH_PATH}")

    depth_map = np.load(DEPTH_PATH)

    if depth_map.shape != (height, width):
        raise ValueError(
            f"Depth map size {depth_map.shape} does not match "
            f"image size {(height, width)}"
        )

    print("Depth Map loaded successfully!")
    print(f"Depth Map shape: {depth_map.shape}")

    combined_mask = np.zeros((height, width), dtype=np.uint8)

    for index, item in enumerate(data["missing_items"], start=1):
        item_name = item.get("item_name", f"item_{index}")

        safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", item_name)

        item_mask = create_polygon_mask(
            item.get("allowed_region"),
            height,
            width
        )

        mask_filename = f"{safe_name}.png"
        mask_path = OUTPUT_DIR / mask_filename

        cv2.imwrite(str(mask_path), item_mask)

        item["mask_path"] = f"masks/{mask_filename}"

        combined_mask = cv2.bitwise_or(
            combined_mask,
            item_mask
        )

    protected_mask = cv2.bitwise_not(combined_mask)

    overlay = image.copy()
    green = np.zeros_like(image)
    green[:] = (0, 255, 0)

    blended = cv2.addWeighted(image, 0.5, green, 0.5, 0)
    overlay[combined_mask == 255] = blended[combined_mask == 255]

    cv2.imwrite(str(OUTPUT_DIR / "allowed_mask.png"), combined_mask)
    cv2.imwrite(str(OUTPUT_DIR / "protected_mask.png"), protected_mask)
    cv2.imwrite(str(OUTPUT_DIR / "placement_overlay.png"), overlay)

    with open(JSON_PATH, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=4)

    metadata = {
        "image_id": data.get("image_id"),
        "image_width": width,
        "image_height": height,
        "mask_format": "grayscale_png",
        "allowed_value": 255,
        "protected_value": 255,
        "missing_items": data["missing_items"],
        "combined_mask": "masks/allowed_mask.png",
        "protected_mask": "masks/protected_mask.png"
    }

    with open(OUTPUT_DIR / "mask_metadata.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=4)

    print("=" * 45)
    print("MASK GENERATION COMPLETED!")
    print(f"Image ID: {data.get('image_id')}")
    print(f"Missing items: {len(data['missing_items'])}")
    print(f"Image size: {width}x{height}")
    print("Individual masks and metadata saved.")
    print("=" * 45)


if __name__ == "__main__":
    main()
