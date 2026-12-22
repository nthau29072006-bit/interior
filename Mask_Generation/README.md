# Mask Generation Module

## 1. Introduction

This module generates placement masks for missing furniture and decorative objects in interior room images.

It creates allowed regions and protected regions based on polygon coordinates provided in a JSON file.

## 2. Project Structure

```text
Mask_Generation/
├── dataset/
│   ├── images/
│   │   └── room.jpg
│   └── missing_items/
│       └── room_missing_items.json
├── masks/
├── src/
│   └── generate_mask.py
├── experiments/
├── requirements.txt
├── .gitignore
└── README.md
```

## 3. Requirements

- Python 3.11
- NumPy
- OpenCV
- Pillow
- Matplotlib

Install dependencies:

```bash
pip install -r requirements.txt
```

## 4. Input

- Room image: `dataset/images/room.jpg`
- Missing items information: `dataset/missing_items/room_missing_items.json`

Each missing item contains:
- `item_name`
- `description`
- `placement`
- `allowed_region`

Coordinates are normalized between 0 and 1.

## 5. Run the Module

From the `Mask_Generation` directory, run:

```bash
python src/generate_mask.py
```

## 6. Output

The module generates:

- Individual mask for each missing item.
- `allowed_mask.png`: combined allowed regions.
- `protected_mask.png`: inverse of allowed regions.
- `placement_overlay.png`: visualization of allowed regions.
- `mask_metadata.json`: image and mask information.

Mask values:
- 255: white / active region.
- 0: black / inactive region.

## 7. Current Limitations

- Regions are currently defined manually using polygon coordinates.
- The module does not automatically detect furniture surfaces.
- The current implementation is a prototype and requires testing on more room images.
- Mask conventions should be checked before integration with the image generation module.
