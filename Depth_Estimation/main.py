from __future__ import annotations
from pathlib import Path
import argparse
import json
import time

import numpy as np
import torch
from PIL import Image
from transformers import pipeline

# 1. Duong dan project
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT_DIR = BASE_DIR / "dataset" / "test_images"
DEFAULT_OUTPUT_DIR = BASE_DIR / "results"

# 2. Cau hinh mo hinh
MODEL_NAME = "depth-anything/Depth-Anything-V2-Small-hf"
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")


def get_device() -> int | str:
    if torch.cuda.is_available():
        return 0
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return -1


def collect_inputs(
    input_dir: Path,
    input_image: Path | None = None,
    cleaned_manifest: Path | None = None,
) -> list[tuple[Path, dict]]:
    """Tra ve danh sach (duong_dan_anh, metadata_nguon)."""
    if input_image is not None:
        if not input_image.is_file():
            raise FileNotFoundError(f"Khong tim thay anh dau vao: {input_image}")
        return [(input_image, {"input_source": "cleaned_single"})]

    if cleaned_manifest is not None:
        with open(cleaned_manifest, "r", encoding="utf-8") as file:
            data = json.load(file)
        entries = data if isinstance(data, list) else [data]
        items: list[tuple[Path, dict]] = []
        for entry in entries:
            cleaned_str = entry.get("cleaned_path")
            if not cleaned_str:
                continue
            cleaned_path = Path(cleaned_str)
            if not cleaned_path.is_absolute():
                cleaned_path = (cleaned_manifest.parent / cleaned_path).resolve()
            if not cleaned_path.is_file():
                print(f"CANH BAO: Bo qua vi thieu cleaned_path: {cleaned_path}")
                continue
            items.append((
                cleaned_path,
                {
                    "input_source": "cleaned_manifest",
                    "original_image": entry.get("anh"),
                    "mask_path": entry.get("mask_path"),
                    "mask_sources": entry.get("mask_sources", {}),
                    "removed_items": entry.get("removed_items", []),
                    "preserved_items": entry.get("preserved_items", []),
                },
            ))
        return items

    if not input_dir.is_dir():
        raise FileNotFoundError(f"Khong tim thay thu muc anh: {input_dir}")

    files = sorted(
        f for f in input_dir.iterdir()
        if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
    )
    return [(f, {"input_source": "dataset_default"}) for f in files]


def _rel_or_abs(path: Path, base_dir: Path) -> str:
    try:
        return str(path.resolve().relative_to(base_dir.resolve()))
    except ValueError:
        return str(path.resolve())


def run_depth_estimation(
    input_dir: Path = DEFAULT_INPUT_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    input_image: Path | None = None,
    cleaned_manifest: Path | None = None,
    source_meta: dict | None = None,
) -> list[dict]:
    output_dir.mkdir(parents=True, exist_ok=True)

    items = collect_inputs(
        input_dir=input_dir,
        input_image=input_image,
        cleaned_manifest=cleaned_manifest,
    )
    if not items:
        raise SystemExit("Khong tim thay anh dau vao!")

    print("Dang tai Depth Anything V2 Small...")
    depth_model = pipeline(
        task="depth-estimation",
        model=MODEL_NAME,
        device=get_device(),
    )
    print("Tai mo hinh thanh cong!")
    print(f"Tim thay {len(items)} anh.")

    summaries: list[dict] = []

    for index, (image_path, extra_meta) in enumerate(items, start=1):
        try:
            print(f"\n[{index}/{len(items)}] Dang xu ly: {image_path.name}")
            start_time = time.time()

            image = Image.open(image_path).convert("RGB")
            result = depth_model(image)

            predicted = result["predicted_depth"]
            if hasattr(predicted, "squeeze"):
                depth_array = predicted.squeeze().cpu().numpy().astype(np.float32)
            else:
                depth_array = np.asarray(predicted, dtype=np.float32).squeeze()

            processing_time = time.time() - start_time

            image_id = image_path.stem
            depth_path = output_dir / f"{image_id}_depth.npy"
            np.save(depth_path, depth_array)

            depth_min = float(depth_array.min())
            depth_max = float(depth_array.max())
            if depth_max > depth_min:
                depth_normalized = (
                    (depth_array - depth_min) / (depth_max - depth_min) * 255
                ).astype(np.uint8)
            else:
                depth_normalized = np.zeros(depth_array.shape, dtype=np.uint8)

            visual_path = output_dir / f"{image_id}_depth.png"
            Image.fromarray(depth_normalized).save(visual_path)

            merged_source = {**extra_meta, **(source_meta or {})}
            metadata = {
                "image_id": image_id,
                "input_image": _rel_or_abs(image_path, BASE_DIR),
                "model": MODEL_NAME,
                "depth_type": "relative",
                "width": image.width,
                "height": image.height,
                "depth_map_shape": list(depth_array.shape),
                "depth_map_path": _rel_or_abs(depth_path, BASE_DIR),
                "depth_visual_path": _rel_or_abs(visual_path, BASE_DIR),
                "depth_min": depth_min,
                "depth_max": depth_max,
                "processing_time_seconds": round(processing_time, 3),
                "status": "success",
                "pipeline_source": merged_source,
            }

            json_path = output_dir / f"{image_id}_metadata.json"
            with open(json_path, "w", encoding="utf-8") as file:
                json.dump(metadata, file, indent=4, ensure_ascii=False)

            summaries.append(metadata)
            print("Da luu:", visual_path.name)
            print("Thoi gian xu ly:", round(processing_time, 3), "giay")

        except Exception as error:
            print(f"LOI khi xu ly {image_path.name}: {error}")

    print("\nHOAN THANH DEPTH ESTIMATION!")
    return summaries


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chay Depth Estimation cho dataset hoac anh cleaned.")
    parser.add_argument("--input-image", type=Path, default=None, help="Duong dan 1 anh *_cleaned.png")
    parser.add_argument("--cleaned-manifest", type=Path, default=None, help="File JSON/report chua cleaned_path")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR, help="Thu muc anh mac dinh")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Thu muc luu ket qua")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_depth_estimation(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        input_image=args.input_image,
        cleaned_manifest=args.cleaned_manifest,
    )
