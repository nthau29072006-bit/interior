from __future__ import annotations

import os
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "300"
os.environ["HF_HUB_ETAG_TIMEOUT"] = "60"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import gc
import io
import json
import re
import warnings
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

_LAMA_MODEL = None

SYNONYM_MAP = {
    "giường": "bed",
    "giuong": "bed",
    "giường ngủ": "bed",
    "chiếc giường": "bed",
    "cái giường": "bed",
    "bàn": "table",
    "ban": "table",
    "bàn đảo": "table",
    "bàn ăn": "table",
    "bàn trà": "table",
    "bàn làm việc": "table",
    "ghế": "chair#stool",
    "ghe": "chair#stool",
    "ghế đôn": "chair#stool",
    "ghế bar": "chair#stool",
    "sofa": "sofa",
    "ghế sofa": "sofa",
    "tủ": "cabinet#shelf",
    "kệ": "cabinet#shelf",
    "tủ đầu giường": "cabinet#shelf",
    "đèn": "lamp",
    "đèn ngủ": "lamp",
    "rèm": "curtain",
    "cây": "plant",
    "cửa": "door",
    "đồ trang trí": "decoration",
}


def cleanup_memory(unload_pipe: bool = False) -> None:
    """Giải phóng RAM và VRAM GPU sau mỗi lần xử lý ảnh."""
    global _LAMA_MODEL
    import torch

    if unload_pipe and _LAMA_MODEL is not None:
        del _LAMA_MODEL
        _LAMA_MODEL = None

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()


def _get_lama_model():
    global _LAMA_MODEL
    if _LAMA_MODEL is None:
        from simple_lama_inpainting import SimpleLama
        _LAMA_MODEL = SimpleLama()
    return _LAMA_MODEL


def _build_directional_mask(
    raw_mask: np.ndarray,
    preserve_mask: np.ndarray,
    side_dilate_px: int = 3,
    bottom_shadow_px: int = 8,
) -> np.ndarray:
    """
    Tạo mask giãn nở có định hướng để KHÔNG làm biến dạng đồ vật xung quanh:
    - Hai bên và phía trên (hay tiếp xúc mặt bàn ăn, bàn đảo, tủ): chỉ giãn siêu mảnh (3px).
    - Phía dưới đáy (tiếp xúc sàn nhà chứa bóng đổ): giãn hướng xuống (8px) để xóa sạch bóng.
    - Khoét bỏ toàn bộ vùng preserve_mask.
    """
    work_mask = np.where(raw_mask > 127, 255, 0).astype(np.uint8)
    if not np.any(work_mask > 0):
        return work_mask

    # 1. Giãn siêu mảnh đều các phía để ôm khít viền vật thể, tránh lẹm sang mặt bàn kề bên
    if side_dilate_px > 0:
        k_side = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (side_dilate_px * 2 + 1, side_dilate_px * 2 + 1)
        )
        work_mask = cv2.dilate(work_mask, k_side, iterations=1)

    # 2. Chỉ giãn hướng xuống dưới đáy để xóa bóng đổ trên sàn mà không phình sang ngang
    if bottom_shadow_px > 0:
        k_down = np.zeros((bottom_shadow_px * 2 + 1, 3), dtype=np.uint8)
        k_down[bottom_shadow_px:, 1] = 1
        work_mask = cv2.dilate(work_mask, k_down, iterations=1)

    # 3. Khóa cứng bảo vệ các vật thể đã nhận diện xung quanh
    if np.any(preserve_mask > 0):
        safe_preserve = cv2.dilate(
            preserve_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        )
        work_mask = cv2.bitwise_and(work_mask, cv2.bitwise_not(safe_preserve))

    return np.where(work_mask > 127, 255, 0).astype(np.uint8)


def _gemini_api_context_erase(
    image_bgr: np.ndarray,
    work_mask: np.ndarray,
    removed_items: list[str],
    model_id: str = "gemini-3.1-flash-image",
) -> np.ndarray:
    """Gọi Google Gemini Image API để xóa vật thể theo mask sắc nét, giữ nguyên đồ xung quanh."""
    from google import genai
    from google.genai import types

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Chưa thiết lập biến môi trường GEMINI_API_KEY")

    orig_h, orig_w = image_bgr.shape[:2]
    orig_pil = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    mask_pil = Image.fromarray(work_mask, mode="L")

    items_desc = ", ".join(removed_items) if removed_items else "marked furniture"
    prompt = (
        f"Edit the first image using the second image as a strict binary mask (white = remove, black = keep 100% untouched). "
        f"Erase the {items_desc} inside the white region and seamlessly reconstruct the background directly behind them "
        f"(such as the kitchen island base, dining table edge, wall paneling, rug, or floor tiles). "
        f"Do NOT distort, warp, or alter any surrounding furniture outside the white mask, and do NOT add new objects."
    )

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model_id,
        contents=[orig_pil, mask_pil, prompt],
        config=types.GenerateContentConfig(
            response_modalities=["IMAGE"],
            temperature=0.15,
        ),
    )

    edited_pil = None
    for part in response.candidates[0].content.parts:
        if part.inline_data is not None:
            edited_pil = Image.open(io.BytesIO(part.inline_data.data)).convert("RGB")
            break

    if edited_pil is None:
        raise RuntimeError("Gemini API không trả về dữ liệu hình ảnh.")

    result_bgr = cv2.cvtColor(np.asarray(edited_pil), cv2.COLOR_RGB2BGR)
    result_bgr = cv2.resize(result_bgr, (orig_w, orig_h), interpolation=cv2.INTER_LANCZOS4)

    # Hòa trộn biên siêu hẹp (3x3) để khóa cứng 100% pixel đồ vật xung quanh
    soft_mask = cv2.GaussianBlur(work_mask, (3, 3), 0).astype(np.float32) / 255.0
    core_mask = (work_mask > 127).astype(np.float32)
    alpha = np.maximum(soft_mask, core_mask)[..., None]

    blended = result_bgr.astype(np.float32) * alpha + image_bgr.astype(np.float32) * (1.0 - alpha)
    return np.clip(blended, 0, 255).astype(np.uint8)


def _lama_inpaint_roi_preserving(
    image_bgr: np.ndarray,
    work_mask: np.ndarray,
) -> np.ndarray:
    """
    Chạy SimpleLaMa theo từng vùng cắt cục bộ (ROI Crop) ở độ phân giải gốc 100%:
    - Không bị thu nhỏ toàn ảnh panorama gây mờ/méo cạnh bàn ăn và bàn đảo.
    - Biên hòa trộn hẹp (3x3) giữ nguyên sắc nét mọi đồ vật sát cạnh vùng xóa.
    """
    orig_h, orig_w = image_bgr.shape[:2]
    result_full = image_bgr.copy()
    lama = _get_lama_model()

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        (work_mask > 127).astype(np.uint8), connectivity=8
    )

    for lbl in range(1, num_labels):
        x, y, bw, bh, area = stats[lbl]
        if area < 15:
            continue

        # Mở rộng ngữ cảnh vừa đủ để LaMa nhìn thấy kết cấu bàn/sàn xung quanh mà không giảm độ nét
        pad_x = max(48, int(bw * 0.45))
        pad_y = max(48, int(bh * 0.45))
        cx1 = max(0, x - pad_x)
        cy1 = max(0, y - pad_y)
        cx2 = min(orig_w, x + bw + pad_x)
        cy2 = min(orig_h, y + bh + pad_y)

        crop_bgr = result_full[cy1:cy2, cx1:cx2]
        crop_mask = ((labels[cy1:cy2, cx1:cx2] == lbl).astype(np.uint8)) * 255
        ch, cw = crop_bgr.shape[:2]

        img_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        res_pil = lama(Image.fromarray(img_rgb), Image.fromarray(crop_mask))
        inpainted_crop = cv2.cvtColor(np.asarray(res_pil), cv2.COLOR_RGB2BGR)
        inpainted_crop = cv2.resize(inpainted_crop, (cw, ch), interpolation=cv2.INTER_LANCZOS4)

        # Khóa cứng pixel ngoài mask với biên chuyển tiếp hẹp (3x3) chống biến dạng vật kề bên
        soft_mask = cv2.GaussianBlur(crop_mask, (3, 3), 0).astype(np.float32) / 255.0
        core_mask = (crop_mask > 127).astype(np.float32)
        alpha = np.maximum(soft_mask, core_mask)[..., None]

        blended_crop = (
            inpainted_crop.astype(np.float32) * alpha
            + crop_bgr.astype(np.float32) * (1.0 - alpha)
        )
        result_full[cy1:cy2, cx1:cx2] = np.clip(blended_crop, 0, 255).astype(np.uint8)

    return result_full


def _fix_inverted_mask(mask_gray: np.ndarray) -> np.ndarray:
    """Tự động phát hiện nếu mask bị đảo ngược (nền trắng 255, vật thể đen 0) và lật lại."""
    h, w = mask_gray.shape[:2]
    corners = [
        mask_gray[0:10, 0:10],
        mask_gray[0:10, max(0, w - 10):w],
        mask_gray[max(0, h - 10):h, 0:10],
        mask_gray[max(0, h - 10):h, max(0, w - 10):w],
    ]
    white_corners = sum(1 for c in corners if np.mean(c) > 127)
    white_ratio = float(np.mean(mask_gray > 127))

    if white_corners >= 3 and white_ratio > 0.55:
        return 255 - mask_gray
    return mask_gray


def _fill_internal_holes(mask: np.ndarray) -> np.ndarray:
    """Lấp đầy các lỗ hổng nằm kín bên trong vùng mask."""
    h, w = mask.shape[:2]
    flood = mask.copy()
    ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    for seed in [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)]:
        if flood[seed[1], seed[0]] == 0:
            cv2.floodFill(flood, ff_mask, seed, 128)
    holes = (flood == 0).astype(np.uint8) * 255
    return cv2.bitwise_or(mask, holes)


def _norm_key(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _to_target_set(items: list[str] | set[str] | tuple[str, ...] | None) -> set[str]:
    if not items:
        return set()
    result = set()
    for x in items:
        key = _norm_key(str(x))
        if not key:
            continue
        result.add(key)
        if key in SYNONYM_MAP:
            result.add(SYNONYM_MAP[key])
    return result


def bbox_to_mask(bbox: list[float], height: int, width: int) -> np.ndarray:
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    x1 = max(0, min(width - 1, x1))
    y1 = max(0, min(height - 1, y1))
    x2 = max(0, min(width, x2))
    y2 = max(0, min(height, y2))

    mask = np.zeros((height, width), dtype=np.uint8)
    if x2 > x1 and y2 > y1:
        mask[y1:y2, x1:x2] = 255
    return mask


def _resolve_mask_file(
    mask_rel: str | None,
    mask_base_dir: Path | None,
    image_path: Path,
    out_dir: Path,
) -> Path | None:
    if not mask_rel:
        return None
    cand = Path(mask_rel)
    if cand.is_absolute():
        return cand if cand.is_file() else None

    search_roots = [
        p for p in (mask_base_dir, out_dir.parent, out_dir, image_path.parent, Path(__file__).resolve().parent)
        if p is not None
    ]
    for root in search_roots:
        resolved = root / cand
        if resolved.is_file():
            return resolved
    return None


def remove_objects_from_entry(
    image_path: Path,
    entry: dict,
    out_dir: Path,
    mode: str = "partial_edit",
    remove: list[str] | None = None,
    replace: list[str] | None = None,
    preserve: list[str] | None = None,
    actions: dict | None = None,
    include_replace_in_removal: bool = False,
    dilate_px: int = 3,
    bottom_shadow_px: int = 8,
    auto_preserve_others: bool = True,
    model_id: str = "gemini-3.1-flash-image",
    steps: int = 20,
    guidance_scale: float = 7.0,
    seed: int = 42,
    masks_by_name: dict[str, np.ndarray] | None = None,
    mask_base_dir: Path | None = None,
) -> dict:
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Không đọc được ảnh gốc: {image_path}")

    height, width = img.shape[:2]

    if actions:
        mode = actions.get("mode", mode)
        remove = actions.get("remove", actions.get("delete", remove))
        replace = actions.get("replace", replace)
        preserve = actions.get("preserve", preserve)

    all_keywords = {"all", "tat ca", "tất cả", "toàn bộ", "toan bo"}
    if (remove and not (_to_target_set(remove) & all_keywords)) or replace or preserve:
        mode = "partial_edit"

    remove_targets = _to_target_set(remove)
    replace_targets = _to_target_set(replace)
    preserve_targets = _to_target_set(preserve)
    masks_by_name = masks_by_name or {}

    removal_mask = np.zeros((height, width), dtype=np.uint8)
    preserve_mask = np.zeros((height, width), dtype=np.uint8)
    removed_items: list[str] = []
    preserved_items: list[str] = []
    mask_sources: dict[str, str] = {}
    other_objects: list[tuple[str, str, np.ndarray, str]] = []

    for obj in entry.get("danh_sach", []):
        ten = str(obj.get("ten", ""))
        loai = str(obj.get("loai", ""))
        ten_k = _norm_key(ten)
        loai_k = _norm_key(loai)

        mask_file = _resolve_mask_file(obj.get("mask_path"), mask_base_dir, image_path, out_dir)

        if ten in masks_by_name:
            raw_m = _fix_inverted_mask(masks_by_name[ten].astype(np.uint8))
            obj_mask = cv2.resize(raw_m, (width, height), interpolation=cv2.INTER_NEAREST)
            obj_mask = np.where(obj_mask > 127, 255, 0).astype(np.uint8)
            mask_sources[ten] = "memory"
        elif mask_file is not None:
            loaded = cv2.imread(str(mask_file), cv2.IMREAD_GRAYSCALE)
            if loaded is None:
                obj_mask = bbox_to_mask(obj["bbox"], height, width)
                mask_sources[ten] = "bbox_fallback"
            else:
                loaded = _fix_inverted_mask(loaded)
                obj_mask = cv2.resize(loaded, (width, height), interpolation=cv2.INTER_NEAREST)
                obj_mask = np.where(obj_mask > 127, 255, 0).astype(np.uint8)
                mask_sources[ten] = str(mask_file)
        else:
            obj_mask = bbox_to_mask(obj["bbox"], height, width)
            mask_sources[ten] = "bbox_fallback"

        is_removed = mode == "full_redesign" or (
            ten_k in remove_targets or loai_k in remove_targets
        )
        if not is_removed and include_replace_in_removal and mode != "full_redesign":
            is_removed = ten_k in replace_targets or loai_k in replace_targets

        if is_removed:
            if mask_sources[ten] == "bbox_fallback":
                warnings.warn(
                    f"CẢNH BÁO: '{ten}' đang dùng bbox hình chữ nhật thay vì segmentation mask.",
                    UserWarning,
                )
            close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            obj_mask = cv2.morphologyEx(obj_mask, cv2.MORPH_CLOSE, close_kernel)
            removal_mask = cv2.bitwise_or(removal_mask, obj_mask)
            removed_items.append(ten)
        else:
            other_objects.append((ten, loai, obj_mask, mask_sources[ten]))

    if np.any(removal_mask > 0):
        removal_mask = _fill_internal_holes(removal_mask)

    removal_dilated_check = cv2.dilate(
        removal_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    )
    for ten, loai, obj_mask, src in other_objects:
        ten_k = _norm_key(ten)
        loai_k = _norm_key(loai)
        is_explicit_preserve = (
            mode != "full_redesign"
            and (ten_k in preserve_targets or loai_k in preserve_targets)
        )

        obj_area = np.count_nonzero(obj_mask)
        overlap_area = np.count_nonzero(cv2.bitwise_and(obj_mask, removal_dilated_check))
        overlap_ratio = (overlap_area / obj_area) if obj_area > 0 else 0.0

        if not is_explicit_preserve and overlap_ratio > 0.85 and src != "bbox_fallback":
            removal_mask = cv2.bitwise_or(removal_mask, obj_mask)
            removed_items.append(f"{ten} (auto-attached)")
            continue

        if is_explicit_preserve or (
            auto_preserve_others and mode != "full_redesign" and src != "bbox_fallback"
        ):
            preserve_mask = cv2.bitwise_or(preserve_mask, obj_mask)
            preserved_items.append(ten)

    inpaint_method = "none"
    preserve_arg = preserve_mask if mode != "full_redesign" else np.zeros_like(preserve_mask)
    work_mask = _build_directional_mask(
        raw_mask=removal_mask,
        preserve_mask=preserve_arg,
        side_dilate_px=dilate_px,
        bottom_shadow_px=bottom_shadow_px,
    )

    if np.any(work_mask > 0):
        if os.environ.get("GEMINI_API_KEY"):
            try:
                cleaned = _gemini_api_context_erase(
                    image_bgr=img,
                    work_mask=work_mask,
                    removed_items=removed_items,
                    model_id=model_id,
                )
                inpaint_method = f"Gemini API ({model_id})"
            except Exception as api_err:
                warnings.warn(f"Lỗi gọi Gemini API ({api_err}), chuyển sang SimpleLaMa ROI.")
                cleaned = _lama_inpaint_roi_preserving(image_bgr=img, work_mask=work_mask)
                inpaint_method = "SimpleLaMa (ROI Edge-Preserving Fallback)"
        else:
            cleaned = _lama_inpaint_roi_preserving(image_bgr=img, work_mask=work_mask)
            inpaint_method = "SimpleLaMa (ROI Edge-Preserving)"
    else:
        cleaned = img.copy()

    stem = image_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    mask_path = out_dir / f"{stem}_mask.png"
    cleaned_path = out_dir / f"{stem}_cleaned.png"

    cv2.imwrite(str(mask_path), work_mask)
    cv2.imwrite(str(cleaned_path), cleaned)
    cleanup_memory(unload_pipe=False)

    return {
        "anh": image_path.name,
        "phong": entry.get("phong", ""),
        "mode": mode,
        "removed_items": removed_items,
        "preserved_items": preserved_items,
        "mask_sources": mask_sources,
        "inpaint_method": inpaint_method,
        "mask_path": str(mask_path),
        "cleaned_path": str(cleaned_path),
    }


def _find_entry(ket_qua: list[dict], image_name: str) -> dict:
    for item in ket_qua:
        if item.get("anh") == image_name:
            return item
    raise KeyError(f"Không tìm thấy '{image_name}' trong ket_qua.json")


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent
    json_path = base_dir / "ket_qua_test" / "ket_qua.json"
    out_dir = base_dir / "ket_qua_test" / "pre_depth"

    with open(json_path, "r", encoding="utf-8") as f:
        ket_qua = json.load(f)

    image_path = None
    entry = None
    for item in ket_qua:
        cand = base_dir / "anh_test" / item.get("anh", "")
        if cand.is_file():
            image_path = cand
            entry = item
            break

    if image_path is None or entry is None:
        raise FileNotFoundError(f"Không tìm thấy ảnh hợp lệ nào trong {base_dir / 'anh_test'}")

    compiled_actions = {
        "mode": "partial_edit",
        "remove": ["Table"],
        "replace": [],
        "preserve": ["Chair#Stool"],
    }

    report = remove_objects_from_entry(
        image_path=image_path,
        entry=entry,
        out_dir=out_dir,
        actions=compiled_actions,
        dilate_px=3,
        bottom_shadow_px=8,
        auto_preserve_others=True,
        mask_base_dir=json_path.parent,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
