"""3D-guided multi-view placement and inpainting for InteriorAI generation."""
from __future__ import annotations

import gc
import hashlib
import json
import math
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-inpainting"
_PIPE = None
_CLEANUP_PIPE = None

_MODULE_DIR = Path(__file__).resolve().parent
_AI_SERVICE_DIR = _MODULE_DIR.parents[1]
_ROOT_DIR = _AI_SERVICE_DIR.parent
_TRIPOSR_PYTHON = _AI_SERVICE_DIR / "third_party" / "triposr-env" / "Scripts" / "python.exe"
_TRIPOSR_WORKER = _MODULE_DIR / "triposr_worker.py"
_MODEL_CACHE_ROOT = _ROOT_DIR / "output" / "3d_models"

_TABLE_KEYWORDS = ("table", "desk", "island", "counter", "ban")
_SOFA_KEYWORDS = ("sofa", "couch", "armchair")
_STORAGE_KEYWORDS = ("cabinet", "shelf", "storage", "tv_stand", "wardrobe", "tu", "ke")
_CHAIR_KEYWORDS = ("chair", "stool", "ghe")
_NON_DIRECTIONAL_CATEGORIES: set[str] = set()
_SURFACE_CATEGORIES = {"coffee_table", "table", "storage"}

# Logical target anchor role priority for every furniture category in the catalog
_ANCHOR_PRIORITY_BY_CATEGORY: dict[str, tuple[str, ...]] = {
    "chair": ("table", "sofa", "storage"),
    "sofa": ("table", "storage", "chair"),
    "coffee_table": ("sofa", "chair", "storage"),
    "table": ("sofa", "chair", "storage"),
    "storage": ("sofa", "table", "chair"),
    "lamp": ("table", "sofa", "chair"),
    "decor": ("sofa", "chair", "table"),
}


def _object_role(obj: dict[str, Any]) -> str:
    label = f"{obj.get('loai', '')} {obj.get('ten', '')}".lower()
    if any(k in label for k in _TABLE_KEYWORDS):
        return "table"
    if any(k in label for k in _SOFA_KEYWORDS):
        return "sofa"
    if any(k in label for k in _STORAGE_KEYWORDS):
        return "storage"
    if any(k in label for k in _CHAIR_KEYWORDS):
        return "chair"
    return "other"


def _is_object_removed(obj: dict[str, Any], removal_mask: np.ndarray | None) -> bool:
    if removal_mask is None or not obj.get("mask_path"):
        return False
    mp = Path(obj["mask_path"])
    if not mp.is_file():
        mp = _ROOT_DIR / "output" / obj["mask_path"]
    if not mp.is_file():
        return False
    try:
        tm = np.asarray(Image.open(mp).convert("L"), dtype=np.uint8)
    except Exception:
        return False
    if tm.shape != removal_mask.shape:
        tm = cv2.resize(tm, (removal_mask.shape[1], removal_mask.shape[0]), interpolation=cv2.INTER_NEAREST)
    t_area = int(np.count_nonzero(tm > 127))
    ov = int(np.count_nonzero((tm > 127) & (removal_mask > 0)))
    return t_area > 0 and (ov / t_area) > 0.55


def _release_generation_pipeline() -> None:
    """Drop the generation model before loading the cleanup model."""
    global _PIPE
    if _PIPE is not None:
        _PIPE = None
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _release_cleanup_pipeline() -> None:
    """Drop the cleanup model before loading the generation model."""
    global _CLEANUP_PIPE
    if _CLEANUP_PIPE is not None:
        _CLEANUP_PIPE = None
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _get_pipeline():
    global _PIPE
    import torch
    from diffusers import StableDiffusionInpaintPipeline

    _release_cleanup_pipeline()
    if _PIPE is None:
        if not torch.cuda.is_available():
            raise RuntimeError("PyTorch không nhận GPU CUDA; hãy kiểm tra torch.cuda.is_available().")
        _PIPE = StableDiffusionInpaintPipeline.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.float16,
            variant="fp16",
            use_safetensors=True,
        )
        _PIPE.load_ip_adapter(
            "h94/IP-Adapter",
            subfolder="models",
            weight_name="ip-adapter-plus_sd15.safetensors",
        )
        _PIPE.set_ip_adapter_scale(1.0)
        _PIPE.enable_model_cpu_offload()
    return _PIPE


def _get_cleanup_pipeline():
    """Load a separate inpainting pipeline without IP-Adapter attention layers."""
    global _CLEANUP_PIPE
    import torch
    from diffusers import StableDiffusionInpaintPipeline

    _release_generation_pipeline()
    if _CLEANUP_PIPE is None:
        if not torch.cuda.is_available():
            raise RuntimeError("PyTorch không nhận GPU CUDA; hãy kiểm tra torch.cuda.is_available().")
        _CLEANUP_PIPE = StableDiffusionInpaintPipeline.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.float16,
            variant="fp16",
            use_safetensors=True,
        )
        _CLEANUP_PIPE.enable_model_cpu_offload()
    return _CLEANUP_PIPE


def _prepare_product_reference(image_path: str | Path) -> Image.Image:
    """Crop a white-background catalog photo tightly around the product."""
    reference = Image.open(image_path).convert("RGB")
    pixels = np.asarray(reference)
    near_white = (pixels.min(axis=2) > 235) & ((pixels.max(axis=2) - pixels.min(axis=2)) < 18)
    if float(np.mean(near_white)) < 0.18:
        return reference

    foreground_y, foreground_x = np.where(~near_white)
    if foreground_x.size < 20:
        return reference
    x1, x2 = int(foreground_x.min()), int(foreground_x.max()) + 1
    y1, y2 = int(foreground_y.min()), int(foreground_y.max()) + 1
    pad_x = max(4, int(round((x2 - x1) * 0.04)))
    pad_y = max(4, int(round((y2 - y1) * 0.04)))
    return reference.crop((
        max(0, x1 - pad_x),
        max(0, y1 - pad_y),
        min(reference.width, x2 + pad_x),
        min(reference.height, y2 + pad_y),
    ))


def _is_table_object(obj: dict[str, Any]) -> bool:
    label = f"{obj.get('loai', '')} {obj.get('ten', '')}".lower()
    return any(k in label for k in _TABLE_KEYWORDS)


def _cluster_bboxes(boxes: list[list[float]], image_width: int) -> list[list[list[float]]]:
    """Group nearby seating bboxes horizontally so separate tables/islands stay distinct."""
    if not boxes:
        return []
    ordered = sorted(boxes, key=lambda b: (b[0] + b[2]) * 0.5)
    gap_thresh = max(36.0, image_width * 0.13)
    groups: list[list[list[float]]] = [[ordered[0]]]
    for box in ordered[1:]:
        prev_max_x = max(b[2] for b in groups[-1])
        if box[0] - prev_max_x > gap_thresh:
            groups.append([box])
        else:
            groups[-1].append(box)
    return groups


def detect_focal_points(
    image_size: tuple[int, int],
    placement_masks: list[dict[str, Any]] | None = None,
    detected_objects: list[dict[str, Any]] | None = None,
    removal_mask: np.ndarray | None = None,
    category: str = "chair",
) -> list[dict[str, Any]]:
    """Auto-detect logical room anchor points for ANY furniture category.

    Each category looks for its natural semantic partner among preserved Step 1 objects:
      - chair        -> table/island -> sofa -> storage
      - sofa         -> coffee table -> TV stand/storage -> chair
      - coffee_table -> sofa -> chair -> TV stand/storage (aligns long axis parallel to sofa!)
      - storage      -> sofa -> table -> chair (faces drawers/doors toward seating!)
      - lamp / decor -> table / sofa / chair / room center
    Falls back to inferred clusters (chairs) or room center.
    """
    width, height = image_size
    cat = (category or "chair").lower()
    priority = _ANCHOR_PRIORITY_BY_CATEGORY.get(cat, ("table", "sofa", "storage", "chair"))

    preserved_by_role: dict[str, list[dict[str, Any]]] = {
        "table": [], "sofa": [], "storage": [], "chair": [], "other": []
    }
    for obj in detected_objects or []:
        bbox = obj.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        x1, y1, x2, y2 = [float(v) for v in bbox]
        if x2 <= x1 or y2 <= y1:
            continue
        if _is_object_removed(obj, removal_mask):
            continue
        role = _object_role(obj)
        # Aim near the functional center of the anchor object
        if role == "table":
            ay = y1 + (y2 - y1) * 0.38
        elif role == "storage":
            ay = y1 + (y2 - y1) * 0.55
        else:
            ay = y1 + (y2 - y1) * 0.50
        preserved_by_role[role].append({
            "x": round((x1 + x2) * 0.5, 1),
            "y": round(ay, 1),
            "source": f"detected:{obj.get('ten', role.title())}",
            "role": role,
            "mode": "point",
            "bbox": [x1, y1, x2, y2],
        })

    # Collect preserved anchors in priority order. For chairs, stick strictly to
    # tables if present; for non-chairs, pick the highest-priority role that exists
    # AND merge secondary roles only when no closer primary exists? Actually gathering
    # all roles from the FIRST non-empty role is super clean & predictable, EXCEPT for
    # coffee_table when a room has both a Sofa (living area) and a lone Chair (dining area)!
    if cat in {"coffee_table", "table"}:
        # Coffee tables next to sofas face the sofa; dining tables next to chairs face their chairs
        combined = preserved_by_role["sofa"] + preserved_by_role["chair"]
        if combined:
            return combined
        if preserved_by_role["storage"]:
            return preserved_by_role["storage"]
    else:
        for role in priority:
            if preserved_by_role[role]:
                return preserved_by_role[role]

    # Special fallback for chairs: infer counter rows vs radial dining table clusters
    if cat == "chair":
        boxes = [
            [float(v) for v in p["bbox"]]
            for p in (placement_masks or [])
            if p.get("bbox") and len(p["bbox"]) == 4
        ]
        anchors: list[dict[str, Any]] = []
        for gi, group in enumerate(_cluster_bboxes(boxes, width), start=1):
            gx1 = min(b[0] for b in group)
            gy1 = min(b[1] for b in group)
            gx2 = max(b[2] for b in group)
            gy2 = max(b[3] for b in group)
            gcx = (gx1 + gx2) * 0.5
            gh = max(gy2 - gy1, 1.0)
            bottoms = [b[3] for b in group]
            y2_spread = (max(bottoms) - min(bottoms)) if len(bottoms) > 1 else 0.0
            avg_h = float(np.mean([b[3] - b[1] for b in group]))
            avg_w = float(np.mean([b[2] - b[0] for b in group]))
            is_linear_row = (
                len(group) >= 2
                and y2_spread < avg_h * 0.10
                and (avg_h / max(avg_w, 1.0)) > 1.35
            )
            if is_linear_row:
                anchors.append({
                    "x": round(gcx, 1),
                    "y": round(max(0.0, gy1 - gh * 0.18), 1),
                    "source": f"inferred_counter_{gi}",
                    "mode": "line",
                    "bbox": [gx1, gy1, gx2, gy2],
                })
            else:
                anchors.append({
                    "x": round(gcx, 1),
                    "y": round(gy1 + gh * 0.25, 1),
                    "source": f"inferred_table_{gi}",
                    "mode": "point",
                    "bbox": [gx1, gy1, gx2, gy2],
                })
        if anchors:
            return anchors

    # Final universal fallback: face toward the center of the room
    return [{
        "x": round(width * 0.5, 1),
        "y": round(height * 0.58, 1),
        "source": "room_center",
        "mode": "point",
        "bbox": None,
    }]


def _normalize_focal_points(
    focal_points: list[Any] | None,
) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for i, fp in enumerate(focal_points or [], start=1):
        if isinstance(fp, dict) and "x" in fp and "y" in fp:
            normalized.append({
                "x": float(fp["x"]),
                "y": float(fp["y"]),
                "source": str(fp.get("source") or f"anchor_{i}"),
                "mode": str(fp.get("mode") or "point"),
                "bbox": fp.get("bbox"),
            })
        elif isinstance(fp, (tuple, list)) and len(fp) >= 2:
            normalized.append({
                "x": float(fp[0]),
                "y": float(fp[1]),
                "source": f"manual_{i}",
                "mode": "point",
                "bbox": None,
            })
    return normalized


def _wrap_angle_deg(angle: float) -> float:
    return ((angle + 180.0) % 360.0) - 180.0


def _bbox_edge_distance_norm(
    box: list[float],
    anchor: dict[str, Any],
    width: int,
    height: int,
) -> float:
    """Normalized distance from box center to nearest point of anchor bbox (or anchor point)."""
    cx = (box[0] + box[2]) * 0.5
    cy = (box[1] + box[3]) * 0.5
    ab = anchor.get("bbox")
    if ab and len(ab) == 4:
        nx = max(float(ab[0]), min(cx, float(ab[2])))
        ny = max(float(ab[1]), min(cy, float(ab[3])))
    else:
        nx, ny = float(anchor["x"]), float(anchor["y"])
    return ((nx - cx) / max(width, 1)) ** 2 + ((ny - cy) / max(height, 1)) ** 2


def _compute_facing_yaw_deg(
    box: list[float],
    anchor: dict[str, Any] | None,
    category: str,
    perspective_depth_scale: float = 1.5,
) -> float:
    """Compute room-relative yaw in degrees for ANY furniture category.

    Convention (matching triposr_worker.py):
        0 deg   = facing straight toward camera (front view)
       +90 deg  = facing viewer's right
       -90 deg  = facing viewer's left
       180 deg  = facing straight away from camera (back view)
    """
    if anchor is None:
        return 0.0

    x1, y1, x2, y2 = box
    cx = (x1 + x2) * 0.5
    seat_y = y1 + (y2 - y1) * 0.50

    if anchor.get("mode") == "line":
        # Linear row of counter/island stools faces perpendicularly into the counter
        dy = anchor["y"] - seat_y
        return 180.0 if dy <= 0 else 0.0

    dx = float(anchor["x"]) - cx
    dy = float(anchor["y"]) - seat_y
    if abs(dx) < 2.0 and abs(dy) < 2.0:
        return 0.0

    # Perspective squash: vertical image distance covers more floor depth than horizontal
    yaw = math.degrees(math.atan2(dx, dy * perspective_depth_scale))
    return round(_wrap_angle_deg(yaw), 1)


def _estimate_camera_elevation(box: list[float], image_height: int, category: str = "chair") -> float:
    """Estimate natural camera elevation (degrees) in the leveled 3D frame."""
    _, y1, _, y2 = box
    center_y = y1 + (y2 - y1) * 0.55
    rel = (center_y / max(float(image_height), 1.0)) - 0.40
    cat = category.lower()
    if cat in _SURFACE_CATEGORIES:
        # Tables and TV stands look most natural from a slightly higher floor-level angle
        return round(float(np.clip(12.0 + rel * 22.0, 8.0, 20.0)), 1)
    if cat in {"lamp", "decor"}:
        return round(float(np.clip(6.0 + rel * 18.0, 4.0, 14.0)), 1)
    return round(float(np.clip(7.0 + rel * 26.0, 5.0, 18.0)), 1)


def compute_placement_plan(
    image_size: tuple[int, int],
    placement_masks: list[dict[str, Any]] | None = None,
    placement_boxes: list[list[float]] | None = None,
    focal_points: list[Any] | None = None,
    detected_objects: list[dict[str, Any]] | None = None,
    removal_mask: np.ndarray | None = None,
    category: str = "chair",
    yaw_offsets: dict[int, float] | list[float] | None = None,
    use_auto_anchors: bool = True,
    enabled_indices: set[int] | list[int] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build deterministic placement entries (sorted back-to-front by foot y2)."""
    width, height = image_size
    if removal_mask is not None and removal_mask.shape != (height, width):
        removal_mask = cv2.resize(removal_mask, (width, height), interpolation=cv2.INTER_NEAREST)
    raw_items: list[dict[str, Any]] = []
    for idx, p in enumerate(placement_masks or [], start=1):
        box = p.get("bbox")
        if not box or len(box) != 4:
            continue
        x1, y1, x2, y2 = [float(v) for v in box]
        if x2 - x1 < 8 or y2 - y1 < 8:
            continue
        src_mask = None
        mp = p.get("mask_path")
        if mp and Path(mp).is_file():
            try:
                m = np.asarray(Image.open(mp).convert("L"), dtype=np.uint8)
            except Exception:
                m = None
            if m is not None:
                if m.shape != (height, width):
                    m = cv2.resize(m, (width, height), interpolation=cv2.INTER_NEAREST)
                src_mask = m
        # Skip objects that were NOT actually removed
        if removal_mask is not None and src_mask is not None:
            if cv2.countNonZero(cv2.bitwise_and((src_mask > 127).astype(np.uint8) * 255, removal_mask)) == 0:
                continue
        raw_items.append({
            "index": idx,
            "name": str(p.get("name") or f"{category} {idx}"),
            "bbox": [x1, y1, x2, y2],
            "mask_path": str(mp) if mp else None,
            "source_mask": src_mask,
        })

    if not raw_items and placement_boxes:
        for idx, box in enumerate(placement_boxes, start=1):
            if len(box) != 4:
                continue
            x1, y1, x2, y2 = [float(v) for v in box]
            if x2 - x1 < 8 or y2 - y1 < 8:
                continue
            raw_items.append({
                "index": idx,
                "name": f"{category} {idx}",
                "bbox": [x1, y1, x2, y2],
                "mask_path": None,
                "source_mask": None,
            })

    if not raw_items and removal_mask is not None and np.any(removal_mask > 0):
        _, _, stats, _ = cv2.connectedComponentsWithStats((removal_mask > 0).astype(np.uint8), connectivity=8)
        for idx, (x, y, w, h, area) in enumerate(stats[1:], start=1):
            if area >= 20 and w >= 8 and h >= 8:
                raw_items.append({
                    "index": idx,
                    "name": f"{category} {idx}",
                    "bbox": [float(x), float(y), float(x + w), float(y + h)],
                    "mask_path": None,
                    "source_mask": None,
                })

    anchors = _normalize_focal_points(focal_points)
    if not anchors and use_auto_anchors:
        anchors = detect_focal_points(
            image_size=image_size,
            placement_masks=raw_items,
            detected_objects=detected_objects,
            removal_mask=removal_mask,
            category=category,
        )

    enabled_set = set(enabled_indices) if enabled_indices is not None else None
    plan: list[dict[str, Any]] = []
    for pos_idx, item in enumerate(raw_items):
        if enabled_set is not None and item["index"] not in enabled_set:
            continue
        x1, y1, x2, y2 = item["bbox"]
        cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
        nearest = None
        if anchors:
            nearest = min(
                anchors,
                key=lambda a: _bbox_edge_distance_norm(item["bbox"], a, width, height),
            )
        yaw = _compute_facing_yaw_deg(item["bbox"], nearest, category=category)
        if yaw_offsets is not None:
            offset = 0.0
            if isinstance(yaw_offsets, dict):
                offset = float(yaw_offsets.get(item["index"], yaw_offsets.get(pos_idx, 0.0)))
            elif isinstance(yaw_offsets, (list, tuple)) and pos_idx < len(yaw_offsets):
                offset = float(yaw_offsets[pos_idx])
            yaw = round(_wrap_angle_deg(yaw + offset), 1)
        elev = _estimate_camera_elevation(item["bbox"], height, category=category)

        plan.append({
            **item,
            "cx": round(cx, 1),
            "foot_y": round(y2, 1),
            "yaw_deg": yaw,
            "elevation_deg": elev,
            "anchor": nearest,
        })

    # Depth sort back-to-front (smaller y2 rendered first, nearer items overlap farther items)
    plan.sort(key=lambda p: (p["foot_y"], p["cx"]))
    return plan, anchors


def render_orientation_preview(
    image_path: str | Path,
    placements: list[dict[str, Any]],
    anchors: list[dict[str, Any]] | None = None,
) -> Image.Image:
    """Draw numbered placement boxes, anchor dots, and facing-direction arrows."""
    base = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(base)
    scale = max(1.0, min(base.width, base.height) / 520.0)
    lw = max(2, int(round(2.2 * scale)))

    # Draw target anchors with compact short labels (A1, A2...)
    for ai, a in enumerate(anchors or [], start=1):
        ax, ay = float(a["x"]), float(a["y"])
        r = max(5, int(round(6 * scale)))
        draw.ellipse((ax - r, ay - r, ax + r, ay + r), fill=(255, 145, 0), outline=(255, 255, 255), width=max(1, lw // 2))
        src_name = str(a.get("source") or f"A{ai}").replace("detected:", "")
        draw.text((ax + r + 3, ay - r), f"A{ai}:{src_name[:10]}", fill=(255, 230, 120))

    for p in placements:
        x1, y1, x2, y2 = p["bbox"]
        draw.rectangle((x1, y1, x2, y2), outline=(0, 220, 160), width=lw)

        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5
        yaw_rad = math.radians(float(p["yaw_deg"]))
        # Arrow length scaled nicely to bbox
        arrow_len = max(18.0, min(x2 - x1, y2 - y1) * 0.55)
        ax = cx + math.sin(yaw_rad) * arrow_len
        ay = cy + math.cos(yaw_rad) * arrow_len * 0.72
        draw.line((cx, cy, ax, ay), fill=(255, 70, 70), width=max(2, lw))
        # Arrowhead
        ang = math.atan2(ay - cy, ax - cx)
        head = max(6.0, 7.0 * scale)
        p1 = (ax - head * math.cos(ang - 0.5), ay - head * math.sin(ang - 0.5))
        p2 = (ax - head * math.cos(ang + 0.5), ay - head * math.sin(ang + 0.5))
        draw.polygon([(ax, ay), p1, p2], fill=(255, 70, 70))

        # Label badge
        label = f"#{p['index']} ({int(round(p['yaw_deg'])):+d}°)"
        draw.rectangle((x1, max(0, y1 - int(15 * scale)), x1 + len(label) * int(6.5 * scale), y1), fill=(0, 140, 100))
        draw.text((x1 + 3, max(0, y1 - int(14 * scale))), label, fill=(255, 255, 255))

    return base


def _product_cache_dir(product_image_path: Path) -> Path:
    stat = product_image_path.stat()
    digest = hashlib.sha1(
        f"{product_image_path.resolve()}|{stat.st_size}|{int(stat.st_mtime)}|v4".encode("utf-8")
    ).hexdigest()[:16]
    return _MODEL_CACHE_ROOT / digest


def _run_triposr_views(
    product_image_path: Path,
    category: str,
    view_specs: list[dict[str, Any]],
    render_size: int = 384,
) -> list[Image.Image]:
    """Render exact RGBA views of the catalog product via cached TripoSR scene_codes."""
    if not _TRIPOSR_PYTHON.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy môi trường TripoSR: {_TRIPOSR_PYTHON}"
        )
    if not _TRIPOSR_WORKER.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy worker TripoSR: {_TRIPOSR_WORKER}"
        )

    cache_dir = _product_cache_dir(product_image_path)
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Deduplicate rounded (yaw, elev, direct_cutout) requests so identical views only render once
    unique_keys: list[tuple[float, float, bool]] = []
    key_to_idx: dict[tuple[float, float, bool], int] = {}
    request_indices: list[int] = []
    for spec in view_specs:
        key = (
            round(float(spec["yaw_deg"]), 1),
            round(float(spec["elevation_deg"]), 1),
            bool(spec.get("direct_cutout", False)),
        )
        if key not in key_to_idx:
            key_to_idx[key] = len(unique_keys)
            unique_keys.append(key)
        request_indices.append(key_to_idx[key])

    with tempfile.TemporaryDirectory(prefix="interiorai_tsr_") as tmp:
        tmp_dir = Path(tmp)
        views_cfg = []
        out_paths: list[Path] = []
        for ui, (yaw_d, elev_d, direct_cutout) in enumerate(unique_keys):
            op = tmp_dir / f"view_{ui}.png"
            out_paths.append(op)
            views_cfg.append({
                "yaw_deg": yaw_d,
                "elevation_deg": elev_d,
                "direct_cutout": direct_cutout,
                "output_path": str(op),
                "size": render_size,
            })

        job_cfg = {
            "image_path": str(product_image_path.resolve()),
            "cache_dir": str(cache_dir),
            "category": category,
            "size": render_size,
            "chunk_size": 4096,
            "views": views_cfg,
        }
        cfg_path = tmp_dir / "job.json"
        cfg_path.write_text(json.dumps(job_cfg, ensure_ascii=False), encoding="utf-8")

        proc = subprocess.run(
            [str(_TRIPOSR_PYTHON), str(_TRIPOSR_WORKER), "--config", str(cfg_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=240,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"TripoSR worker lỗi (code {proc.returncode}):\n{(proc.stderr or proc.stdout)[-1200:]}"
            )

        unique_images = [Image.open(p).convert("RGBA") for p in out_paths]

    return [unique_images[i].copy() for i in request_indices]


def _crop_rgba_tight(rgba: Image.Image, alpha_thresh: int = 16) -> Image.Image:
    arr = np.asarray(rgba)
    ys, xs = np.where(arr[:, :, 3] > alpha_thresh)
    if xs.size == 0:
        return rgba
    return rgba.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))


def _harmonize_lighting(
    obj_rgb: np.ndarray,
    obj_alpha: np.ndarray,
    room_rgb: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    strength: float = 0.48,
) -> np.ndarray:
    """Gently adapt the rendered product's exposure & white balance to the local room."""
    h, w = room_rgb.shape[:2]
    pad_x = max(12, int((x2 - x1) * 0.45))
    pad_y = max(12, int((y2 - y1) * 0.30))
    rx1, rx2 = max(0, x1 - pad_x), min(w, x2 + pad_x)
    ry1, ry2 = max(0, y1 - pad_y), min(h, y2 + pad_y)

    patch = room_rgb[ry1:ry2, rx1:rx2].astype(np.float32)
    if patch.size < 30:
        return obj_rgb

    mask = obj_alpha > 120
    if int(mask.sum()) < 20:
        return obj_rgb

    room_mean = np.median(patch.reshape(-1, 3), axis=0)
    room_luma = float(room_mean.mean())
    obj_f = obj_rgb.astype(np.float32)
    obj_mean = np.mean(obj_f[mask], axis=0)
    obj_luma = float(obj_mean.mean())

    # Slight exposure nudge so studio products blend naturally into moody or bright rooms
    if obj_luma > 10.0 and room_luma > 10.0:
        target_ratio = float(np.clip(room_luma / max(obj_luma, 30.0), 0.72, 1.24))
        luma_gain = 1.0 + (target_ratio - 1.0) * (strength * 0.78)
        obj_f *= luma_gain

    # Subtle ambient color cast tint (matching warm/cool room lighting)
    room_gray = max(room_luma, 1.0)
    room_tint = np.clip(room_mean / room_gray, 0.88, 1.12)
    tint_factor = 1.0 + (room_tint - 1.0) * (strength * 0.65)
    obj_f *= tint_factor[None, None, :]

    # Slight contrast polish so neural-rendered fabric looks crisp next to real photos
    local_mean = float(np.mean(obj_f[mask]))
    obj_f = (obj_f - local_mean) * 1.06 + local_mean
    return np.clip(obj_f, 0, 255).astype(np.uint8)


def _draw_contact_shadows(
    canvas_rgb: np.ndarray,
    obj_alpha: np.ndarray,
    paste_x: int,
    paste_y: int,
    obj_w: int,
    obj_h: int,
    shadow_strength: float = 0.52,
) -> np.ndarray:
    """Paint physically grounded contact shadows under each detected foot + soft bounce shadow."""
    h, w = canvas_rgb.shape[:2]
    shadow_layer = np.zeros((h, w), dtype=np.float32)

    # 1. Soft broad ambient floor shadow under the whole footprint
    foot_y = paste_y + obj_h
    cx = paste_x + obj_w * 0.5
    broad = np.zeros((h, w), dtype=np.float32)
    cv2.ellipse(
        broad,
        (int(round(cx)), int(round(min(h - 1, foot_y - max(2, obj_h * 0.04))))),
        (max(8, int(round(obj_w * 0.44))), max(4, int(round(obj_h * 0.085)))),
        0, 0, 360, 0.30 * shadow_strength, thickness=-1,
    )
    sigma_broad = max(3.0, obj_w * 0.08)
    broad = cv2.GaussianBlur(broad, (0, 0), sigmaX=sigma_broad, sigmaY=max(2.0, sigma_broad * 0.42))
    shadow_layer = np.maximum(shadow_layer, broad)

    # 2. Tight dark contact AO under each actual leg tip (columns with opacity in bottom 12%)
    band_top = max(0, int(round(obj_h * 0.88)))
    foot_band = obj_alpha[band_top:obj_h, :] > 90
    col_has_foot = np.any(foot_band, axis=0).astype(np.uint8)
    # Merge adjacent pixels belonging to the same leg tip
    merge_k = max(3, int(round(obj_w * 0.045)) | 1)
    col_merged = cv2.dilate(col_has_foot[None, :], np.ones((1, merge_k), np.uint8))[0]
    num_lbl, _, stats, _ = cv2.connectedComponentsWithStats(col_merged[None, :], connectivity=8)

    ao = np.zeros((h, w), dtype=np.float32)
    for lbl in range(1, num_lbl):
        fx1 = stats[lbl, cv2.CC_STAT_LEFT]
        fw = stats[lbl, cv2.CC_STAT_WIDTH]
        fx2 = min(obj_w, fx1 + fw)
        sub = foot_band[:, fx1:fx2]
        ys = np.where(sub)[0]
        if ys.size == 0:
            continue
        tip_y_local = band_top + int(ys.max())
        tip_x_global = paste_x + (fx1 + fx2) * 0.5
        tip_y_global = paste_y + tip_y_local
        rx = max(3, int(round(max(fw * 0.65, obj_w * 0.065))))
        ry = max(2, int(round(max(2.0, obj_h * 0.025))))
        cv2.ellipse(
            ao,
            (int(round(tip_x_global)), int(round(min(h - 1, tip_y_global)))),
            (rx, ry),
            0, 0, 360, shadow_strength * 0.92, thickness=-1,
        )
    sigma_ao = max(1.5, obj_w * 0.022)
    ao = cv2.GaussianBlur(ao, (0, 0), sigmaX=sigma_ao, sigmaY=max(1.0, sigma_ao * 0.45))
    shadow_layer = np.clip(shadow_layer + ao * (1.0 - shadow_layer), 0.0, 0.72)

    out = canvas_rgb.astype(np.float32) * (1.0 - shadow_layer[..., None])
    return np.clip(out, 0, 255).astype(np.uint8)


def _scale_preserving_aspect(
    rgba: Image.Image,
    target_box: list[float],
    category: str = "chair",
) -> tuple[Image.Image, int, int]:
    """Scale rendered RGBA uniformly so the product NEVER stretches or distorts."""
    x1, y1, x2, y2 = target_box
    bw = max(8.0, x2 - x1)
    bh = max(8.0, y2 - y1)

    cropped = _crop_rgba_tight(rgba)
    cw, ch = max(1, cropped.width), max(1, cropped.height)

    cat = category.lower()
    if cat in _SURFACE_CATEGORIES or cat == "storage":
        # Wide furniture (tables, TV stands): match the target width closely while keeping height reasonable.
        scale_w = (bw * 1.05) / cw
        scale_h = (bh * 1.18) / ch
        scale = min(scale_w, scale_h)
        min_scale = (bw * 0.85) / cw
        scale = max(scale, min(min_scale, (bh * 1.45) / ch))
    else:
        scale_h = bh / ch
        scale_w = (bw * 1.18) / cw
        scale = min(scale_h, scale_w)
        # Don't shrink too tiny on very narrow side-profile masks
        min_scale = (bh * 0.72) / ch
        scale = max(scale, min(min_scale, (bw * 1.38) / cw))

    new_w = max(8, int(round(cw * scale)))
    new_h = max(8, int(round(ch * scale)))
    resized = cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)

    paste_x = int(round((x1 + x2) * 0.5 - new_w * 0.5))
    paste_y = int(round(y2 - new_h))
    return resized, paste_x, paste_y


def _composite_rgba_onto(
    canvas_rgb: np.ndarray,
    obj_rgba: Image.Image,
    paste_x: int,
    paste_y: int,
    harmonize: bool = True,
    add_shadow: bool = True,
) -> np.ndarray:
    h, w = canvas_rgb.shape[:2]
    arr = np.asarray(obj_rgba, dtype=np.uint8)
    oh, ow = arr.shape[:2]

    # Clamp placement region to canvas bounds
    dst_x1, dst_y1 = max(0, paste_x), max(0, paste_y)
    dst_x2, dst_y2 = min(w, paste_x + ow), min(h, paste_y + oh)
    if dst_x2 <= dst_x1 or dst_y2 <= dst_y1:
        return canvas_rgb

    src_x1, src_y1 = dst_x1 - paste_x, dst_y1 - paste_y
    src_x2, src_y2 = src_x1 + (dst_x2 - dst_x1), src_y1 + (dst_y2 - dst_y1)

    if add_shadow:
        canvas_rgb = _draw_contact_shadows(
            canvas_rgb=canvas_rgb,
            obj_alpha=arr[:, :, 3],
            paste_x=paste_x,
            paste_y=paste_y,
            obj_w=ow,
            obj_h=oh,
        )

    obj_rgb = arr[src_y1:src_y2, src_x1:src_x2, :3]
    obj_a = arr[src_y1:src_y2, src_x1:src_x2, 3]

    if harmonize:
        obj_rgb = _harmonize_lighting(
            obj_rgb=obj_rgb,
            obj_alpha=obj_a,
            room_rgb=canvas_rgb,
            x1=dst_x1,
            y1=dst_y1,
            x2=dst_x2,
            y2=dst_y2,
        )

    alpha_f = (obj_a.astype(np.float32) / 255.0)[..., None]
    dst_patch = canvas_rgb[dst_y1:dst_y2, dst_x1:dst_x2].astype(np.float32)
    blended = dst_patch * (1.0 - alpha_f) + obj_rgb.astype(np.float32) * alpha_f
    out = canvas_rgb.copy()
    out[dst_y1:dst_y2, dst_x1:dst_x2] = np.clip(blended, 0, 255).astype(np.uint8)
    return out


def _build_foreground_occluder_mask(
    height: int,
    width: int,
    foot_y: float,
    detected_objects: list[dict[str, Any]] | None,
    removal_mask: np.ndarray,
) -> np.ndarray | None:
    """Keep preserved non-table objects that clearly stand CLOSER to the camera (larger y2)."""
    if not detected_objects:
        return None
    occ = np.zeros((height, width), dtype=np.uint8)
    for obj in detected_objects:
        if _is_table_object(obj):
            continue
        bbox = obj.get("bbox")
        mp = obj.get("mask_path")
        if not bbox or len(bbox) != 4 or not mp:
            continue
        # Only objects whose feet are strictly closer to the camera than this placed chair
        if float(bbox[3]) <= foot_y + 10.0:
            continue
        m_path = Path(mp)
        if not m_path.is_file():
            m_path = _ROOT_DIR / "output" / mp
        if not m_path.is_file():
            continue
        try:
            om = np.asarray(Image.open(m_path).convert("L"), dtype=np.uint8)
        except Exception:
            continue
        if om is None:
            continue
        if om.shape != (height, width):
            om = cv2.resize(om, (width, height), interpolation=cv2.INTER_NEAREST)
        binary = (om > 127).astype(np.uint8) * 255
        # Ignore removed objects
        if np.count_nonzero(binary) == 0:
            continue
        if np.count_nonzero(cv2.bitwise_and(binary, removal_mask)) / max(1, np.count_nonzero(binary)) > 0.45:
            continue
        occ = cv2.bitwise_or(occ, binary)
    return occ if np.any(occ > 0) else None


def refine_removed_regions(
    image_bgr: np.ndarray,
    removal_mask: np.ndarray,
    seed: int = 2026,
) -> np.ndarray:
    """Inpaint each connected removal region with its own high-context crop."""
    import torch

    base_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    binary = np.where(removal_mask > 0, 255, 0).astype(np.uint8)
    if binary.shape != base_rgb.shape[:2]:
        binary = cv2.resize(binary, (base_rgb.shape[1], base_rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
    height, width = binary.shape
    prompt = (
        "Photorealistic continuation of this exact room photo. Reconstruct only empty background "
        "surfaces behind removed furniture, matching nearby floor, grout, wood, cabinetry, wall or rug "
        "texture and perspective. Keep nearby surviving furniture and all unmasked details unchanged."
    )
    negative = (
        "chair, stool, seat, furniture, object, ghost, dark blob, chair shadow, blur, smudge, patch, "
        "repeated tile, broken grout, warped floor, changed table, changed room, text, watermark"
    )
    component_count, labels = cv2.connectedComponents((binary > 0).astype(np.uint8), connectivity=8)
    pipe = _get_cleanup_pipeline()
    for component_id in range(1, component_count):
        component = labels == component_id
        ys, xs = np.where(component)
        if len(xs) < 12:
            continue
        bx1, bx2 = int(xs.min()), int(xs.max()) + 1
        by1, by2 = int(ys.min()), int(ys.max()) + 1
        pad_x = max(48, int((bx2 - bx1) * 0.8))
        pad_y = max(48, int((by2 - by1) * 0.8))
        x1, x2 = max(0, bx1 - pad_x), min(width, bx2 + pad_x)
        y1, y2 = max(0, by1 - pad_y), min(height, by2 + pad_y)
        crop_rgb = base_rgb[y1:y2, x1:x2].astype(np.uint8)
        crop_mask = np.where(component[y1:y2, x1:x2], 255, 0).astype(np.uint8)

        crop_h, crop_w = crop_mask.shape
        max_crop_side = max(crop_w, crop_h)
        work_side = 512 if max_crop_side < 512 else 768
        scale = work_side / max_crop_side
        work_size = (
            max(8, int(round(crop_w * scale / 8)) * 8),
            max(8, int(round(crop_h * scale / 8)) * 8),
        )
        work_image = Image.fromarray(crop_rgb).resize(work_size, Image.Resampling.LANCZOS)
        work_mask = Image.fromarray(crop_mask, mode="L").resize(work_size, Image.Resampling.NEAREST)
        generated = pipe(
            prompt=prompt,
            negative_prompt=negative,
            image=work_image,
            mask_image=work_mask,
            num_inference_steps=40,
            guidance_scale=7.0,
            strength=0.82,
            generator=torch.Generator(device="cpu").manual_seed(seed + component_id),
        ).images[0].resize((crop_w, crop_h), Image.Resampling.LANCZOS)
        generated_rgb = np.asarray(generated, dtype=np.float32)
        local_mask = cv2.dilate(crop_mask, np.ones((3, 3), np.uint8), iterations=1)
        alpha = cv2.GaussianBlur(local_mask, (0, 0), sigmaX=1.35).astype(np.float32) / 255.0

        edge = (local_mask > 0) & (cv2.erode(local_mask, np.ones((9, 9), np.uint8)) == 0)
        if np.count_nonzero(edge) >= 20:
            reference = np.mean(crop_rgb[edge].astype(np.float32), axis=0)
            rendered = np.mean(generated_rgb[edge], axis=0)
            generated_rgb = np.clip(generated_rgb + np.clip(reference - rendered, -18, 18) * 0.7, 0, 255)

        base_crop = base_rgb[y1:y2, x1:x2]
        base_rgb[y1:y2, x1:x2] = base_crop * (1.0 - alpha[..., None]) + generated_rgb * alpha[..., None]

    return cv2.cvtColor(np.clip(base_rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)


def _generate_with_sd_inpaint(
    original: Image.Image,
    removal_mask: np.ndarray,
    product_reference: Image.Image,
    plan: list[dict[str, Any]],
    prompt: str,
    negative_prompt: str,
    seed: int = 42,
    max_side: int = 640,
) -> np.ndarray:
    """Legacy SD1.5 + IP-Adapter inpainting fallback."""
    import torch

    width, height = original.size
    pipeline = _get_pipeline()
    result_rgb = np.asarray(original, dtype=np.uint8).copy()
    for p in plan[:8]:
        x1, y1, x2, y2 = [int(round(v)) for v in p["bbox"]]
        x1, x2 = max(0, x1), min(width, x2)
        y1, y2 = max(0, y1), min(height, y2)
        bw, bh = x2 - x1, y2 - y1
        if bw < 8 or bh < 8:
            continue
        source_mask = p.get("source_mask")
        if source_mask is not None:
            obj_mask = np.where(source_mask > 127, 255, 0).astype(np.uint8)
        else:
            obj_mask = np.zeros((height, width), dtype=np.uint8)
            cv2.rectangle(obj_mask, (x1, y1), (x2 - 1, y2 - 1), 255, thickness=-1)

        pad_x = max(18, int(round(bw * 0.85)))
        pad_y = max(18, int(round(bh * 0.38)))
        cx1, cx2 = max(0, x1 - pad_x), min(width, x2 + pad_x)
        cy1, cy2 = max(0, y1 - pad_y), min(height, y2 + pad_y)
        crop_image = Image.fromarray(result_rgb[cy1:cy2, cx1:cx2], mode="RGB")
        crop_mask_arr = obj_mask[cy1:cy2, cx1:cx2]
        crop_mask = Image.fromarray(crop_mask_arr, mode="L")
        cw, ch = crop_image.size
        scale = max_side / max(cw, ch)
        work_size = (max(64, int(round(cw * scale / 8)) * 8), max(64, int(round(ch * scale / 8)) * 8))
        gen = torch.Generator(device="cpu").manual_seed(seed + int(p["index"]))
        generated_crop = pipeline(
            prompt=prompt,
            negative_prompt=negative_prompt,
            image=crop_image.resize(work_size, Image.Resampling.LANCZOS),
            mask_image=crop_mask.resize(work_size, Image.Resampling.NEAREST),
            ip_adapter_image=product_reference,
            num_inference_steps=28,
            guidance_scale=6.8,
            strength=0.88,
            generator=gen,
        ).images[0].resize((cw, ch), Image.Resampling.LANCZOS)
        alpha = cv2.GaussianBlur(crop_mask_arr, (0, 0), sigmaX=2.0).astype(np.float32) / 255.0
        base_crop = result_rgb[cy1:cy2, cx1:cx2].astype(np.float32)
        result_rgb[cy1:cy2, cx1:cx2] = np.clip(
            base_crop * (1.0 - alpha[..., None]) + np.asarray(generated_crop, dtype=np.float32) * alpha[..., None],
            0, 255,
        ).astype(np.uint8)
    return result_rgb


def generate_interior(
    image_path: str | Path,
    mask_path: str | Path,
    prompt: str,
    output_path: str | Path,
    product_image_path: str | Path | None = None,
    placement_boxes: list[list[float]] | None = None,
    placement_masks: list[dict[str, Any]] | None = None,
    focal_points: list[Any] | None = None,
    detected_objects: list[dict[str, Any]] | None = None,
    product_category: str = "chair",
    yaw_offsets: dict[int, float] | list[float] | None = None,
    enabled_indices: set[int] | list[int] | None = None,
    method: str = "triposr_3d",
    harmonize: bool = True,
    add_shadow: bool = True,
    prefer_direct_cutout: bool = False,
    negative_prompt: str = "blurry, deformed, distorted, floating, missing legs, extra legs, wrong color, text, watermark",
    seed: int = 42,
    max_side: int = 640,
    render_size: int = 384,
) -> Path:
    """Place requested catalog furniture at exact removed positions with accurate 3D orientation."""
    image_path, mask_path, output_path = map(Path, (image_path, mask_path, output_path))
    original = Image.open(image_path).convert("RGB")
    original_mask = Image.open(mask_path).convert("L")
    if original.size != original_mask.size:
        original_mask = original_mask.resize(original.size, Image.Resampling.NEAREST)
    removal_mask = np.asarray(original_mask, dtype=np.uint8)
    if not np.any(removal_mask > 0):
        raise ValueError("Mask tạo ảnh đang trống; hãy chạy lại bước xóa nội thất trước.")
    if not product_image_path or not Path(product_image_path).is_file():
        raise FileNotFoundError("Không tìm thấy ảnh catalog sản phẩm để AI dựng nội thất.")

    product_path = Path(product_image_path)
    width, height = original.size

    plan, _anchors = compute_placement_plan(
        image_size=(width, height),
        placement_masks=placement_masks,
        placement_boxes=placement_boxes,
        focal_points=focal_points,
        detected_objects=detected_objects,
        removal_mask=removal_mask,
        category=product_category,
        yaw_offsets=yaw_offsets,
        use_auto_anchors=True,
        enabled_indices=enabled_indices,
    )
    if not plan:
        raise ValueError("Không tìm thấy vị trí hợp lệ nào trong mask để đặt nội thất mới.")

    if method == "triposr_3d" and _TRIPOSR_PYTHON.is_file() and _TRIPOSR_WORKER.is_file():
        _release_generation_pipeline()
        _release_cleanup_pipeline()

        view_specs = [
            {
                "yaw_deg": p["yaw_deg"],
                "elevation_deg": p["elevation_deg"],
                "direct_cutout": bool(prefer_direct_cutout and abs(float(p["yaw_deg"])) <= 3.0),
            }
            for p in plan[:12]
        ]
        rendered_views = _run_triposr_views(
            product_image_path=product_path,
            category=product_category,
            view_specs=view_specs,
            render_size=render_size,
        )

        orig_rgb = np.asarray(original, dtype=np.uint8)
        result_rgb = orig_rgb.copy()
        for p, rgba in zip(plan[:12], rendered_views):
            scaled_rgba, paste_x, paste_y = _scale_preserving_aspect(rgba, p["bbox"], category=product_category)
            result_rgb = _composite_rgba_onto(
                canvas_rgb=result_rgb,
                obj_rgba=scaled_rgba,
                paste_x=paste_x,
                paste_y=paste_y,
                harmonize=harmonize,
                add_shadow=add_shadow,
            )
            # Re-apply strictly closer preserved non-table foreground objects (if any)
            occ = _build_foreground_occluder_mask(
                height=height,
                width=width,
                foot_y=p["foot_y"],
                detected_objects=detected_objects,
                removal_mask=removal_mask,
            )
            if occ is not None:
                occ_f = (occ.astype(np.float32) / 255.0)[..., None]
                result_rgb = np.clip(
                    result_rgb.astype(np.float32) * (1.0 - occ_f) + orig_rgb.astype(np.float32) * occ_f,
                    0, 255,
                ).astype(np.uint8)
    else:
        product_reference = _prepare_product_reference(product_path)
        result_rgb = _generate_with_sd_inpaint(
            original=original,
            removal_mask=removal_mask,
            product_reference=product_reference,
            plan=plan,
            prompt=prompt,
            negative_prompt=negative_prompt,
            seed=seed,
            max_side=max_side,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(result_rgb).save(output_path)
    return output_path
