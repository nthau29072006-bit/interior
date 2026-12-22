"""Chạy trọn luồng InteriorAI cho 1 ảnh: Step 1 (YOLO) -> Prompt -> Step 2 (lọc + chọn đồ)."""

from collections import Counter
import json
from pathlib import Path
import re
import sys

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
STEP1_DIR = ROOT_DIR / "room and furniture segmentation(step 1)"
AI_SERVICE_DIR = ROOT_DIR / "ai-service"
for _dir in (ROOT_DIR, STEP1_DIR, AI_SERVICE_DIR):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))

from ultralytics import YOLO
from ultralytics.utils.plotting import Annotator, colors

from hard_filter import hard_filter_furniture, load_furniture, resolve_target_categories
from input_prompt import analyze_prompt
from modules.furniture_retrieval import FurnitureRetrieval
from modules.furniture_retrieval.budget_selector import select_within_budget
from run_step2_pipeline import split_ranked_candidates

ROOM_MODEL = STEP1_DIR / "room.pt"
FURNITURE_MODEL = STEP1_DIR / "furniture.pt"
CATALOG_PATH = ROOT_DIR / "furniture_data.csv"
OUTPUT_DIR = ROOT_DIR / "output"
MASKS_DIR = OUTPUT_DIR / "masks"  # mask nhị phân từng món để inpaint
CONF = 0.25

_YOLO_MODELS = None


def _load_yolo_models():
    """Load room.pt và furniture.pt đúng 1 lần cho cả phiên chạy."""
    global _YOLO_MODELS
    if _YOLO_MODELS is None:
        for model_path in (ROOM_MODEL, FURNITURE_MODEL):
            if not model_path.is_file():
                raise SystemExit(f"Không tìm thấy model: {model_path}")
        _YOLO_MODELS = (YOLO(str(ROOM_MODEL)), YOLO(str(FURNITURE_MODEL)))
    return _YOLO_MODELS


def run_step1(image_path: Path) -> dict:
    """Phân loại phòng, tách nội thất, vẽ mask và trả về kết quả dạng ket_qua.json."""
    room_model, seg_model = _load_yolo_models()

    r = room_model(str(image_path), verbose=False)[0]
    room = r.names[r.probs.top1]
    room_conf = float(r.probs.top1conf)

    s = seg_model(str(image_path), conf=CONF, verbose=False)[0]
    orig_h, orig_w = s.orig_shape[:2]
    masks_data = s.masks.data.cpu().numpy() if s.masks is not None else None
    detections = []
    if s.boxes is not None and len(s.boxes) > 0:
        for idx, (xyxy, cls_id, conf_val) in enumerate(zip(
            s.boxes.xyxy.tolist(), s.boxes.cls.tolist(), s.boxes.conf.tolist()
        )):
            bbox = [round(v, 1) for v in xyxy]
            x_center = round((bbox[0] + bbox[2]) / 2, 1)
            detections.append({
                "orig_idx": idx,
                "cls_id": int(cls_id),
                "loai": s.names[int(cls_id)],
                "do_tin_cay": round(float(conf_val), 3),
                "bbox": bbox,
                "x_center": x_center,
            })

    # Sắp xếp từ trái qua phải theo x_center tính từ bbox đã làm tròn
    detections.sort(key=lambda d: (d["x_center"], d["bbox"][1]))

    # Đánh số các món trùng loại: Sofa 1, Sofa 2...
    counts = Counter(d["loai"] for d in detections)
    dup_counter = Counter()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MASKS_DIR.mkdir(parents=True, exist_ok=True)
    safe_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", image_path.stem).strip("_")

    danh_sach = []
    for d in detections:
        loai = d["loai"]
        if counts[loai] > 1:
            dup_counter[loai] += 1
            d["ten"] = f"{loai} {dup_counter[loai]}"
        else:
            d["ten"] = loai

        # Lưu mask nhị phân của từng món để bước xóa đồ (inpaint) dùng lại
        mask_path = None
        orig_idx = d["orig_idx"]
        if masks_data is not None and orig_idx < len(masks_data):
            raw_mask = (masks_data[orig_idx] > 0.5).astype(np.uint8) * 255
            mask = cv2.resize(raw_mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
            safe_ten = re.sub(r"[^A-Za-z0-9_-]+", "_", d["ten"]).strip("_")
            out_mask = MASKS_DIR / f"{safe_stem}_{orig_idx}_{safe_ten}.png"
            cv2.imwrite(str(out_mask), mask)
            mask_path = out_mask.relative_to(OUTPUT_DIR).as_posix()

        danh_sach.append({
            "ten": d["ten"],
            "loai": d["loai"],
            "do_tin_cay": d["do_tin_cay"],
            "bbox": d["bbox"],
            "mask_path": mask_path,
        })

    segmented_path = OUTPUT_DIR / f"{image_path.stem}_segmented.jpg"
    im = s.plot(boxes=False, labels=False, masks=True)
    annotator = Annotator(im, example=s.names)
    for d in detections:
        annotator.box_label(
            d["bbox"],
            f"{d['ten']} {d['do_tin_cay']:.2f}",
            color=colors(d["cls_id"], True, s.colors),
        )
    annotator.save(str(segmented_path))

    print(f"Loại phòng: {room} ({room_conf:.2f})")
    if detections:
        print("Nội thất phát hiện:")
        for d in detections:
            print(f"  - {d['ten']} | conf={d['do_tin_cay']:.2f} | bbox={d['bbox']}")
    else:
        print("Nội thất phát hiện: không có")
    print(f"Ảnh mask: {segmented_path}")

    return {
        "anh": image_path.name,
        "phong": room,
        "do_tin_cay_phong": round(room_conf, 3),
        "so_noi_that": len(detections),
        "chi_tiet": dict(counts),
        "danh_sach": danh_sach,
    }


def ask_prompt(step1_result: dict):
    """Nhập prompt từ bàn phím và phân tích bằng analyze_prompt()."""
    prompt = input("Nhập yêu cầu thiết kế: ").strip()
    analysis = analyze_prompt(prompt=prompt, step1_result=step1_result)
    print(f"Mode: {analysis['mode']}")
    print(f"Style: {analysis['style']}")
    print(f"Budget: {analysis['budget']}")
    print(f"Actions: {json.dumps(analysis['actions'], ensure_ascii=False)}")
    return prompt, analysis


def run_step2(prompt: str, analysis: dict, step1_result: dict, image_path: Path) -> dict:
    """Lọc catalog, retrieval + ranking + chọn đồ trong budget, lưu JSON kết quả."""
    budget = analysis["budget"]
    actions = analysis["actions"]
    detected = analysis["detected_categories"]
    style = analysis["style"]
    room_type = analysis["room_type"] or step1_result.get("phong", "")

    df = load_furniture(str(CATALOG_PATH))
    filtered_df = hard_filter_furniture(
        df=df,
        budget=budget,
        actions=actions,
        detected_categories=detected,
    )

    # Lọc cứng theo style nếu bước 2 nhận diện được style
    if style and not filtered_df.empty:
        filtered_df = filtered_df[filtered_df["style"].str.lower() == style.lower()]

    items_to_retrieve = [
        {"category": cat}
        for cat in resolve_target_categories(actions=actions, detected_categories=detected)
    ]

    ranked_candidates = []
    if items_to_retrieve and not filtered_df.empty:
        retriever = FurnitureRetrieval(catalog_base_dir=ROOT_DIR)
        ranked_candidates = retriever.retrieve_as_list(
            missing_items=items_to_retrieve,
            catalog=filtered_df,
            room_type=room_type,
            design_context={
                "style": style or "",
                "colors": [],
                "materials": [],
                "prompt_notes": prompt,
            },
            top_k=3,
        )

    top1_items, fallback_items, candidates_by_category = split_ranked_candidates(ranked_candidates)
    selection = select_within_budget(
        ranked_candidates=top1_items,
        budget=budget,
        one_per_category=True,
        unlimited_categories=("decor",),
    )
    selected = selection["selected"]
    total_cost = selection["total_cost"]
    remaining_budget = None if budget is None else budget - total_cost

    print(f"Catalog: {len(df)} sản phẩm | sau hard filter: {len(filtered_df)}")
    if not selected:
        print("Không chọn được sản phẩm nào.")
    for idx, cand in enumerate(selected, 1):
        item = cand.get("item") or {}
        print(
            f"{idx}. {item.get('Product_id')} | {item.get('Name')} | "
            f"{item.get('Category')} | {cand.get('price_vnd')} VND"
        )
    print(f"Tổng giá: {total_cost} VND | Ngân sách còn lại: {remaining_budget}")

    result = {
        "anh": step1_result["anh"],
        "prompt": prompt,
        "mode": analysis["mode"],
        "style": style,
        "budget": budget,
        "room_type": room_type,
        "actions": actions,
        "detected_categories": detected,
        "step1": step1_result,
        "filtered_count": len(filtered_df),
        "ranked_candidates": ranked_candidates,
        "selected_items": selected,
        "fallback_items": fallback_items,
        "candidates_by_category": candidates_by_category,
        "total_cost": total_cost,
        "remaining_budget": remaining_budget,
        "status": (
            "ready_for_evaluation"
            if selected
            else "no_candidates"
            if not ranked_candidates
            else "no_items_selected"
        ),
    }

    result_path = OUTPUT_DIR / f"{image_path.stem}_result.json"
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"Đã lưu kết quả: {result_path}")
    return result


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("Cách dùng: python run_full_pipeline.py duong_dan_anh.jpg")

    image_path = Path(sys.argv[1]).resolve()
    if not image_path.is_file():
        raise SystemExit(f"Không tìm thấy file ảnh: {image_path}")

    step1_result = run_step1(image_path)
    prompt, analysis = ask_prompt(step1_result)
    run_step2(prompt=prompt, analysis=analysis, step1_result=step1_result, image_path=image_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
