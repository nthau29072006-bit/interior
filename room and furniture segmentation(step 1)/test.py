from collections import Counter
import json
from pathlib import Path
import re

import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.utils.plotting import Annotator, colors

# ================= CẤU HÌNH =================
BASE_DIR = Path(__file__).resolve().parent

CLS_MODEL = BASE_DIR / "room.pt"          # model phân loại phòng
SEG_MODEL = BASE_DIR / "furniture.pt"     # model tách nội thất
TEST_DIR = BASE_DIR / "anh_test"          # thư mục ảnh cần test
OUT_DIR = BASE_DIR / "ket_qua_test"       # nơi lưu kết quả
MASKS_DIR = OUT_DIR / "masks"             # thư mục lưu mask nhị phân
CONF = 0.25                               # ngưỡng tin cậy khi tách nội thất
VALID_EXT = (".jpg", ".jpeg", ".png", ".webp", ".avif")


def main():
    for model_path in (CLS_MODEL, SEG_MODEL):
        if not model_path.is_file():
            raise SystemExit(f"Không tìm thấy model: {model_path}")

    cls_model = YOLO(str(CLS_MODEL))
    seg_model = YOLO(str(SEG_MODEL))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MASKS_DIR.mkdir(parents=True, exist_ok=True)

    images = sorted(f for f in TEST_DIR.iterdir() if f.suffix.lower() in VALID_EXT)
    if not images:
        print(f"Không tìm thấy ảnh nào trong: {TEST_DIR}")
        raise SystemExit

    results = []
    for path in images:
        # 1. Phân loại phòng
        r = cls_model(str(path), verbose=False)[0]
        room = r.names[r.probs.top1]
        room_conf = float(r.probs.top1conf)

        # 2. Tách nội thất + giữ chỉ số gốc để khớp 1-1 với s.masks
        s = seg_model(str(path), conf=CONF, verbose=False)[0]
        orig_h, orig_w = s.orig_shape[:2]
        masks_data = s.masks.data.cpu().numpy() if s.masks is not None else None

        detections = []
        if s.boxes is not None and len(s.boxes) > 0:
            boxes_xyxy = s.boxes.xyxy.tolist()
            boxes_cls = s.boxes.cls.tolist()
            boxes_conf = s.boxes.conf.tolist()
            for idx, (xyxy, c, conf_val) in enumerate(zip(boxes_xyxy, boxes_cls, boxes_conf)):
                cls_id = int(c)
                cls_name = s.names[cls_id]
                x_center = (xyxy[0] + xyxy[2]) / 2
                detections.append({
                    "orig_idx": idx,
                    "cls_id": cls_id,
                    "loai": cls_name,
                    "do_tin_cay": round(float(conf_val), 3),
                    "bbox": [round(v, 1) for v in xyxy],
                    "x_center": x_center,
                })

        # Sắp xếp từ trái qua phải và đánh số món trùng nhau
        detections.sort(key=lambda d: (d["x_center"], d["bbox"][1]))

        items = Counter(d["loai"] for d in detections)
        dup_counter = Counter()
        safe_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", path.stem).strip("_")

        danh_sach = []
        for d in detections:
            loai = d["loai"]
            if items[loai] > 1:
                dup_counter[loai] += 1
                d["ten"] = f"{loai} {dup_counter[loai]}"
            else:
                d["ten"] = loai

            mask_path = None
            orig_idx = d["orig_idx"]
            if masks_data is not None and orig_idx < len(masks_data):
                raw_mask = (masks_data[orig_idx] > 0.5).astype(np.uint8) * 255
                mask = cv2.resize(raw_mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
                safe_ten = re.sub(r"[^A-Za-z0-9_-]+", "_", d["ten"]).strip("_")
                out_mask = MASKS_DIR / f"{safe_stem}_{orig_idx}_{safe_ten}.png"
                cv2.imwrite(str(out_mask), mask)
                mask_path = out_mask.relative_to(OUT_DIR).as_posix()

            danh_sach.append({
                "ten": d["ten"],
                "loai": d["loai"],
                "do_tin_cay": d["do_tin_cay"],
                "bbox": d["bbox"],
                "mask_path": mask_path,
            })

        # Vẽ mask + nhãn đã đánh số lên ảnh và lưu dạng .jpg
        im = s.plot(boxes=False, labels=False, masks=True)
        annotator = Annotator(im, example=s.names)
        for d in detections:
            label = f"{d['ten']} {d['do_tin_cay']:.2f}"
            annotator.box_label(
                d["bbox"],
                label,
                color=colors(d["cls_id"], True, s.colors),
            )
        annotator.save(str(OUT_DIR / f"{path.stem}.jpg"))

        chi_tiet = ", ".join(f"{ten} x{so}" for ten, so in items.items())
        print(f"{path.name}: {room} ({room_conf:.2f}) | nội thất: {chi_tiet or 'không phát hiện'}")
        results.append({
            "anh": path.name,
            "phong": room,
            "do_tin_cay_phong": round(room_conf, 3),
            "so_noi_that": len(detections),
            "chi_tiet": dict(items),
            "danh_sach": danh_sach,
        })

    # 3. Ghi kết quả JSON
    json_path = OUT_DIR / "ket_qua.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=4)

    print(f"\nXong! Ảnh kết quả và ket_qua.json nằm trong: {OUT_DIR}")


if __name__ == "__main__":
    main()
