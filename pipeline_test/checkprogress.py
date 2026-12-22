"""
checkprogress.py - Kiểm thử nhanh các chức năng HIỆN CÓ của dự án InteriorAI.

Phạm vi kiểm thử (theo đúng những gì đã chạy được ở thời điểm hiện tại):
  1. Step 1 - Room & Furniture Segmentation:
       - Chạy test.py trên toàn bộ ảnh trong anh_test/
       - Kiểm tra ket_qua.json, ảnh mask .jpg, đánh số món trùng từ trái qua phải
  2. Prompt & Actions:
       - analyze_prompt() với prompt full_redesign và partial_edit
       - Kiểm tra mode, detected_categories, actions (add/replace/preserve/remove)
  3. Step 2 - Hard Filter:
       - Lọc furniture_data.csv theo budget + actions + detected_categories
  4. Trạng thái các module chưa chạy được (SigLIP, Depth Estimation):
       - Báo SKIP kèm lý do thay vì làm test fail

Cách chạy:
    python checkprogress.py                # chạy đầy đủ, bao gồm Step 1
    python checkprogress.py --skip-step1   # bỏ qua chạy lại Step 1, dùng ket_qua.json có sẵn

Kết quả: in PASS / FAIL / SKIP cho từng hạng mục và trả exit code 1 nếu có FAIL.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Callable, List, Tuple

ROOT_DIR = Path(__file__).resolve().parent
STEP1_DIR = ROOT_DIR / "room and furniture segmentation(step 1)"
STEP1_SCRIPT = STEP1_DIR / "test.py"
STEP1_OUT_DIR = STEP1_DIR / "ket_qua_test"
STEP1_JSON = STEP1_OUT_DIR / "ket_qua.json"
CATALOG_PATH = ROOT_DIR / "furniture_data.csv"
DEPTH_RESULTS_DIR = ROOT_DIR / "Depth_Estimation" / "results"

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(STEP1_DIR) not in sys.path:
    sys.path.insert(0, str(STEP1_DIR))

VALID_EXT = (".jpg", ".jpeg", ".png", ".webp", ".avif")

# Lưu kết quả từng bước để các bước sau tái sử dụng
STEP1_RESULTS: List[dict] = []
FILTERED_FULL = None
FILTERED_PARTIAL = None

_results: List[Tuple[str, str, str]] = []


def record(status: str, name: str, detail: str = "") -> None:
    _results.append((status, name, detail))
    icon = {"PASS": "[PASS]", "FAIL": "[FAIL]", "SKIP": "[SKIP]"}.get(status, "[INFO]")
    print(f"{icon} {name}" + (f" - {detail}" if detail else ""))


def run_case(name: str, func: Callable[[], str]) -> None:
    try:
        detail = func()
        if isinstance(detail, tuple) and len(detail) == 2 and detail[0] in {"PASS", "SKIP"}:
            record(detail[0], name, detail[1])
        else:
            record("PASS", name, detail or "")
    except AssertionError as exc:
        record("FAIL", name, str(exc))
    except Exception as exc:  # noqa: BLE001 - hiển thị mọi lỗi để dễ debug
        record("FAIL", name, f"{type(exc).__name__}: {exc}")


def assert_true(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


# ================= 1. STEP 1: SEGMENTATION =================

def run_step1_script() -> str:
    assert_true(STEP1_SCRIPT.is_file(), f"Không tìm thấy script: {STEP1_SCRIPT}")
    proc = subprocess.run(
        [sys.executable, str(STEP1_SCRIPT)],
        cwd=str(STEP1_DIR),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        raise AssertionError(
            "test.py chạy thất bại:\n"
            f"STDOUT:\n{proc.stdout[-2000:]}\n"
            f"STDERR:\n{proc.stderr[-2000:]}"
        )
    assert_true(STEP1_JSON.is_file(), f"Không thấy file kết quả: {STEP1_JSON}")
    load_step1_results()
    return f"Đã xử lý {len(STEP1_RESULTS)} ảnh"


def load_step1_results() -> None:
    global STEP1_RESULTS
    assert_true(STEP1_JSON.is_file(), f"Không thấy file kết quả: {STEP1_JSON}")
    STEP1_RESULTS = json.loads(STEP1_JSON.read_text(encoding="utf-8"))
    assert_true(isinstance(STEP1_RESULTS, list) and STEP1_RESULTS, "ket_qua.json rỗng hoặc sai định dạng")


def validate_step1_results() -> str:
    images = sorted(p for p in (STEP1_DIR / "anh_test").iterdir() if p.suffix.lower() in VALID_EXT)
    assert_true(len(STEP1_RESULTS) == len(images), f"Số kết quả ({len(STEP1_RESULTS)}) != số ảnh ({len(images)})")

    required_keys = {"anh", "phong", "do_tin_cay_phong", "so_noi_that", "chi_tiet", "danh_sach"}
    total_items = 0
    for rec in STEP1_RESULTS:
        assert_true(required_keys.issubset(rec.keys()), f"Thiếu key trong kết quả của {rec.get('anh')}")
        assert_true(rec["so_noi_that"] == len(rec["danh_sach"]), f"so_noi_that sai ở {rec['anh']}")

        # Ảnh mask phải tồn tại (luôn lưu .jpg)
        out_img = STEP1_OUT_DIR / f"{Path(rec['anh']).stem}.jpg"
        assert_true(out_img.is_file(), f"Thiếu ảnh kết quả: {out_img.name}")

        # Thứ tự từ trái qua phải theo tâm X (bbox lưu 1 chữ số thập phân nên cho phép lệch 0.1)
        centers = [((it["bbox"][0] + it["bbox"][2]) / 2) for it in rec["danh_sach"]]
        assert_true(
            all(b >= a - 0.1 for a, b in zip(centers, centers[1:])),
            f"Danh sách chưa sắp xếp trái->phải ở {rec['anh']}",
        )

        # Các món trùng loại phải được đánh số 1..n theo đúng thứ tự
        by_class: dict[str, List[str]] = {}
        for it in rec["danh_sach"]:
            by_class.setdefault(it["loai"], []).append(it["ten"])
        for loai, names in by_class.items():
            if len(names) > 1:
                expected = [f"{loai} {i}" for i in range(1, len(names) + 1)]
                assert_true(names == expected, f"Đánh số sai loại {loai} ở {rec['anh']}: {names}")

        total_items += rec["so_noi_that"]

    return f"{len(STEP1_RESULTS)} ảnh, {total_items} đối tượng"


# ================= 2. PROMPT & ACTIONS =================

def test_prompt_actions() -> str:
    from action.actions import get_standard_categories_for_room, normalize_detected_categories
    from input_prompt import (
        analyze_prompt,
        extract_budget,
        extract_style,
        parse_prompt_actions,
    )

    sample = STEP1_RESULTS[0]
    room = sample["phong"]

    # 2.1 Prompt chung chung -> full_redesign
    full = analyze_prompt(
        prompt="Thiết kế lại phòng khách phong cách tối giản, ngân sách 10 triệu",
        step1_result=sample,
    )
    assert_true(full["mode"] == "full_redesign", f"mode sai: {full['mode']}")
    assert_true(full["style"] == "Minimalist", f"style sai: {full['style']}")
    assert_true(full["budget"] == 10_000_000, f"budget sai: {full['budget']}")
    assert_true(full["actions"]["remove"] == full["detected_categories"], "remove phải bằng detected_categories")
    assert_true(full["actions"]["add"] == get_standard_categories_for_room(room), "add sai danh mục chuẩn theo phòng")
    assert_true(full["actions"]["replace"] == [], "replace phải rỗng")
    assert_true(full["actions"]["preserve"] == [], "preserve phải rỗng")

    # 2.2 Prompt chỉ định cụ thể -> partial_edit
    partial = analyze_prompt(
        prompt="Giữ lại sofa, đổi bàn trà và đèn, thêm cây trang trí, bỏ ghế cũ, ngân sách 5 triệu",
        detected_categories=["Sofa", "Table", "Lamp", "Chair#Stool"],
        room_type="phong_khach",
    )
    assert_true(partial["mode"] == "partial_edit", f"mode sai: {partial['mode']}")
    assert_true(partial["budget"] == 5_000_000, f"budget sai: {partial['budget']}")
    assert_true(partial["actions"]["preserve"] == ["sofa"], f"preserve sai: {partial['actions']['preserve']}")
    assert_true(partial["actions"]["replace"] == ["coffee_table", "lamp"], f"replace sai: {partial['actions']['replace']}")
    assert_true(partial["actions"]["add"] == ["decor"], f"add sai: {partial['actions']['add']}")
    assert_true(partial["actions"]["remove"] == ["chair"], f"remove sai: {partial['actions']['remove']}")
    assert_true(partial["detected_categories"] == ["sofa", "coffee_table", "lamp", "chair"], "detected_categories chưa chuẩn hóa")

    # 2.3 Hành vi biên: budget nhỏ, style bị phủ định, mệnh đề chỉ có danh mục
    assert_true(extract_budget("ngân sách 50000") == 50_000, "budget 50000 bị bỏ qua")
    assert_true(extract_style("không minimalist") is None, "style bị phủ định vẫn bị nhận")
    assert_true(
        parse_prompt_actions("Giữ lại sofa, đèn")["preserve"] == ["sofa"],
        "mệnh đề chỉ có danh mục không được kế thừa hành động trước",
    )
    assert_true(
        normalize_detected_categories(["Bed", "Door", "Curtain", "Table"]) == ["coffee_table"],
        "Bed/Door/Curtain phải bị loại bỏ khi chuẩn hóa",
    )

    return "full_redesign + partial_edit đều đúng"


# ================= 3. STEP 2: HARD FILTER =================

def test_hard_filter() -> str:
    global FILTERED_FULL, FILTERED_PARTIAL

    from hard_filter import hard_filter_furniture, load_furniture
    from input_prompt import analyze_prompt

    df = load_furniture(str(CATALOG_PATH))
    assert_true(len(df) > 0, "Catalog rỗng")

    sample = STEP1_RESULTS[0]

    # 3.1 full_redesign: budget + add/remove
    full = analyze_prompt(
        prompt="Thiết kế lại phòng khách phong cách tối giản, ngân sách 10 triệu",
        step1_result=sample,
    )
    FILTERED_FULL = hard_filter_furniture(
        df=df,
        budget=full["budget"],
        actions=full["actions"],
        detected_categories=full["detected_categories"],
    )
    allowed_full = {c.lower() for c in full["actions"]["add"]}
    assert_true(len(FILTERED_FULL) > 0, "full_redesign lọc ra 0 sản phẩm")
    assert_true((FILTERED_FULL["Price_vnd"] <= full["budget"]).all(), "Có sản phẩm vượt budget")
    assert_true(
        set(FILTERED_FULL["Category"].str.lower()).issubset(allowed_full),
        f"Danh mục ngoài add: {sorted(set(FILTERED_FULL['Category'].str.lower()) - allowed_full)}",
    )

    # 3.2 partial_edit: chỉ lọc theo add + replace
    partial = analyze_prompt(
        prompt="Giữ lại sofa, đổi bàn trà và đèn, thêm cây trang trí, bỏ ghế cũ, ngân sách 5 triệu",
        detected_categories=[it["loai"] for it in sample["danh_sach"]],
        room_type=sample["phong"],
    )
    FILTERED_PARTIAL = hard_filter_furniture(
        df=df,
        budget=partial["budget"],
        actions=partial["actions"],
        detected_categories=partial["detected_categories"],
    )
    allowed_partial = {c.lower() for c in partial["actions"]["add"] + partial["actions"]["replace"]}
    assert_true(len(FILTERED_PARTIAL) > 0, "partial_edit lọc ra 0 sản phẩm")
    assert_true((FILTERED_PARTIAL["Price_vnd"] <= partial["budget"]).all(), "Có sản phẩm vượt budget")
    assert_true(
        set(FILTERED_PARTIAL["Category"].str.lower()).issubset(allowed_partial),
        f"Danh mục ngoài add/replace: {sorted(set(FILTERED_PARTIAL['Category'].str.lower()) - allowed_partial)}",
    )

    return (
        f"full_redesign: {len(FILTERED_FULL)} sản phẩm | "
        f"partial_edit: {len(FILTERED_PARTIAL)} sản phẩm"
    )


# ================= 4. MODULE CHƯA CHẠY ĐƯỢC / ARTIFACT CÓ SẴN =================

def test_dependency_status() -> Tuple[str, str]:
    import importlib.util

    missing = []
    for module, purpose in [
        ("open_clip", "Step 2 - SigLIP matching/ranking"),
        ("transformers", "Depth Estimation - Depth Anything V2"),
    ]:
        if importlib.util.find_spec(module) is None:
            missing.append(f"{module} ({purpose})")

    if missing:
        return "SKIP", "Chưa cài: " + "; ".join(missing)
    return "PASS", "Đủ dependency cho SigLIP và Depth Estimation"


def test_depth_artifacts() -> str:
    if not DEPTH_RESULTS_DIR.is_dir():
        return "Không có thư mục kết quả Depth Estimation"

    metas = list(DEPTH_RESULTS_DIR.glob("*_metadata.json"))
    depth_pngs = list(DEPTH_RESULTS_DIR.glob("*_depth.png"))
    assert_true(bool(metas), "Không có metadata depth nào")
    assert_true(len(metas) == len(depth_pngs), f"Số metadata ({len(metas)}) != số depth png ({len(depth_pngs)})")

    sample = json.loads(metas[0].read_text(encoding="utf-8"))
    for key in ("image_id", "model", "depth_map_path", "depth_visual_path", "status"):
        assert_true(key in sample, f"Metadata thiếu key: {key}")

    return f"{len(metas)} bộ kết quả depth có sẵn (chỉ đọc artifact, không chạy lại model)"


# ================= MAIN =================

def main() -> int:
    parser = argparse.ArgumentParser(description="Test nhanh các chức năng hiện có của InteriorAI")
    parser.add_argument(
        "--skip-step1",
        action="store_true",
        help="Không chạy lại test.py, dùng ket_qua.json có sẵn",
    )
    args = parser.parse_args()

    print("=" * 70)
    print("INTERIORAI - TEST NHỮNG CHỨC NĂNG HIỆN CÓ")
    print("=" * 70)

    # Luôn nạp kết quả Step 1 trước để các bước sau dùng
    if args.skip_step1:
        run_case("Step 1: nạp kết quả có sẵn", lambda: (load_step1_results(), f"{len(STEP1_RESULTS)} ảnh")[1])
    else:
        run_case("Step 1: chạy segmentation (test.py)", run_step1_script)
        if not STEP1_RESULTS:
            run_case("Step 1: nạp kết quả", lambda: (load_step1_results(), f"{len(STEP1_RESULTS)} ảnh")[1])

    if STEP1_RESULTS:
        run_case("Step 1: kiểm tra JSON + đánh số đối tượng", validate_step1_results)
        run_case("Prompt & Actions: full_redesign / partial_edit", test_prompt_actions)
        run_case("Step 2: hard filter theo budget + actions", test_hard_filter)
    else:
        record("SKIP", "Các bước sau", "Không có kết quả Step 1")

    run_case("Dependency cho SigLIP / Depth", test_dependency_status)
    run_case("Artifact Depth Estimation có sẵn", test_depth_artifacts)

    total = len(_results)
    passed = sum(1 for s, _, _ in _results if s == "PASS")
    failed = sum(1 for s, _, _ in _results if s == "FAIL")
    skipped = sum(1 for s, _, _ in _results if s == "SKIP")

    print("-" * 70)
    print(f"TỔNG KẾT: {passed}/{total} PASS | {failed} FAIL | {skipped} SKIP")

    if failed:
        print("Các hạng mục FAIL:")
        for status, name, detail in _results:
            if status == "FAIL":
                print(f"  - {name}: {detail}")
        return 1

    print("Tất cả chức năng hiện có đều hoạt động bình thường.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
