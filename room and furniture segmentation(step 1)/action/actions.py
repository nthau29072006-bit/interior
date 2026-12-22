import re
from typing import Any, Dict, Iterable, List, Optional

# Chuẩn hóa tên danh mục từ Step 1 (YOLO) và từ khóa prompt về chuẩn catalog Step 2
# Catalog hiện tại (furniture_data.csv) gồm:
#   decor, lamp, sofa, chair, coffee_table, storage
CATEGORY_ALIAS_MAP: Dict[str, str] = {
   # --- Nhãn gốc từ YOLO furniture.pt ---
    "cabinet#shelf": "storage",
    "table": "coffee_table",
    "chair#stool": "chair",
    "lamp": "lamp",
    "sofa": "sofa",
    "decoration": "decor",
    "plant": "decor",
    "door": "door",
    "bed": "bed",
    "curtain": "curtain",
    "home-appliance": "home_appliance",

    # --- Biến thể tiếng Anh / catalog ---
    "storage": "storage",
    "cabinet": "storage",
    "shelf": "storage",
    "tv_stand": "storage",
    "bookshelf": "storage",
    "coffee_table": "coffee_table",
    "coffee table": "coffee_table",
    "dining_table": "coffee_table",
    "side_table": "coffee_table",
    "chair": "chair",
    "stool": "chair",
    "armchair": "sofa",
    "couch": "sofa",
    "lighting": "lamp",
    "light": "lamp",
    "floor_lamp": "lamp",
    "table_lamp": "lamp",
    "ceiling_lamp": "lamp",
    "decor": "decor",
    "painting": "decor",
    "artwork": "decor",
    "home_appliance": "",
    "appliance": "",

    # --- Biến thể tiếng Việt ---
    "ghế sofa": "sofa",
    "bộ sofa": "sofa",
    "ghế bành": "sofa",
    "sofa": "sofa",
    "bàn trà": "coffee_table",
    "bàn cafe": "coffee_table",
    "bàn cà phê": "coffee_table",
    "bàn ăn": "coffee_table",
    "bàn làm việc": "coffee_table",
    "bàn": "coffee_table",
    "ghế đôn": "chair",
    "ghế ăn": "chair",
    "ghế tựa": "chair",
    "ghế": "chair",
    "đèn bàn": "lamp",
    "đèn ngủ": "lamp",
    "đèn trần": "lamp",
    "đèn cây": "lamp",
    "đèn trang trí": "lamp",
    "đèn": "lamp",
    "tủ tivi": "storage",
    "kệ tivi": "storage",
    "tủ sách": "storage",
    "kệ sách": "storage",
    "tủ quần áo": "storage",
    "tủ": "storage",
    "kệ": "storage",
    "đồ trang trí": "decor",
    "cây cảnh": "decor",
    "chậu cây": "decor",
    "cây": "decor",
    "tranh": "decor",
    "trang trí": "decor",
    "giường ngủ": "",
    "giường": "",
    "rèm cửa": "",
    "rèm": "",
    "cửa": "",
    "tivi": "",
    "tv": "",
    "tủ lạnh": "",
    "máy lạnh": "",
    "điều hòa": "",
    "giường ngủ": "bed",
    "giường": "bed",
    "rèm cửa": "curtain",
    "rèm": "curtain",
    "cửa": "door",
    "tivi": "home_appliance",
    "tv": "home_appliance",
    "tủ lạnh": "home_appliance",
    "máy lạnh": "home_appliance",
    "điều hòa": "home_appliance",
}

# Danh mục chuẩn theo từng loại phòng (khớp nhãn room.pt và tên tiếng Anh)
ROOM_STANDARD_CATEGORIES: Dict[str, List[str]] = {
    "phong_khach": ["sofa", "coffee_table", "chair", "lamp", "storage", "decor"],
    "living_room": ["sofa", "coffee_table", "chair", "lamp", "storage", "decor"],
    "phong_ngu": ["lamp", "storage", "chair", "decor"],
    "bedroom": ["lamp", "storage", "chair", "decor"],
    "bep": ["coffee_table", "chair", "storage", "lamp", "decor"],
    "kitchen": ["coffee_table", "chair", "storage", "lamp", "decor"],
    "phong_an": ["coffee_table", "chair", "lamp", "storage", "decor"],
    "dining_room": ["coffee_table", "chair", "lamp", "storage", "decor"],
    "phong_tam": ["storage", "lamp", "decor"],
    "bathroom": ["storage", "lamp", "decor"],
}

DEFAULT_STANDARD_CATEGORIES: List[str] = ["sofa", "coffee_table", "chair", "lamp", "decor"]


def normalize_category(raw_name: str) -> str:
    """Chuẩn hóa tên danh mục (kể cả tên đã đánh số như 'Sofa 1') qua CATEGORY_ALIAS_MAP."""
    cleaned = str(raw_name or "").strip().lower()
    if not cleaned:
        return ""

    # Bỏ số thứ tự ở cuối (vd: 'sofa 1', 'chair#stool 2') nếu có
    cleaned_no_idx = re.sub(r"\s+\d+$", "", cleaned).strip()

    if cleaned in CATEGORY_ALIAS_MAP:
        return CATEGORY_ALIAS_MAP[cleaned]
    if cleaned_no_idx in CATEGORY_ALIAS_MAP:
        return CATEGORY_ALIAS_MAP[cleaned_no_idx]

    return cleaned_no_idx.replace("-", "_").replace(" ", "_")


def _deduplicate_keep_order(items: Iterable[str]) -> List[str]:
    result: List[str] = []
    seen = set()
    for item in items:
        val = str(item or "").strip()
        if not val:
            continue
        key = val.lower()
        if key not in seen:
            seen.add(key)
            result.append(val)
    return result


def normalize_detected_categories(raw_categories: Iterable[str]) -> List[str]:
    """Chuẩn hóa danh sách danh mục phát hiện trên ảnh gốc và loại bỏ trùng lặp."""
    normalized = [normalize_category(cat) for cat in (raw_categories or [])]
    return _deduplicate_keep_order(normalized)


def extract_detected_categories(step1_result: Dict[str, Any]) -> List[str]:
    """
    Trích xuất và chuẩn hóa `detected_categories` từ 1 phần tử kết quả Step 1 (ket_qua.json).
    Hỗ trợ đọc từ `chi_tiet` (dict) hoặc `danh_sach` (list).
    """
    if not isinstance(step1_result, dict):
        return []

    raw_items: List[str] = []
    chi_tiet = step1_result.get("chi_tiet")
    if isinstance(chi_tiet, dict) and chi_tiet:
        raw_items.extend(chi_tiet.keys())
    else:
        for obj in step1_result.get("danh_sach") or []:
            if isinstance(obj, dict):
                raw_name = obj.get("loai") or obj.get("ten") or ""
                if raw_name:
                    raw_items.append(str(raw_name))

    return normalize_detected_categories(raw_items)


def get_standard_categories_for_room(room_type: Optional[str]) -> List[str]:
    """Lấy danh mục nội thất chuẩn theo loại phòng."""
    key = str(room_type or "").strip().lower().replace(" ", "_")
    return list(ROOM_STANDARD_CATEGORIES.get(key, DEFAULT_STANDARD_CATEGORIES))


def build_actions(
    mode: str,
    room_type: Optional[str] = None,
    detected_categories: Optional[Iterable[str]] = None,
    parsed_actions: Optional[Dict[str, Iterable[str]]] = None,
) -> Dict[str, List[str]]:
    """
    Tạo bảng phân nhóm hành động `actions` gồm 4 nhóm:
      - add: danh mục cần thêm mới
      - replace: danh mục cần thay thế
      - preserve: danh mục giữ nguyên
      - remove: danh mục xóa bỏ

    Quy tắc:
      - mode == 'full_redesign':
          + remove: toàn bộ detected_categories (đã chuẩn hóa)
          + add: danh mục chuẩn theo phòng
          + replace, preserve: rỗng []
      - mode == 'partial_edit':
          + giữ các nhóm add, replace, preserve, remove đã bóc tách từ prompt (đã chuẩn hóa)
    """
    normalized_detected = normalize_detected_categories(detected_categories or [])

    if mode == "full_redesign":
        return {
            "add": get_standard_categories_for_room(room_type),
            "replace": [],
            "preserve": [],
            "remove": normalized_detected,
        }

    parsed = parsed_actions or {}
    add_list = normalize_detected_categories(parsed.get("add") or [])
    replace_list = normalize_detected_categories(parsed.get("replace") or [])
    preserve_list = normalize_detected_categories(parsed.get("preserve") or [])
    remove_list = normalize_detected_categories(parsed.get("remove") or [])

    # Loại xung đột giữa các nhóm theo độ ưu tiên: remove > replace > preserve
    remove_set = set(remove_list)
    replace_list = [c for c in replace_list if c not in remove_set]
    replace_set = set(replace_list)
    preserve_list = [c for c in preserve_list if c not in remove_set and c not in replace_set]

    return {
        "add": add_list,
        "replace": replace_list,
        "preserve": preserve_list,
        "remove": remove_list,
    }
