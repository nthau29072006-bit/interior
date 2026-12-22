from pathlib import Path
from typing import Dict, Iterable, List, Optional
import pandas as pd


def load_furniture(csv_path: str = "furniture_data.csv") -> pd.DataFrame:
    """Đọc dữ liệu sản phẩm từ furniture_data.csv và chuẩn hóa kiểu dữ liệu cơ bản."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file: {csv_path}")

    df = pd.read_csv(path)

    df["Price_vnd"] = pd.to_numeric(df["Price_vnd"], errors="coerce")
    df = df.dropna(subset=["Price_vnd"]).copy()
    df["Price_vnd"] = df["Price_vnd"].astype(int)

    for col in ["Product_id", "Name", "Category", "style"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    return df


def resolve_target_categories(
    actions: Optional[Dict[str, Iterable[str]]] = None,
    detected_categories: Optional[Iterable[str]] = None,
) -> List[str]:
    """
    Xác định danh sách Category cần tìm sản phẩm mới từ catalog:
    - Ưu tiên lấy từ nhóm 'add' và 'replace'.
    - Nếu không có prompt / cả 'add' và 'replace' đều rỗng: tự động lấy từ
      'detected_categories' (nội thất có sẵn trong phòng) để thay thế.
    - Nếu cả hai đều rỗng: trả về [] (nghĩa là lọc toàn bộ danh mục theo ngân sách).
    """
    actions = actions or {}
    add_items = [str(x).strip() for x in (actions.get("add") or []) if str(x).strip()]
    replace_items = [str(x).strip() for x in (actions.get("replace") or []) if str(x).strip()]

    categories: List[str] = []
    for item in replace_items + add_items:
        if item.lower() not in {c.lower() for c in categories}:
            categories.append(item)

    # Trường hợp prompt không ghi gì -> tự động coi nội thất có sẵn là cần thay thế
    if not categories and detected_categories:
        for item in detected_categories:
            cleaned = str(item).strip()
            if cleaned and cleaned.lower() not in {c.lower() for c in categories}:
                categories.append(cleaned)

    return categories


def hard_filter_furniture(
    df: pd.DataFrame,
    budget: Optional[int] = None,
    actions: Optional[Dict[str, Iterable[str]]] = None,
    detected_categories: Optional[Iterable[str]] = None,
    excluded_ids: Optional[Iterable[str]] = None,
) -> pd.DataFrame:
    """
    Lọc cứng sản phẩm nội thất theo:
    - budget: mức giá tối đa cho phép (Price_vnd <= budget)
    - actions: dict chứa {'add', 'remove', 'replace', 'preserve'}
    - detected_categories: danh sách loại nội thất có sẵn trong ảnh phòng (dùng khi prompt rỗng)
    - excluded_ids: danh sách Product_id đã thử trước đó (dùng khi chạy vòng lặp đổi món)
    """
    result = df.copy()

    # 1. Lọc theo ngân sách
    if budget is not None:
        result = result[result["Price_vnd"] <= int(budget)]

    # 2. Lọc theo danh mục đồ mới cần tìm
    target_categories = resolve_target_categories(
        actions=actions,
        detected_categories=detected_categories,
    )
    if target_categories:
        allowed_cats = {c.lower() for c in target_categories}
        result = result[result["Category"].str.lower().isin(allowed_cats)]

    # 3. Loại trừ các ID đã dùng trước đó
    if excluded_ids:
        excluded_set = {str(item_id).strip() for item_id in excluded_ids}
        result = result[~result["Product_id"].isin(excluded_set)]

    return result.reset_index(drop=True)


if __name__ == "__main__":
    furniture_df = load_furniture("furniture_data.csv")
    print(f"Tổng số sản phẩm: {len(furniture_df)}")

    res = hard_filter_furniture(furniture_df, budget=7_000_000)
    print(res[["Product_id", "Name", "Category", "Price_vnd", "style"]])