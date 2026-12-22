from typing import Any, Dict, Iterable, List, Optional


def _extract_price(item: Dict[str, Any], price_col: str = "Price_vnd") -> Optional[int]:
    raw = item.get(price_col)
    if raw is None:
        return None
    try:
        if isinstance(raw, (int, float)):
            return int(round(raw))
        cleaned = "".join(ch for ch in str(raw) if ch.isdigit() or ch == "-")
        if not cleaned or cleaned == "-":
            return None
        return int(cleaned)
    except (ValueError, TypeError):
        return None


def _extract_product_id(item: Dict[str, Any], id_col: str = "Product_id") -> Optional[str]:
    for key in (id_col, "product_id", "id", "ID"):
        if key in item and item[key] is not None:
            val = str(item[key]).strip()
            if val:
                return val
    return None


def select_within_budget(
    ranked_candidates: List[Dict[str, Any]],
    budget: Optional[int],
    price_col: str = "Price_vnd",
    id_col: str = "Product_id",
    max_items: Optional[int] = None,
    one_per_category: bool = True,
    unlimited_categories: Iterable[str] = ("decor",),
) -> Dict[str, Any]:
    """
    Duyệt danh sách candidate theo final_score giảm dần và chọn món không vượt budget.
    Khi one_per_category=True, các danh mục trong unlimited_categories (mặc định 'decor')
    vẫn có thể chọn nhiều món miễn còn ngân sách.
    """
    if not ranked_candidates:
        return {
            "selected": [],
            "skipped": [],
            "total_cost": 0,
            "remaining_budget": None if budget is None else max(0, int(budget)),
        }

    has_budget_limit = budget is not None
    remaining_budget: Optional[int] = max(0, int(budget)) if has_budget_limit else None

    if has_budget_limit and remaining_budget == 0:
        return {
            "selected": [],
            "skipped": ranked_candidates,
            "total_cost": 0,
            "remaining_budget": 0,
        }

    unlimited_set = {
        str(c).strip().lower()
        for c in (unlimited_categories or ())
        if str(c).strip()
    }

    sorted_cands = sorted(
        ranked_candidates,
        key=lambda x: float(x.get("final_score", 0.0)),
        reverse=True,
    )

    total_cost = 0
    selected: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    used_categories: set[str] = set()
    used_ids: set[str] = set()

    for cand in sorted_cands:
        if max_items is not None and len(selected) >= max_items:
            skipped.append(cand)
            continue

        item = cand.get("item") or {}
        price = _extract_price(item, price_col=price_col)
        if price is None or price < 0:
            skipped.append(cand)
            continue

        prod_id = _extract_product_id(item, id_col=id_col)
        if prod_id and prod_id in used_ids:
            skipped.append(cand)
            continue

        cat = str(cand.get("category") or item.get("Category") or "").strip().lower()
        is_unlimited_cat = bool(cat and cat in unlimited_set)

        if one_per_category and not is_unlimited_cat and cat and cat in used_categories:
            skipped.append(cand)
            continue

        if not has_budget_limit or (remaining_budget is not None and price <= remaining_budget):
            selected.append({
                **cand,
                "price_vnd": price,
            })
            total_cost += price
            if remaining_budget is not None:
                remaining_budget -= price
            if cat and not is_unlimited_cat:
                used_categories.add(cat)
            if prod_id:
                used_ids.add(prod_id)
        else:
            skipped.append(cand)

    return {
        "selected": selected,
        "skipped": skipped,
        "total_cost": total_cost,
        "remaining_budget": remaining_budget,
    }