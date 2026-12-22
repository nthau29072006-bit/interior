from typing import Any


def rank_candidates(
    scored_items: list[dict[str, Any]],
    top_k: int = 3,
    preferred_style: str = "",
    preferred_colors: list[str] | None = None,
) -> list[dict[str, Any]]:
    if not scored_items:
        return []

    style_q = preferred_style.strip().lower()
    colors_q = [c.strip().lower() for c in (preferred_colors or []) if c.strip()]

    ranked: list[dict[str, Any]] = []
    for entry in scored_items:
        item = entry.get("item") or {}
        base_score = float(entry.get("clip_score", 0.0))
        bonus = 0.0

        item_blob = " ".join(str(v).lower() for v in item.values() if v is not None)
        if style_q and style_q in item_blob:
            bonus += 0.03
        for col in colors_q:
            if col in item_blob:
                bonus += 0.01

        final_score = round(base_score + bonus, 6)
        ranked.append({
            **entry,
            "bonus_score": round(bonus, 6),
            "final_score": final_score,
        })

    ranked.sort(key=lambda x: x["final_score"], reverse=True)
    for rank_idx, rec in enumerate(ranked[:top_k], start=1):
        rec["rank"] = rank_idx
    return ranked[:top_k]