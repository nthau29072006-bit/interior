from pathlib import Path
import sys
from typing import Any, Dict, Iterable, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent
AI_SERVICE_DIR = ROOT_DIR / "ai-service"
if AI_SERVICE_DIR.exists() and str(AI_SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(AI_SERVICE_DIR))

from hard_filter import (
    hard_filter_furniture,
    load_furniture,
    resolve_target_categories,
)
from modules.furniture_retrieval import FurnitureRetrieval
from modules.furniture_retrieval.budget_parser import extract_budget_from_prompt
from modules.furniture_retrieval.budget_selector import select_within_budget


def split_ranked_candidates(
    ranked_candidates: List[Dict[str, Any]],
) -> Tuple[
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    Dict[str, List[Dict[str, Any]]],
]:
    top1_items: List[Dict[str, Any]] = []
    fallback_items: List[Dict[str, Any]] = []
    candidates_by_category: Dict[str, List[Dict[str, Any]]] = {}

    for candidate in ranked_candidates:
        category = str(candidate.get("category") or "").strip()
        if category:
            candidates_by_category.setdefault(category, []).append(candidate)

        rank = candidate.get("rank")
        if rank == 1:
            top1_items.append(candidate)
        elif rank in (2, 3):
            fallback_items.append(candidate)

    return top1_items, fallback_items, candidates_by_category


def run_step2_selection(
    prompt: str,
    style: Optional[str] = None,
    budget: Optional[int] = None,
    room_type: str = "",
    colors: Optional[List[str]] = None,
    materials: Optional[List[str]] = None,
    target_categories: Optional[Iterable[str]] = None,
    actions: Optional[Dict[str, Iterable[str]]] = None,
    detected_categories: Optional[Iterable[str]] = None,
    excluded_ids: Optional[Iterable[str]] = None,
    catalog_path: str = "furniture_data.csv",
    catalog_base_dir: Optional[Path] = None,
    top_k_per_category: int = 3,
    max_items: Optional[int] = None,
    one_per_category: bool = True,
    unlimited_categories: Iterable[str] = ("decor",),
    retriever: Optional[FurnitureRetrieval] = None,
    missing_items: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    effective_budget = budget if budget is not None else extract_budget_from_prompt(prompt)

    if missing_items is not None:
        items_to_retrieve = []
        for item in missing_items:
            category = str(item.get("category") or "").strip()
            if category:
                items_to_retrieve.append({**item, "category": category})
        effective_actions: Optional[Dict[str, Iterable[str]]] = {
            "add": [item["category"] for item in items_to_retrieve]
        }
        effective_detected_categories = None
    else:
        effective_actions = actions
        if effective_actions is None and target_categories is not None:
            effective_actions = {"add": [str(c).strip() for c in target_categories if str(c).strip()]}
        resolved_cats = resolve_target_categories(
            actions=effective_actions,
            detected_categories=detected_categories,
        )
        items_to_retrieve = [{"category": str(cat).strip()} for cat in resolved_cats if str(cat).strip()]
        effective_detected_categories = detected_categories

    df = load_furniture(catalog_path)
    filtered_df = hard_filter_furniture(
        df=df,
        budget=effective_budget,
        actions=effective_actions,
        detected_categories=effective_detected_categories,
        excluded_ids=excluded_ids,
    )

    design_context: Dict[str, Any] = {
        "style": style or "",
        "colors": list(colors or []),
        "materials": list(materials or []),
        "prompt_notes": prompt,
    }

    ranked_candidates: List[Dict[str, Any]] = []
    if items_to_retrieve and not filtered_df.empty:
        base_dir = catalog_base_dir if catalog_base_dir is not None else ROOT_DIR
        matcher_engine = retriever or FurnitureRetrieval(catalog_base_dir=base_dir)
        ranked_candidates = matcher_engine.retrieve_as_list(
            missing_items=items_to_retrieve,
            catalog=filtered_df,
            room_type=room_type,
            design_context=design_context,
            top_k=min(top_k_per_category, 3),
        )

    top1_items, fallback_items, ranked_candidates_by_category = split_ranked_candidates(
        ranked_candidates
    )

    selection = select_within_budget(
        ranked_candidates=top1_items,
        budget=None,
        max_items=max_items,
        one_per_category=one_per_category,
        unlimited_categories=unlimited_categories,
    )
    selection["remaining_budget"] = (
        None
        if effective_budget is None
        else int(effective_budget) - selection["total_cost"]
    )
    status = (
        "ready_for_evaluation"
        if selection["selected"]
        else "no_candidates"
        if not ranked_candidates
        else "no_items_selected"
    )

    return {
        "budget": effective_budget,
        "filtered_count": len(filtered_df),
        "ranked_candidates": ranked_candidates,
        "ranked_candidates_by_category": ranked_candidates_by_category,
        "selected_items": selection["selected"],
        "fallback_items": fallback_items,
        "status": status,
        **selection,
    }