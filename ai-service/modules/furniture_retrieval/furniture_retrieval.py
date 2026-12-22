from pathlib import Path
from typing import Any

import pandas as pd

from modules.furniture_retrieval.ranking import rank_candidates
from modules.furniture_retrieval.siglip_matcher import SigLIPMatcher, _pick_col


def load_locked_catalog(catalog_source: str | Path | pd.DataFrame) -> pd.DataFrame:
    if isinstance(catalog_source, pd.DataFrame):
        return catalog_source.copy()
    path = Path(catalog_source)
    if not path.exists():
        raise FileNotFoundError(f"Catalog file not found: {path}")
    if path.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    return pd.read_csv(path)


class FurnitureRetrieval:
    def __init__(
        self,
        matcher: SigLIPMatcher | None = None,
        catalog_base_dir: str | Path | None = None,
    ) -> None:
        self.matcher = matcher or SigLIPMatcher()
        self.catalog_base_dir = Path(catalog_base_dir) if catalog_base_dir else None

    def _filter_by_category(self, df: pd.DataFrame, category: str) -> pd.DataFrame:
        if df.empty or not category:
            return df
        cat_col = _pick_col(df, ["category", "type", "class", "label", "product_type"])
        if not cat_col:
            return df
        target_space = category.strip().lower().replace("_", " ")
        target_slug = category.strip().lower().replace(" ", "_")

        mask = df[cat_col].astype(str).str.lower().apply(
            lambda v: target_space in v.replace("_", " ") or target_slug in v.replace(" ", "_")
        )
        return df[mask]

    def retrieve(
        self,
        missing_items: list[dict[str, Any]],
        catalog: str | Path | pd.DataFrame = "furniture_data.csv",
        room_type: str = "",
        design_context: dict[str, Any] | None = None,
        top_k: int = 3,
    ) -> dict[str, list[dict[str, Any]]]:
        catalog_df = load_locked_catalog(catalog)
        if catalog_df.empty:
            return {}

        ctx = design_context or {}
        style = str(ctx.get("style") or "")
        colors = list(ctx.get("colors") or [])
        materials = list(ctx.get("materials") or [])
        notes = str(ctx.get("prompt_notes") or ctx.get("layout_notes") or "")

        results: dict[str, list[dict[str, Any]]] = {}
        for miss in missing_items:
            cat = str(
                miss.get("category") if isinstance(miss, dict) else getattr(miss, "category", "")
            ).strip()
            if not cat:
                continue

            pool_df = self._filter_by_category(catalog_df, cat)
            query_text = self.matcher.build_query_text(
                category=cat,
                room_type=room_type,
                style=style,
                colors=colors,
                materials=materials,
                notes=notes,
            )
            scored = self.matcher.score_candidates(
                candidates_df=pool_df,
                query_text=query_text,
                base_dir=self.catalog_base_dir,
            )
            ranked = rank_candidates(
                scored_items=scored,
                top_k=top_k,
                preferred_style=style,
                preferred_colors=colors,
            )
            results[cat] = ranked

        return results



#  trả lại kết quả là 1 list
    def retrieve_as_list(
        self,
        missing_items: list[dict[str, Any]],
        catalog: str | Path | pd.DataFrame = "furniture_data.csv",
        room_type: str = "",
        design_context: dict[str, Any] | None = None,
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        grouped = self.retrieve(
            missing_items=missing_items,
            catalog=catalog,
            room_type=room_type,
            design_context=design_context,
            top_k=top_k,
        )
        flat_list: list[dict[str, Any]] = []
        for cat, items in grouped.items():
            for entry in items:
                flat_list.append({
                    "category": cat,
                    "rank": entry["rank"],
                    "final_score": entry["final_score"],
                    "clip_score": entry["clip_score"],
                    "bonus_score": entry["bonus_score"],
                    "item": entry["item"],
                })
        return flat_list