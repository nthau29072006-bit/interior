from pathlib import Path
from typing import Any

import open_clip
import pandas as pd
import torch
from PIL import Image


def _pick_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    cols_lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in cols_lower:
            return cols_lower[cand.lower()]
    return None


class SigLIPMatcher:
    def __init__(
        self,
        model_name: str = "ViT-B-16-SigLIP",
        pretrained: str = "webli",
        device: str | None = None,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=self.device
        )
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.model.eval()
        self._image_feat_cache: dict[str, torch.Tensor] = {}

    def build_query_text(
        self,
        category: str,
        room_type: str = "",
        style: str = "",
        colors: list[str] | None = None,
        materials: list[str] | None = None,
        notes: str = "",
    ) -> str:
        parts = [category.replace("_", " ")]
        if style:
            parts.append(f"{style} style")
        if colors:
            parts.append(" ".join(colors))
        if materials:
            parts.append(" ".join(materials))
        if room_type:
            parts.append(f"for {room_type.replace('_', ' ')}")
        if notes:
            parts.append(notes)
        return ", ".join(p.strip() for p in parts if p and p.strip())

    def _encode_text(self, text: str) -> torch.Tensor:
        tokens = self.tokenizer([text]).to(self.device)
        with torch.no_grad():
            feat = self.model.encode_text(tokens)
            feat = feat / feat.norm(dim=-1, keepdim=True)
        return feat.squeeze(0)

    def _encode_image(self, image_path: str | None) -> torch.Tensor | None:
        if not image_path:
            return None
        p = Path(image_path)
        if not p.exists() or not p.is_file():
            return None
        key = str(p.resolve())
        if key in self._image_feat_cache:
            return self._image_feat_cache[key]

        with Image.open(key) as img:
            tensor = self.preprocess(img.convert("RGB")).unsqueeze(0).to(self.device)
        with torch.no_grad():
            feat = self.model.encode_image(tensor)
            feat = feat / feat.norm(dim=-1, keepdim=True)
        vec = feat.squeeze(0)
        self._image_feat_cache[key] = vec
        return vec

    def _row_text_description(self, row: pd.Series, df: pd.DataFrame) -> str:
        name_col = _pick_col(df, ["name", "title", "product_name", "item_name"])
        cat_col = _pick_col(df, ["category", "type", "class", "label"])
        style_col = _pick_col(df, ["style", "design_style"])
        color_col = _pick_col(df, ["color", "colors"])
        mat_col = _pick_col(df, ["material", "materials"])
        desc_col = _pick_col(df, ["description", "desc", "caption", "details"])

        pieces: list[str] = []
        for col in [name_col, cat_col, style_col, color_col, mat_col, desc_col]:
            if col and pd.notna(row[col]):
                val = str(row[col]).strip()
                if val:
                    pieces.append(val)
        return " | ".join(pieces) if pieces else "interior furniture item"

    def score_candidates(
        self,
        candidates_df: pd.DataFrame,
        query_text: str,
        base_dir: str | Path | None = None,
    ) -> list[dict[str, Any]]:
        if candidates_df.empty:
            return []

        text_query_feat = self._encode_text(query_text)
        img_col = _pick_col(
            candidates_df,
            ["image_path", "img_path", "image", "photo_path", "local_path", "file_path"],
        )
        base = Path(base_dir) if base_dir else None

        scored: list[dict[str, Any]] = []
        for idx, row in candidates_df.iterrows():
            row_dict = row.to_dict()
            desc = self._row_text_description(row, candidates_df)
            row_text_feat = self._encode_text(desc)
            text_sim = float(torch.matmul(text_query_feat, row_text_feat).item())

            img_sim = None
            if img_col and pd.notna(row[img_col]):
                raw_img = str(row[img_col]).strip()
                img_p = Path(raw_img)
                if not img_p.is_absolute() and base is not None and not img_p.exists():
                    img_p = base / raw_img
                img_feat = self._encode_image(str(img_p))
                if img_feat is not None:
                    img_sim = float(torch.matmul(text_query_feat, img_feat).item())

            clip_score = text_sim if img_sim is None else (0.5 * text_sim + 0.5 * img_sim)
            scored.append({
                "row_index": idx,
                "item": row_dict,
                "query_text": query_text,
                "text_sim": round(text_sim, 6),
                "img_sim": round(img_sim, 6) if img_sim is not None else None,
                "clip_score": round(clip_score, 6),
            })

        return scored