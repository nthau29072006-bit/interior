import json
import pandas as pd

from modules.furniture_retrieval import FurnitureRetrieval


def main() -> None:
    # Tạm dùng catalog_df test; khi có kho thật thì truyền đường dẫn hoặc DataFrame của bạn m vào
    catalog_df = pd.DataFrame([
        {"id": 1, "name": "Oak Coffee Table", "category": "coffee_table", "style": "Minimalist", "color": "wood"},
        {"id": 2, "name": "White Floor Lamp", "category": "floor_lamp", "style": "Minimalist", "color": "white"},
        {"id": 3, "name": "Fabric Sofa", "category": "sofa", "style": "Modern", "color": "gray"},
    ])

    fr = FurnitureRetrieval(catalog_base_dir=".")
    selected_items = fr.retrieve_as_list(
        missing_items=[{"category": "coffee_table"}, {"category": "floor_lamp"}],
        catalog=catalog_df,
        room_type="living_room",
        design_context={"style": "Minimalist", "colors": ["white", "wood"], "materials": ["oak"]},
        top_k=1,
    )

    with open("retrieved_furniture.json", "w", encoding="utf-8") as f:
        json.dump(selected_items, f, ensure_ascii=False, indent=2)

    print(json.dumps(selected_items, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()