from pathlib import Path
import csv
from collections import Counter

# Xac dinh duong dan
BASE_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = BASE_DIR / "evaluation" / "qualitative_evaluation.csv"

# Doc du lieu danh gia
with open(CSV_PATH, "r", encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)
    rows = list(reader)

print("===== QUALITATIVE EVALUATION SUMMARY =====")
print("Tong so anh trong bang:", len(rows))

# Cac tieu chi can thong ke
criteria = [
    "spatial_structure",
    "object_boundary",
    "depth_consistency"
]

for criterion in criteria:
    print(f"\n--- {criterion} ---")

    values = [
        row[criterion].strip().capitalize()
        for row in rows
        if row.get(criterion, "").strip()
    ]

    counts = Counter(values)
    total = len(values)

    for level in ["Good", "Medium", "Poor"]:
        count = counts.get(level, 0)
        percentage = count / total * 100 if total else 0

        print(
            f"{level}: {count}/{total} "
            f"({percentage:.1f}%)"
        )

# Liet ke cac truong hop that bai
print("\n===== FAILURE CASES =====")

for row in rows:
    failure = row.get("failure_cases", "").strip()

    if failure:
        print(f"{row.get('image_id', 'Unknown')}: {failure}")

print("\n===== END OF SUMMARY =====")
