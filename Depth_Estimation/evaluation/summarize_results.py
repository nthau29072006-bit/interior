from pathlib import Path
import json
import csv

# Xac dinh thu muc du an
BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
CSV_PATH = RESULTS_DIR / "experiment_summary.csv"

# Tim tat ca file metadata
metadata_files = sorted(RESULTS_DIR.glob("*_metadata.json"))

rows = []

for file_path in metadata_files:
    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    rows.append({
        "image_id": data.get("image_id"),
        "input_image": data.get("input_image"),
        "width": data.get("width"),
        "height": data.get("height"),
        "depth_map_shape": str(data.get("depth_map_shape")),
        "processing_time_seconds": data.get("processing_time_seconds"),
        "status": data.get("status")
    })

# Cac cot trong bang CSV
fieldnames = [
    "image_id",
    "input_image",
    "width",
    "height",
    "depth_map_shape",
    "processing_time_seconds",
    "status"
]

# Luu bang thong ke
RESULTS_DIR.mkdir(exist_ok=True)

with open(CSV_PATH, "w", newline="", encoding="utf-8-sig") as file:
    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

# Tinh ket qua
success_count = sum(
    row["status"] == "success" for row in rows
)
failed_count = len(rows) - success_count

print("===== THONG KE THUC NGHIEM =====")
print("Tong so anh:", len(rows))
print("Xu ly thanh cong:", success_count)
print("Xu ly that bai:", failed_count)

times = [
    row["processing_time_seconds"]
    for row in rows
    if isinstance(row["processing_time_seconds"], (int, float))
]

if times:
    print(
        "Thoi gian xu ly trung binh:",
        round(sum(times) / len(times), 3),
        "giay"
    )
else:
    print("Khong co du lieu thoi gian xu ly.")

print("Da luu bang thong ke:", CSV_PATH)
