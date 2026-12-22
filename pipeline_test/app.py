"""Giao diện web cho InteriorAI: ảnh -> nhận diện -> prompt -> xóa đồ cũ -> chọn đồ mới -> depth."""

from pathlib import Path
import sys

import numpy as np
import streamlit as st
from PIL import Image

# Import run_full_pipeline trước để nó thêm các thư mục vào sys.path
from run_full_pipeline import OUTPUT_DIR, ROOT_DIR, run_step1, run_step2
from input_prompt import analyze_prompt
from action.actions import normalize_category
from remove_objects_by_mask import remove_objects_from_entry
from modules.image_generation import (
    compute_placement_plan,
    detect_focal_points,
    generate_interior,
    render_orientation_preview,
)

DEPTH_DIR = ROOT_DIR / "Depth_Estimation"
if str(DEPTH_DIR) not in sys.path:
    sys.path.insert(0, str(DEPTH_DIR))

st.set_page_config(page_title="InteriorAI", layout="wide")
st.title("InteriorAI - Gợi ý nội thất")


def find_image(item):
    """Tìm ảnh sản phẩm trong catalog (đổi tên cột nếu catalog của bạn khác)."""
    for key in ("Image_path", "Image", "image_path"):
        value = item.get(key)
        if value and (ROOT_DIR / value).is_file():
            return str(ROOT_DIR / value)
    return None


def raw_targets(step1: dict, categories: list[str]) -> list[str]:
    """Đổi danh mục chuẩn hóa (vd coffee_table) về tên món thật trong ảnh (vd Table)."""
    wanted = {normalize_category(cat) for cat in categories}
    return [
        obj["ten"]
        for obj in step1["danh_sach"]
        if normalize_category(obj["loai"]) in wanted
    ]



def run_cleanup(image_path: Path, step1: dict, analysis: dict) -> dict:
    """Xóa nội thất cũ theo actions bằng inpaint trên mask của Step 1."""
    actions = analysis["actions"]

    return remove_objects_from_entry(
        image_path=image_path,
        entry=step1,
        out_dir=OUTPUT_DIR,
        mode=analysis["mode"],
        actions={
            "mode": analysis["mode"],
            "remove": raw_targets(step1, actions.get("remove") or []),
            "replace": raw_targets(step1, actions.get("replace") or []),
            "preserve": raw_targets(step1, actions.get("preserve") or []),
        },
        include_replace_in_removal=True,
        dilate_px=3,
        bottom_shadow_px=8,
    )



def run_depth(cleaned_path: Path) -> dict | None:
    """Chạy Depth Estimation cho ảnh cleaned; import trong hàm cho nhẹ lúc khởi động."""
    from main import run_depth_estimation

    metas = run_depth_estimation(
        input_image=cleaned_path,
        output_dir=OUTPUT_DIR / "depth",
    )
    return metas[0] if metas else None


# ---------- Bước 1: tải ảnh và nhận diện ----------
uploaded = st.file_uploader("Tải ảnh phòng", type=["jpg", "jpeg", "png", "webp"])

if uploaded is not None and st.button("Phân tích ảnh"):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    image_path = OUTPUT_DIR / f"upload_{uploaded.name}"
    image_path.write_bytes(uploaded.getbuffer())

    with st.spinner("Đang nhận diện..."):
        st.session_state["step1"] = run_step1(image_path)
        st.session_state["image_path"] = image_path
        for key in ("result", "analysis", "cleanup", "depth", "generated_image"):  # xóa kết quả cũ
            st.session_state.pop(key, None)

if "step1" in st.session_state:
    step1 = st.session_state["step1"]
    image_path = st.session_state["image_path"]
    segmented = OUTPUT_DIR / f"{image_path.stem}_segmented.jpg"

    col1, col2 = st.columns(2)
    col1.image(str(image_path), caption="Ảnh gốc", width="stretch")
    col2.image(str(segmented), caption="Kết quả segmentation", width="stretch")

    st.write(f"**Loại phòng:** {step1['phong']} ({step1['do_tin_cay_phong']})")
    st.write("**Nội thất phát hiện:** " + (", ".join(d["ten"] for d in step1["danh_sach"]) or "không có"))

    # ---------- Bước 2: nhập prompt ----------
    st.divider()
    prompt = st.text_input("Nhập yêu cầu thiết kế", placeholder="Ví dụ: Giữ lại sofa, thêm đèn, phong cách tối giản, ngân sách 50 triệu")

    if st.button("Gợi ý nội thất"):
        with st.spinner("Đang chọn đồ..."):
            analysis = analyze_prompt(prompt=prompt, step1_result=step1)
            st.session_state["analysis"] = analysis
            st.session_state["result"] = run_step2(
                prompt=prompt,
                analysis=analysis,
                step1_result=step1,
                image_path=image_path,
            )
        with st.spinner("Đang xóa nội thất cũ và phục hồi vùng nền..."):
            st.session_state["cleanup"] = run_cleanup(image_path, step1, analysis)
            st.session_state.pop("depth", None)
            st.session_state.pop("generated_image", None)

# ---------- Kết quả ----------
if "result" in st.session_state:
    analysis = st.session_state["analysis"]
    result = st.session_state["result"]
    cleanup = st.session_state.get("cleanup")

    st.subheader("Phân tích prompt")
    c1, c2, c3 = st.columns(3)
    c1.metric("Chế độ", analysis["mode"])
    c2.metric("Phong cách", analysis["style"] or "Không có")
    c3.metric("Ngân sách", f"{analysis['budget']:,}" if analysis["budget"] else "Không có")

    # ---------- Bước 3: xóa nội thất cũ + depth ----------
    if cleanup:
        st.subheader("Ảnh sau khi xóa nội thất cũ")
        c1, c2 = st.columns(2)
        c1.image(cleanup["cleaned_path"], caption="Ảnh cleaned (inpaint)", width="stretch")
        c2.image(cleanup["mask_path"], caption="Mask xóa", width="stretch")

        removed = cleanup.get("removed_items") or []
        st.write("**Đã xóa:** " + (", ".join(removed) if removed else "không có"))
        if cleanup.get("inpaint_method"):
            st.caption(f"Phương pháp xử lý nền: {cleanup['inpaint_method']}")
        if cleanup.get("preserved_items"):
            st.write("**Được giữ lại:** " + ", ".join(cleanup["preserved_items"]))

        if st.button("Ước lượng độ sâu ảnh cleaned"):
            with st.spinner("Đang chạy Depth Anything V2..."):
                st.session_state["depth"] = run_depth(Path(cleanup["cleaned_path"]))

        depth = st.session_state.get("depth")
        if depth:
            st.image(
                depth["depth_visual_path"],
                caption=f"Depth map ({depth['model']})",
                width="stretch",
            )
            st.caption(
                f"min={depth['depth_min']:.3f} | max={depth['depth_max']:.3f} | "
                f"{depth['processing_time_seconds']}s"
            )
        elif "depth" in st.session_state:
            st.warning("Không chạy được Depth Estimation (xem log terminal).")

    # ---------- Sản phẩm được chọn ----------
    st.subheader("Sản phẩm được chọn")
    if not result["selected_items"]:
        st.warning(f"Không chọn được sản phẩm nào (status: {result['status']})")

    for cand in result["selected_items"]:
        item = cand.get("item") or {}
        col_img, col_info = st.columns([1, 3])
        picture = find_image(item)
        if picture:
            col_img.image(picture, width="stretch")
        col_info.write(f"**{item.get('Name')}** ({item.get('Product_id')})")
        col_info.write(f"Loại: {item.get('Category')} | Giá: {cand.get('price_vnd'):,} VND")

    st.success(f"Tổng giá: {result['total_cost']:,} VND")
    if result["remaining_budget"] is not None:
        st.info(f"Ngân sách còn lại: {result['remaining_budget']:,} VND")

    st.divider()
    st.subheader("Bước 3: tạo ảnh thiết kế")
    st.caption(
        "Mặc định AI dựng mô hình 3D đã tự cân bằng mặt phẳng ngang (TripoSR), giữ đúng hình dáng & "
        "tỷ lệ sản phẩm, tự xoay hướng hợp lý cho mọi loại nội thất (ghế → bàn/đảo bếp, "
        "bàn trà → sofa/ghế gần nhất, sofa & kệ TV → hướng vào nhau, đèn/decor → hướng vào tâm phòng) "
        "kèm hòa trộn ánh sáng & bóng tiếp xúc sàn."
    )

    if cleanup and result["selected_items"]:
        selected_options = result["selected_items"]
        option_labels = [
            f"{(c.get('item') or {}).get('Name', 'Sản phẩm')} ({(c.get('item') or {}).get('Category', '')})"
            for c in selected_options
        ]
        chosen_idx = (
            st.selectbox("Chọn sản phẩm muốn đặt vào ảnh", range(len(selected_options)), format_func=lambda i: option_labels[i])
            if len(selected_options) > 1
            else 0
        )
        chosen_item = selected_options[chosen_idx].get("item") or {}
        product_reference = find_image(chosen_item)
        product_category = normalize_category(str(chosen_item.get("Category") or ""))
        product_name = str(chosen_item.get("Name") or "nội thất mới")

        placement_masks = [
            {
                "name": obj.get("ten", ""),
                "bbox": obj["bbox"],
                "mask_path": str(OUTPUT_DIR / obj["mask_path"]),
            }
            for obj in step1.get("danh_sach", [])
            if normalize_category(str(obj.get("loai") or "")) == product_category
            and obj.get("mask_path")
        ]
        placement_boxes = [placement["bbox"] for placement in placement_masks]
        image_width, image_height = Image.open(image_path).size
        removal_mask_arr = np.asarray(Image.open(cleanup["mask_path"]).convert("L"), dtype=np.uint8)
        auto_anchors = detect_focal_points(
            image_size=(image_width, image_height),
            placement_masks=placement_masks,
            detected_objects=step1.get("danh_sach", []),
            removal_mask=removal_mask_arr,
            category=product_category,
        )

        col_m1, col_m2, col_m3 = st.columns([2, 1, 1])
        gen_mode_label = col_m1.radio(
            "Phương pháp tạo ảnh",
            ["3D đa góc nhìn (khuyên dùng - giữ đúng sản phẩm)", "SD Inpainting (cũ)"],
            horizontal=True,
        )
        gen_method = "triposr_3d" if gen_mode_label.startswith("3D") else "sd_inpaint"
        harmonize_opt = col_m2.checkbox("Cân bằng sáng & màu", value=True)
        shadow_opt = col_m3.checkbox("Tạo bóng sàn", value=True)

        use_manual_anchors = False
        manual_anchors = None
        yaw_offsets: dict[int, float] = {}
        enabled_indices: set[int] | None = None
        with st.expander("Xem & chỉnh hướng xoay nội thất (tự động nhận diện điểm hướng)"):
            st.caption(
                "Mũi tên đỏ chỉ hướng mặt trước sản phẩm. Điểm cam A1/A2 là vật thể mục tiêu "
                "được AI tự động phát hiện (sofa, bàn, ghế, kệ TV hoặc tâm phòng) để xoay đúng logic."
            )
            use_manual_anchors = st.checkbox("Tự chỉnh điểm hướng (sofa/bàn/tủ) thủ công", value=False)
            if use_manual_anchors:
                d1x = int(round(auto_anchors[0]["x"] / image_width * 100)) if len(auto_anchors) >= 1 else 42
                d1y = int(round(auto_anchors[0]["y"] / image_height * 100)) if len(auto_anchors) >= 1 else 62
                d2x = int(round(auto_anchors[1]["x"] / image_width * 100)) if len(auto_anchors) >= 2 else 80
                d2y = int(round(auto_anchors[1]["y"] / image_height * 100)) if len(auto_anchors) >= 2 else 65
                anchor_cols = st.columns(2)
                t1x = anchor_cols[0].slider("Bàn/đảo 1: ngang (%)", 0, 100, d1x, key=f"table1_x_{image_path.stem}")
                t1y = anchor_cols[0].slider("Bàn/đảo 1: dọc (%)", 0, 100, d1y, key=f"table1_y_{image_path.stem}")
                enable_t2 = anchor_cols[1].checkbox("Dùng điểm bàn/đảo 2", value=len(auto_anchors) >= 2, key=f"enable_t2_{image_path.stem}")
                t2x = anchor_cols[1].slider("Bàn/đảo 2: ngang (%)", 0, 100, d2x, key=f"table2_x_{image_path.stem}", disabled=not enable_t2)
                t2y = anchor_cols[1].slider("Bàn/đảo 2: dọc (%)", 0, 100, d2y, key=f"table2_y_{image_path.stem}", disabled=not enable_t2)
                manual_anchors = [(round(image_width * t1x / 100), round(image_height * t1y / 100))]
                if enable_t2:
                    manual_anchors.append((round(image_width * t2x / 100), round(image_height * t2y / 100)))

            plan_preview, effective_anchors = compute_placement_plan(
                image_size=(image_width, image_height),
                placement_masks=placement_masks,
                placement_boxes=placement_boxes,
                focal_points=manual_anchors if use_manual_anchors else None,
                detected_objects=step1.get("danh_sach", []),
                removal_mask=removal_mask_arr,
                category=product_category,
                use_auto_anchors=not use_manual_anchors,
            )
            if plan_preview:
                st.markdown("**Chọn vị trí & xoay tinh chỉnh từng món (tùy chọn):**")
                enabled_indices = set()
                nudge_cols = st.columns(min(4, len(plan_preview)))
                for idx_col, p_item in enumerate(plan_preview):
                    col = nudge_cols[idx_col % len(nudge_cols)]
                    keep_pos = col.checkbox(
                        f"Đặt #{p_item['index']} {p_item['name']}",
                        value=True,
                        key=f"enable_pos_{product_category}_{p_item['index']}_{image_path.stem}",
                    )
                    if keep_pos:
                        enabled_indices.add(p_item["index"])
                    nudge = col.slider(
                        f"Xoay #{p_item['index']} (°)",
                        -180,
                        180,
                        0,
                        step=5,
                        disabled=not keep_pos,
                        key=f"yaw_nudge_{product_category}_{p_item['index']}_{image_path.stem}",
                    )
                    yaw_offsets[p_item["index"]] = float(nudge)
                plan_preview, effective_anchors = compute_placement_plan(
                    image_size=(image_width, image_height),
                    placement_masks=placement_masks,
                    placement_boxes=placement_boxes,
                    focal_points=manual_anchors if use_manual_anchors else None,
                    detected_objects=step1.get("danh_sach", []),
                    removal_mask=removal_mask_arr,
                    category=product_category,
                    yaw_offsets=yaw_offsets,
                    use_auto_anchors=not use_manual_anchors,
                    enabled_indices=enabled_indices,
                )
                preview_img = render_orientation_preview(
                    image_path=cleanup["cleaned_path"],
                    placements=plan_preview,
                    anchors=effective_anchors,
                )
                st.image(preview_img, caption="Xem trước vị trí & hướng xoay dự kiến", width="stretch")

        no_pos_selected = enabled_indices is not None and len(enabled_indices) == 0
        if no_pos_selected:
            st.warning("Hãy chọn ít nhất 1 vị trí đặt sản phẩm.")
        if not product_reference:
            st.warning(f"Không tìm thấy file ảnh catalog cho '{product_name}'.")
        if st.button("Tạo ảnh thiết kế", disabled=(not product_reference) or no_pos_selected):
            st.session_state.pop("generated_image", None)
            style = str(analysis.get("style") or chosen_item.get("style") or "modern").split()[0]
            generation_prompt = (
                f"Photorealistic {style} interior featuring {product_name}. "
                "Match the exact product reference shape, proportions, color and legs. "
                "Preserve all unmasked room details."
            )
            output_path = OUTPUT_DIR / f"{Path(cleanup['cleaned_path']).stem}_generated.png"
            try:
                count_label = len(placement_masks) or 1
                spinner_msg = (
                    f"AI đang dựng 3D và đặt {count_label} món '{product_name}' đúng hướng..."
                    if gen_method == "triposr_3d"
                    else f"AI đang dựng {count_label} món bằng SD Inpainting..."
                )
                with st.spinner(spinner_msg):
                    generated_path = generate_interior(
                        image_path=cleanup["cleaned_path"],
                        mask_path=cleanup["mask_path"],
                        prompt=generation_prompt,
                        output_path=output_path,
                        product_image_path=product_reference,
                        placement_boxes=placement_boxes,
                        placement_masks=placement_masks,
                        focal_points=manual_anchors if use_manual_anchors else None,
                        detected_objects=step1.get("danh_sach", []),
                        product_category=product_category,
                        yaw_offsets=yaw_offsets,
                        enabled_indices=enabled_indices,
                        method=gen_method,
                        harmonize=harmonize_opt,
                        add_shadow=shadow_opt,
                    )
                st.session_state["generated_image"] = str(generated_path)
            except Exception as exc:
                error_text = str(exc)
                if "1455" in error_text or "paging file" in error_text.lower():
                    st.error(
                        "Windows đang gần hết giới hạn bộ nhớ khi nạp AI. Hãy đóng ứng dụng đang dùng nhiều RAM "
                        "rồi thử lại; nếu còn lỗi, đặt Virtual memory thành System managed size và khởi động lại Windows."
                    )
                else:
                    st.error(f"Không tạo được ảnh: {exc}")
    else:
        st.button("Tạo ảnh thiết kế", disabled=True)

    if st.session_state.get("generated_image"):
        st.image(st.session_state["generated_image"], caption="Ảnh thiết kế được sinh", width="stretch")
