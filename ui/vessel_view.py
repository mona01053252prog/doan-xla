"""Side-by-side vessel inspection and plain-language metric summaries."""

import numpy as np
import streamlit as st


def render_comparison(item, analysis, overlay, color, image_id):
    quality = analysis["quality"]
    views = {
        "Tô màu": (overlay, f"Mạch máu được tô màu {color.split(' (')[0].lower()} trên ảnh gốc."),
        "Đen trắng": (analysis["mask"].astype(np.uint8) * 255, "Vùng trắng là mạch máu thuật toán tìm thấy."),
        "Nhánh mạch": (analysis["skeleton_rgb"], "Đỏ là điểm phân nhánh. Vàng là điểm cuối của mạch."),
    }
    if quality:
        views["Sai lệch"] = (analysis["error_map"], "Trắng là phần trùng khớp, đỏ là phần tô thừa, xanh lam là phần bỏ sót.")
    else:
        views["Đáp ứng Frangi"] = (analysis["steps"]["vesselness_sqrt"], "Vùng càng sáng càng giống cấu trúc dạng ống.")

    mode = st.segmented_control("Cách xem mạch máu", list(views), default="Tô màu",
                                label_visibility="collapsed", key="vessel_mode") or "Tô màu"
    result, explanation = views[mode]
    left, right = st.columns(2, gap="medium")
    left.markdown("**Ảnh gốc**")
    right.markdown("**Kết quả**")
    left.image(item["rgb"], width="stretch")
    right.image(result, width="stretch", clamp=True)
    st.caption(explanation)
    if not quality:
        st.info("Ảnh này chưa có bản đánh dấu chuẩn để chấm điểm. Chọn tập huấn luyện DRIVE để đối chiếu.")
        return

    st.markdown(f"**So với bản đánh dấu chuẩn của ảnh {image_id}**")
    for col, (key, title, hint) in zip(st.columns(3), [
        ("Dice", "Độ trùng khớp", "Dice · Mức khớp giữa hai vùng mạch máu."),
        ("Sens", "Mạch tìm thấy", "Độ nhạy · Tỷ lệ điểm mạch chuẩn được phát hiện."),
        ("Precision", "Tô đúng", "Precision · Tỷ lệ điểm đã tô thực sự là mạch."),
    ]):
        value = quality[key]
        col.metric(title, f"{value:.1%}" if np.isfinite(value) else "—", help=hint, border=True)
    st.caption("Các tỷ lệ tính theo điểm ảnh trên ảnh đang chọn. Chọn “Sai lệch” để xem vị trí tô thừa và bỏ sót.")
