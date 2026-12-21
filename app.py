"""Giao dien phan tich anh day mat: Phan doan mach mau (DRIVE, HRF) va IDRiD2."""


import json

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from PIL import Image
from scipy import ndimage

from retina.data.prep import IDRID_SEGMENTATION_LABELS
from retina.idrid.lesion_model import predict_lesion_mask
from retina.idrid.models import (
    DR_GRADE_NAMES,
    EDMA_RISK_NAMES,
    extract_grading_features,
)
from retina.idrid.outputs import (
    save_idrid_prediction_visualizations,
    save_idrid_visualizations,
)
from retina.vessels.quality import assess_image_quality
from retina.vessels.report import MEASUREMENT_METADATA, _overlay, create_report
from retina.vessels.pipeline import evaluate_single_image_baselines
from retina.optic_disc.pipeline import (
    crop_optic_disc_roi,
    render_od_oc_mask_map,
    render_od_oc_overlay,
)
from ui.helpers import (
    ARCHIVE,
    IDRID_OUTPUT,
    LESION_COLOR_MAP,
    OUTPUT,
    OVERLAY_COLOR_PRESETS,
    _cached_refuge_pipeline,
    _cached_vessel_pipeline,
    _colorize_heatmap,
    _load_grading_artifact,
    _load_lesion_artifact,
    _render_quality_and_channels_section,
    _render_threshold_histogram,
)
from ui.sidebar import TASK_NAMES, select_dataset
from ui.compare import render_comparison_page
from ui.vessel_view import render_comparison

st.set_page_config(
    page_title="Phân tích ảnh đáy mắt",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
  .block-container { padding-top: 3.75rem; padding-bottom: 3rem; max-width: 1160px; }
  div[data-testid="stMetricValue"] { font-size: 1.55rem; font-weight: 650; }
  .block-container h1 { font-size: clamp(1.6rem, 3vw, 2.15rem); letter-spacing: -.035em; padding-top: 0; }
  [data-testid="stSidebar"] h3 { color: var(--st-primary-color, #5ACBB8); }
  [data-testid="stImage"] img { border-radius: 12px; }
  [data-baseweb="tab"][aria-selected="true"] p { font-weight: 650; }
  [data-baseweb="tab-list"] { gap: 1.4rem; overflow-x: auto; }
</style>
""",
    unsafe_allow_html=True,
)


# ==================== SIDEBAR ====================
st.sidebar.markdown("### :material/visibility: Retina Lab")
workspace = st.sidebar.radio("Chế độ xem", ["Phân tích một ảnh", "So sánh hai mắt"],
                             key="workspace")
if workspace == "So sánh hai mắt":
    try:
        render_comparison_page(ARCHIVE)
    except (OSError, ValueError) as error:
        st.error(f"Không thể đối chiếu ảnh. {error}")
    st.stop()

task, split, image_id, item, dataset_name, report_dir, is_vessel_task = select_dataset(
    ARCHIVE, OUTPUT
)


# ==================== HEADER ====================
h, w = item["rgb"].shape[:2]
q_report = assess_image_quality(item["rgb"], item.get("fov"))
st.caption(f"{dataset_name}   /   Ảnh {image_id}   ·   {w} × {h} px")
st.title("Tách mạch máu võng mạc" if is_vessel_task else TASK_NAMES[task])
if "IDRiD2" in task:
    st.info("Mô hình thử nghiệm còn nhiều sai số. Không dùng kết quả để chẩn đoán.")
elif not is_vessel_task:
    st.write("So sánh hai đường viền để xem lõm đĩa thị chiếm bao nhiêu chiều cao của đĩa thị.")
elif "HRF" in task:
    st.caption("HRF dùng để kiểm tra trên bộ ảnh khác. Mặc định ứng dụng chuẩn hóa tỷ lệ trước khi tách mạch.")


# ==================== VESSEL TASKS (DRIVE & HRF) ====================
if is_vessel_task:
    settings = st.sidebar.expander("Điều chỉnh thuật toán")

    default_norm_scale = task == "Mạch máu - HRF (đánh giá ngoài)"
    if settings.button("Đặt lại tham số mặc định", width="stretch"):
        st.session_state["param_clahe"] = 2.0
        st.session_state["param_factor"] = 0.40
        st.session_state["param_min_size"] = 100
        st.session_state["param_norm_scale"] = default_norm_scale

    clip_limit = settings.slider(
        "Tăng tương phản (CLAHE)",
        min_value=1.0,
        max_value=4.0,
        value=2.0,
        step=0.2,
        key="param_clahe",
    )
    factor = settings.slider(
        "Hệ số ngưỡng Otsu (factor)",
        min_value=0.20,
        max_value=0.80,
        value=0.40,
        step=0.05,
        key="param_factor",
        help="T = factor × Otsu(√v). Giảm để lấy thêm mạch nhỏ; tăng để giảm nhiễu.",
    )
    min_size = settings.slider(
        "Lọc vùng nhiễu nhỏ (min_size px)",
        min_value=10,
        max_value=300,
        value=100,
        step=10,
        key="param_min_size",
    )
    normalize_scale = settings.checkbox(
        "Chuẩn hóa tỷ lệ FOV (~540px)",
        value=default_norm_scale,
        key="param_norm_scale",
        help="Đồng bộ kích thước vùng võng mạc về ~540px như DRIVE trước khi chạy bộ lọc Frangi.",
    )

    settings = st.sidebar.expander("Màu và độ đậm")
    overlay_preset = settings.selectbox(
        "Màu lớp phủ mạch máu",
        list(OVERLAY_COLOR_PRESETS),
        key="overlay_color_preset",
    )
    overlay_alpha = settings.slider(
        "Độ đậm lớp phủ",
        min_value=0.15,
        max_value=1.0,
        value=0.65,
        step=0.05,
        key="overlay_alpha_slider",
    )
    overlay_color = OVERLAY_COLOR_PRESETS[overlay_preset]

    analysis = _cached_vessel_pipeline(
        dataset_name,
        image_id,
        item["rgb"],
        item["fov"],
        item.get("gt"),
        min_size=min_size,
        factor=factor,
        clip_limit=clip_limit,
        normalize_scale=normalize_scale,
    )
    mask = analysis["mask"]
    steps = analysis["steps"]
    measurements = analysis["measurements"]
    quality = analysis["quality"]
    overlay_img = _overlay(item["rgb"], mask, color=overlay_color, alpha=overlay_alpha)

    tab_main, tab_steps, tab_eval = st.tabs(
        ["Kết quả", "Cách tách mạch", "So sánh phương pháp"],
        key="vessel_tabs", on_change="rerun",
    )

    if tab_main.open:
        with tab_main:
            render_comparison(item, analysis, overlay_img, overlay_preset, image_id)
            with st.expander("Số đo mạng mạch và bảng điểm chi tiết"):
                col_left, col_right = st.columns([1.35, 1.0])

                with col_left:
                    st.markdown("##### Đặc trưng hình học mạng mạch (trích xuất từ mask dự đoán)")
                    morph_rows = [
                        {
                            "Thông số hình học": label_vi,
                            "Giá trị": round(measurements[key], 3)
                            if key not in ("branch_points", "endpoint_count", "connected_components")
                            else int(measurements[key]),
                            "Đơn vị": unit_vi,
                        }
                        for key, label_vi, unit_vi, _ in MEASUREMENT_METADATA
                        if key in measurements
                    ]
                    st.dataframe(morph_rows, width="stretch", hide_index=True)

                with col_right:
                    st.markdown("##### So với ảnh chuẩn")
                    if quality:
                        metric_names = {
                            "Dice": "Dice (F1-Score)",
                            "IoU": "IoU (Jaccard Index)",
                            "Sens": "Độ nhạy",
                            "Precision": "Độ chính xác dương tính",
                            "Spec": "Specificity (Độ đặc hiệu)",
                            "Acc": "Accuracy (Độ chính xác)",
                            "AUC": "ROC-AUC",
                        }
                        q_rows = [
                            {"Chỉ số đánh giá": label_vi, "Giá trị": round(quality[k], 4)}
                            for k, label_vi in metric_names.items()
                            if k in quality
                        ]
                        st.dataframe(q_rows, width="stretch", hide_index=True)
                    else:
                        st.info(
                            "Ảnh thuộc tập Test không đi kèm file Ground Truth nên không tính các chỉ số Dice, IoU, Sensitivity, Specificity, AUC."
                        )

            with st.expander("Xuất báo cáo"):
                b_col1, b_col2 = st.columns(2)
                report_key = (dataset_name, image_id, factor, min_size, clip_limit, normalize_scale, overlay_preset, overlay_alpha)
                if b_col1.button("Tạo phiếu báo cáo HTML", type="primary", width="stretch"):
                    create_report(
                        item,
                        report_dir,
                        min_size=min_size,
                        factor=factor,
                        clip_limit=clip_limit,
                        normalize_scale=normalize_scale,
                        overlay_color=overlay_color,
                        overlay_alpha=overlay_alpha,
                    )
                    st.session_state["created_report"] = report_key
                report_path = report_dir / f"{image_id}_report.html"
                if report_path.is_file() and st.session_state.get("created_report") == report_key:
                    b_col2.download_button(
                        "Tải báo cáo HTML",
                        report_path.read_bytes(),
                        file_name=f"{image_id}_report.html",
                        mime="text/html",
                        width="stretch",
                    )

    if tab_steps.open:
        with tab_steps:
            st.write("Đọc từ trái sang phải. Hàng trên làm nổi mạch máu. Hàng dưới chọn vùng mạch và loại nhiễu.")
            with st.expander("Thông số đang dùng"):
                st.write(
                    f"CLAHE {clip_limit:.1f} · Gaussian 3×3 · Frangi σ = 1.5, 2, 2.5, 3 · "
                    f"Ngưỡng {factor:.2f} × Otsu = {steps['threshold']:.4f} · "
                    f"Opening disk(1) · Loại vùng ≤ {min_size} px"
                )

            row1 = st.columns(3)
            row1[0].image(
                steps["green"],
                caption="Bước 1: Kênh Xanh lá (Green Channel)",
                clamp=True,
                width="stretch",
            )
            row1[1].image(
                steps["clahe"],
                caption=f"Bước 2: Tăng tương phản CLAHE (clip={clip_limit:.1f}) + Gaussian 3×3",
                clamp=True,
                width="stretch",
            )
            row1[2].image(
                _colorize_heatmap(steps["vesselness_sqrt"], item.get("fov")),
                caption="Bước 3: Đáp ứng bộ lọc Frangi chuẩn hóa (√v)",
                width="stretch",
            )

            row2 = st.columns(3)
            row2[0].image(
                steps["raw_mask"].astype(np.uint8) * 255,
                caption=f"Bước 4: Nhị phân hóa T = {factor:.2f} × Otsu ({steps['threshold']:.4f})",
                clamp=True,
                width="stretch",
            )
            row2[1].image(
                steps["opened_mask"].astype(np.uint8) * 255,
                caption="Bước 5: Sau phép mở hình thái học Opening disk(1)",
                clamp=True,
                width="stretch",
            )
            row2[2].image(
                steps["final_mask"].astype(np.uint8) * 255,
                caption=f"Bước 6: Sau khi loại bỏ vùng nhỏ ≤ {min_size} px",
                clamp=True,
                width="stretch",
            )

            st.divider()
            h_col1, h_col2 = st.columns([1.3, 1.0])
            with h_col1:
                hist_fig = _render_threshold_histogram(
                    steps["valid_sqrt_values"], steps["otsu_raw"], steps["threshold"]
                )
                st.pyplot(hist_fig, width="stretch")
                plt.close(hist_fig)
            with h_col2:
                st.markdown("##### Thống kê thông số trung gian trên ảnh hiện tại")
                removed_by_opening = int(
                    np.count_nonzero(steps["raw_mask"] & ~steps["opened_mask"])
                )
                removed_by_size = int(
                    np.count_nonzero(steps["opened_mask"] & ~steps["final_mask"])
                )
                step_stats = [
                    {"Thông số bước xử lý": "Đường kính vùng FOV ước lượng", "Giá trị": f"{steps['fov_diameter_px']:.0f} px"},
                    {"Thông số bước xử lý": "Hệ số co giãn tỷ lệ (Scale factor)", "Giá trị": f"{steps['scale_factor']:.2f}×"},
                    {"Thông số bước xử lý": "Ngưỡng Otsu gốc trên √v", "Giá trị": f"{steps['otsu_raw']:.4f}"},
                    {"Thông số bước xử lý": f"Ngưỡng thực tế T ({factor:.2f} × Otsu)", "Giá trị": f"{steps['threshold']:.4f}"},
                    {"Thông số bước xử lý": "Số pixel vượt ngưỡng T (trước hậu xử lý)", "Giá trị": f"{int(steps['raw_mask'].sum()):,} px"},
                    {"Thông số bước xử lý": "Số pixel loại bỏ bởi Opening disk(1)", "Giá trị": f"{removed_by_opening:,} px"},
                    {"Thông số bước xử lý": f"Số pixel loại bỏ bởi lọc diện tích ≤ {min_size} px", "Giá trị": f"{removed_by_size:,} px"},
                    {"Thông số bước xử lý": "Số pixel mạch máu giữ lại cuối cùng", "Giá trị": f"{int(steps['final_mask'].sum()):,} px"},
                ]
                st.dataframe(step_stats, width="stretch", hide_index=True)

    if tab_eval.open:
        with tab_eval:
            if item.get("gt") is not None:
                st.markdown("##### Phương pháp nào khớp với ảnh chuẩn nhất?")
                st.caption("So sánh trên một ảnh. Dice càng gần 1, vùng mạch tìm được càng khớp với bản đánh dấu chuẩn.")
                ablation_rows = evaluate_single_image_baselines(
                    item["rgb"], item["gt"], item["fov"]
                )
                if quality:
                    ablation_rows.append(
                        {
                            "Phương pháp": f"4. Cấu hình đang chọn (factor={factor:.2f}, min_size={min_size}, norm_scale={normalize_scale})",
                            **quality,
                        }
                    )
                formatted_ablation = [
                    {
                        "Phương pháp": row["Phương pháp"],
                        "Dice": round(row["Dice"], 4),
                        "IoU": round(row["IoU"], 4),
                        "Precision": round(row["Precision"], 4),
                        "Sensitivity": round(row["Sens"], 4),
                        "Specificity": round(row["Spec"], 4),
                        "Accuracy": round(row["Acc"], 4),
                        "AUC": round(row["AUC"], 4),
                    }
                    for row in ablation_rows
                ]
                st.dataframe(formatted_ablation, width="stretch", hide_index=True)

                if task == "Mạch máu - HRF (đánh giá ngoài)":
                    st.markdown("##### 2. Ảnh hưởng của chuẩn hóa tỷ lệ không gian trên HRF (3504 × 2336 px)")
                    fixed_res = _cached_vessel_pipeline(
                        dataset_name,
                        image_id,
                        item["rgb"],
                        item["fov"],
                        item["gt"],
                        min_size=100,
                        factor=0.4,
                        clip_limit=2.0,
                        normalize_scale=False,
                    )
                    norm_res = _cached_vessel_pipeline(
                        dataset_name,
                        image_id,
                        item["rgb"],
                        item["fov"],
                        item["gt"],
                        min_size=100,
                        factor=0.4,
                        clip_limit=2.0,
                        normalize_scale=True,
                    )
                    hrf_compare = [
                        {
                            "Cấu hình tỷ lệ": "Giữ nguyên độ phân giải gốc (3504 × 2336 px, σ=[1.5..3])",
                            **{k: round(fixed_res["quality"][k], 4) for k in ("Dice", "IoU", "Sens", "Spec", "Acc", "AUC")},
                        },
                        {
                            "Cấu hình tỷ lệ": "Chuẩn hóa tỷ lệ FOV về chuẩn DRIVE (~540 px)",
                            **{k: round(norm_res["quality"][k], 4) for k in ("Dice", "IoU", "Sens", "Spec", "Acc", "AUC")},
                        },
                    ]
                    st.dataframe(hrf_compare, width="stretch", hide_index=True)
                st.divider()

            else:
                st.info("Ảnh này không có bản đánh dấu chuẩn. Bạn vẫn có thể kiểm tra chất lượng ảnh bên dưới.")
            _render_quality_and_channels_section(item["rgb"], item.get("fov"), q_report)


# ==================== REFUGE2 OPTIC DISC, CUP & GLAUCOMA CDR ====================
elif task == "Đĩa thị & Lõm đĩa thị (Glaucoma) - REFUGE2":
    settings = st.sidebar.expander("Điều chỉnh thuật toán")
    if settings.button("Đặt lại tham số mặc định", width="stretch", key="reset_refuge"):
        st.session_state["refuge_disc_pct"] = 78.0
        st.session_state["refuge_cup_rel"] = 0.60
        st.session_state["refuge_roi_ratio"] = 0.14

    disc_percentile = settings.slider(
        "Phân vị ngưỡng Đĩa thị OD (%)",
        min_value=60.0,
        max_value=92.0,
        value=78.0,
        step=2.0,
        key="refuge_disc_pct",
        help="Phân vị cường độ sáng trong vùng ROI sau khi đóng hình thái học khử mạch máu.",
    )
    cup_rel_level = settings.slider(
        "Hệ số ngưỡng Lõm đĩa thị OC",
        min_value=0.35,
        max_value=0.85,
        value=0.60,
        step=0.05,
        key="refuge_cup_rel",
        help="Mức ngưỡng tương đối kết hợp Otsu bên trong vùng Đĩa thị để tách Lõm đĩa thị.",
    )
    roi_radius_ratio = settings.slider(
        "Bán kính vùng ROI (tỷ lệ theo FOV)",
        min_value=0.10,
        max_value=0.22,
        value=0.14,
        step=0.01,
        key="refuge_roi_ratio",
    )

    refuge_res = _cached_refuge_pipeline(
        split,
        image_id,
        item["rgb"],
        item["fov"],
        item.get("gt_disc"),
        item.get("gt_cup"),
        disc_percentile=disc_percentile,
        cup_rel_level=cup_rel_level,
        roi_radius_ratio=roi_radius_ratio,
    )
    r_steps = refuge_res["steps"]
    r_eval = refuge_res["eval"]
    pred_cdr = refuge_res["pred_cdr"]
    gt_cdr = r_eval["gt_cdr"] if r_eval is not None else None

    center_xy = r_steps["disc_center_xy"]
    roi_r = r_steps["roi_radius_px"]
    if item.get("gt_disc") is not None and np.any(item["gt_disc"]):
        g_ys, g_xs = np.where(item["gt_disc"])
        gt_center = (int(round(g_xs.mean())), int(round(g_ys.mean())))
    else:
        gt_center = center_xy

    pred_overlay_full = render_od_oc_overlay(
        item["rgb"], r_steps["pred_disc"], r_steps["pred_cup"]
    )
    roi_rgb = crop_optic_disc_roi(item["rgb"], gt_center, roi_r)
    roi_pred = crop_optic_disc_roi(pred_overlay_full, center_xy, roi_r)

    tab_cdr, tab_rsteps, tab_rquality = st.tabs(
        ["Kết quả và tỷ lệ CDR", "Cách xác định đường viền", "Chất lượng ảnh"])

    with tab_cdr:
        cols = st.columns(4)
        cols[0].image(
            pred_overlay_full,
            caption="1. Toàn cảnh đáy mắt (Định vị Đĩa thị & Lõm đĩa thị)",
            width="stretch",
        )
        cols[1].image(
            roi_rgb,
            caption="2. Phóng đại vùng Đĩa thị gốc (Optic Disc ROI)",
            width="stretch",
        )
        if item.get("gt_disc") is not None and item.get("gt_cup") is not None:
            gt_overlay_full = render_od_oc_overlay(
                item["rgb"], item["gt_disc"], item["gt_cup"]
            )
            roi_gt = crop_optic_disc_roi(gt_overlay_full, gt_center, roi_r)
            cols[2].image(
                roi_gt,
                caption="3. Ground Truth ROI (Cyan: Đĩa thị, Vàng: Lõm đĩa thị)",
                width="stretch",
            )
        else:
            cols[2].image(
                crop_optic_disc_roi(
                    render_od_oc_mask_map(r_steps["pred_disc"], r_steps["pred_cup"], item["fov"]),
                    center_xy,
                    roi_r,
                ),
                caption="3. Mask phân vùng dự đoán (Cyan: Viền, Vàng: Lõm)",
                width="stretch",
            )
        cols[3].image(
            roi_pred,
            caption="4. Dự đoán Xử lý ảnh ROI (Cyan: Đĩa thị, Vàng: Lõm đĩa thị)",
            width="stretch",
        )

        st.divider()
        c_left, c_right = st.columns([1.35, 1.0])

        with c_left:
            st.markdown("##### Bảng chỉ số hình học Đĩa thị & Tỷ lệ Lõm/Đĩa thị (Cup-to-Disc Ratio — CDR)")
            if gt_cdr is not None:
                cdr_rows = [
                    {
                        "Thông số lâm sàng Glaucoma": "Tỷ lệ Lõm/Đĩa thị theo chiều dọc (Vertical CDR — vCDR)",
                        "Ground Truth (Chuyên gia)": f"{gt_cdr['vCDR']:.3f}",
                        "Dự đoán (Xử lý ảnh)": f"{pred_cdr['vCDR']:.3f}",
                        "Đơn vị / Ngưỡng": "Tỷ số (Nghi ngờ ≥ 0.50, Nguy cơ cao ≥ 0.60)",
                    },
                    {
                        "Thông số lâm sàng Glaucoma": "Tỷ lệ Lõm/Đĩa thị theo chiều ngang (Horizontal CDR — hCDR)",
                        "Ground Truth (Chuyên gia)": f"{gt_cdr['hCDR']:.3f}",
                        "Dự đoán (Xử lý ảnh)": f"{pred_cdr['hCDR']:.3f}",
                        "Đơn vị / Ngưỡng": "Tỷ số",
                    },
                    {
                        "Thông số lâm sàng Glaucoma": "Tỷ lệ diện tích Lõm/Đĩa thị (Area CDR)",
                        "Ground Truth (Chuyên gia)": f"{gt_cdr['area_CDR']:.3f}",
                        "Dự đoán (Xử lý ảnh)": f"{pred_cdr['area_CDR']:.3f}",
                        "Đơn vị / Ngưỡng": "Tỷ số diện tích",
                    },
                    {
                        "Thông số lâm sàng Glaucoma": "Đường kính dọc Đĩa thị (OD Height) / Lõm đĩa thị (OC Height)",
                        "Ground Truth (Chuyên gia)": f"{gt_cdr['disc_height_px']} / {gt_cdr['cup_height_px']}",
                        "Dự đoán (Xử lý ảnh)": f"{pred_cdr['disc_height_px']} / {pred_cdr['cup_height_px']}",
                        "Đơn vị / Ngưỡng": "pixel",
                    },
                    {
                        "Thông số lâm sàng Glaucoma": "Diện tích Đĩa thị (OD Area)",
                        "Ground Truth (Chuyên gia)": f"{gt_cdr['disc_area_px']:,}",
                        "Dự đoán (Xử lý ảnh)": f"{pred_cdr['disc_area_px']:,}",
                        "Đơn vị / Ngưỡng": "pixel²",
                    },
                    {
                        "Thông số lâm sàng Glaucoma": "Diện tích Lõm đĩa thị (OC Area)",
                        "Ground Truth (Chuyên gia)": f"{gt_cdr['cup_area_px']:,}",
                        "Dự đoán (Xử lý ảnh)": f"{pred_cdr['cup_area_px']:,}",
                        "Đơn vị / Ngưỡng": "pixel²",
                    },
                    {
                        "Thông số lâm sàng Glaucoma": "Diện tích Viền thần kinh thị giác (Neuroretinal Rim)",
                        "Ground Truth (Chuyên gia)": f"{gt_cdr['rim_area_px']:,}",
                        "Dự đoán (Xử lý ảnh)": f"{pred_cdr['rim_area_px']:,}",
                        "Đơn vị / Ngưỡng": "pixel² (OD − OC)",
                    },
                    {
                        "Thông số lâm sàng Glaucoma": "Nhận định sàng lọc theo vCDR",
                        "Ground Truth (Chuyên gia)": gt_cdr["risk_status"],
                        "Dự đoán (Xử lý ảnh)": pred_cdr["risk_status"],
                        "Đơn vị / Ngưỡng": f"Nhóm dữ liệu: {item['group']}",
                    },
                ]
            else:
                cdr_rows = [
                    {"Thông số": "Vertical CDR (vCDR)", "Dự đoán": f"{pred_cdr['vCDR']:.3f}"},
                    {"Thông số": "Horizontal CDR (hCDR)", "Dự đoán": f"{pred_cdr['hCDR']:.3f}"},
                    {"Thông số": "Area CDR", "Dự đoán": f"{pred_cdr['area_CDR']:.3f}"},
                    {"Thông số": "Nhận định theo vCDR", "Dự đoán": pred_cdr["risk_status"]},
                ]
            st.dataframe(cdr_rows, width="stretch", hide_index=True)

        with c_right:
            st.markdown("##### Đánh giá độ chính xác phân đoạn so với Ground Truth REFUGE2")
            if r_eval is not None:
                eval_rows = [
                    {"Chỉ số đánh giá": "Dice Đĩa thị (Optic Disc — OD)", "Giá trị": round(r_eval["disc_dice"], 4)},
                    {"Chỉ số đánh giá": "IoU Đĩa thị (Optic Disc — OD)", "Giá trị": round(r_eval["disc_iou"], 4)},
                    {"Chỉ số đánh giá": "Dice Lõm đĩa thị (Optic Cup — OC)", "Giá trị": round(r_eval["cup_dice"], 4)},
                    {"Chỉ số đánh giá": "IoU Lõm đĩa thị (Optic Cup — OC)", "Giá trị": round(r_eval["cup_iou"], 4)},
                    {"Chỉ số đánh giá": "Dice Viền thần kinh (Neuroretinal Rim)", "Giá trị": round(r_eval["rim_dice"], 4)},
                    {"Chỉ số đánh giá": "Sai số tuyệt đối tỷ lệ dọc |ΔvCDR|", "Giá trị": round(r_eval["vCDR_error"], 4)},
                    {"Chỉ số đánh giá": "Sai số tuyệt đối tỷ lệ ngang |ΔhCDR|", "Giá trị": round(r_eval["hCDR_error"], 4)},
                ]
                st.dataframe(eval_rows, width="stretch", hide_index=True)

    with tab_rsteps:
        st.caption(
            "Trình tự xử lý cổ điển: Kết hợp kênh Đỏ-Xanh (0.55R + 0.45G) → Phép đóng hình thái học (Morphological Closing) xóa mạch máu đi qua đĩa thị → "
            "Lọc Gaussian tìm cực đại sáng định vị tâm ROI → Cắt ngưỡng phân vị & Khớp elip tách Đĩa thị (OD) → "
            "Phép đóng hình thái học trên kênh Xanh lá & Ngưỡng thích nghi Otsu tách Lõm đĩa thị (OC)."
        )
        s_cols = st.columns(4)
        s_cols[0].image(
            crop_optic_disc_roi(r_steps["vessel_closed"], center_xy, roi_r),
            caption="Bước 1: Đóng hình thái học xóa mạch máu trên kênh Đỏ-Xanh (tách OD)",
            clamp=True,
            width="stretch",
        )
        s_cols[1].image(
            crop_optic_disc_roi(r_steps["cup_channel_closed"], center_xy, roi_r),
            caption="Bước 2: Đóng hình thái học trên kênh Xanh lá (làm nổi Lõm đĩa thị OC)",
            clamp=True,
            width="stretch",
        )
        pred_map_full = render_od_oc_mask_map(
            r_steps["pred_disc"], r_steps["pred_cup"], item["fov"]
        )
        s_cols[2].image(
            crop_optic_disc_roi(pred_map_full, center_xy, roi_r),
            caption="Bước 3: Bản đồ mask dự đoán (Cyan: Viền OD, Vàng: Lõm OC)",
            width="stretch",
        )
        if item.get("gt_disc") is not None and item.get("gt_cup") is not None:
            gt_map_full = render_od_oc_mask_map(
                item["gt_disc"], item["gt_cup"], item["fov"]
            )
            s_cols[3].image(
                crop_optic_disc_roi(gt_map_full, gt_center, roi_r),
                caption="Bước 4: Bản đồ mask Ground Truth REFUGE2",
                width="stretch",
            )

    with tab_rquality:
        _render_quality_and_channels_section(item["rgb"], item.get("fov"), q_report)


# ==================== IDRiD2 LESION & ANATOMY SEGMENTATION ====================
elif task == "Ground truth tổn thương/cấu trúc - IDRiD2":
    tab_lesion, tab_atlas, tab_quality = st.tabs(
        ["Từng loại tổn thương", "Tất cả vùng đã đánh dấu", "Chất lượng ảnh"])

    with tab_lesion:
        c1, c2 = st.columns([1.3, 1.7])
        label = c1.selectbox(
            "Nhãn tổn thương / cấu trúc",
            list(IDRID_SEGMENTATION_LABELS),
            format_func=lambda key: f"{key} — {IDRID_SEGMENTATION_LABELS[key]}",
            key="idrid_label",
        )
        mask = item["masks"][label]
        model_path = IDRID_OUTPUT / "models" / f"lesion_{label}.joblib"
        available_modes = ["Ground truth"]
        if model_path.is_file():
            available_modes.append("Dự đoán mô hình")
        display_mode = c2.radio(
            "Chế độ hiển thị",
            available_modes,
            horizontal=True,
            key="idrid_display_mode",
        )

        _, lesion_rgb_color = LESION_COLOR_MAP.get(label, ("", (0, 230, 118)))

        if display_mode == "Ground truth":
            if mask is None:
                st.info(
                    f"Ảnh {image_id} không có file annotation cho nhãn {label} ({IDRID_SEGMENTATION_LABELS[label]}). "
                    "File vắng mặt được ghi nhận là chưa có annotation của lớp này."
                )
            else:
                overlay = _overlay(item["rgb"], mask, color=lesion_rgb_color, alpha=0.65)
                columns = st.columns(3)
                columns[0].image(item["rgb"], caption="1. Ảnh đáy mắt gốc", width="stretch")
                columns[1].image(
                    mask.astype(np.uint8) * 255,
                    caption=f"2. Ground truth: {IDRID_SEGMENTATION_LABELS[label]}",
                    clamp=True,
                    width="stretch",
                )
                columns[2].image(
                    overlay,
                    caption=f"3. Chồng lớp Ground Truth ({label})",
                    width="stretch",
                )

                if st.button("Lưu bộ ảnh minh họa cho báo cáo", type="primary"):
                    saved = save_idrid_visualizations(
                        item,
                        label,
                        IDRID_SEGMENTATION_LABELS[label],
                        OUTPUT / "idrid2" / split / label,
                    )
                    st.session_state["idrid_saved_figure"] = {
                        "key": (split, image_id, label),
                        "paths": saved,
                    }

                saved_figure = st.session_state.get("idrid_saved_figure")
                if saved_figure and saved_figure["key"] == (split, image_id, label):
                    figure_path = saved_figure["paths"]["figure"]
                    st.success(f"Đã lưu ảnh minh họa vào: {figure_path.parent}")
                    st.download_button(
                        "Tải hình tổng hợp (JPEG)",
                        figure_path.read_bytes(),
                        figure_path.name,
                        "image/jpeg",
                    )
        else:
            with st.spinner(f"Đang chạy dự đoán baseline cho nhãn {label}..."):
                artifact = _load_lesion_artifact(
                    str(model_path), label, model_path.stat().st_mtime_ns
                )
                predicted_mask = predict_lesion_mask(
                    artifact["model"],
                    item["rgb"],
                    max_side=artifact["max_side"],
                    threshold=artifact["threshold"],
                )
                prediction = cv2.resize(
                    predicted_mask.astype(np.uint8),
                    (item["rgb"].shape[1], item["rgb"].shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                ).astype(bool)

            pred_overlay = _overlay(item["rgb"], prediction, color=lesion_rgb_color, alpha=0.65)
            cols = st.columns(3)
            cols[0].image(item["rgb"], caption="1. Ảnh đáy mắt gốc", width="stretch")
            cols[1].image(
                prediction.astype(np.uint8) * 255,
                caption=f"2. Mask dự đoán baseline ({label})",
                clamp=True,
                width="stretch",
            )
            if mask is not None:
                err_lesion = create_error_map(prediction, mask, item.get("fov"))
                cols[2].image(
                    err_lesion,
                    caption="3. Đối chiếu GT (Trắng: đúng, Đỏ: thừa, Xanh: sót)",
                    width="stretch",
                )
            else:
                cols[2].image(
                    pred_overlay,
                    caption=f"3. Chồng lớp dự đoán ({label})",
                    width="stretch",
                )

            if split == "test":
                summary_path = IDRID_OUTPUT / "evaluation" / "lesion_test_summary.json"
                if summary_path.is_file():
                    with summary_path.open(encoding="utf-8") as file:
                        summary = json.load(file)
                    class_result = summary.get(label)
                    if class_result:
                        st.markdown(f"##### Kết quả đánh giá mô hình baseline ({label}) trên tập Test")
                        st.dataframe(
                            [
                                {
                                    "Nhãn tổn thương": f"{label} ({IDRID_SEGMENTATION_LABELS[label]})",
                                    "Số ảnh Test có annotation": class_result["annotated_test_images"],
                                    "Dice trung bình": round(class_result["Dice"], 4),
                                    "IoU trung bình": round(class_result["IoU"], 4),
                                    "Sensitivity trung bình": round(class_result["Sensitivity"], 4),
                                }
                            ],
                            width="stretch",
                            hide_index=True,
                        )

            if st.button("Lưu dự đoán để đưa vào báo cáo"):
                saved = save_idrid_prediction_visualizations(
                    item,
                    label,
                    IDRID_SEGMENTATION_LABELS[label],
                    prediction,
                    IDRID_OUTPUT / "inference" / split / label,
                )
                figure_path = saved["figure"]
                st.success(f"Đã lưu ảnh dự đoán: {figure_path.parent}")
                st.download_button(
                    "Tải hình dự đoán (JPEG)",
                    figure_path.read_bytes(),
                    figure_path.name,
                    "image/jpeg",
                )

    with tab_atlas:
        available_labels = [
            lbl for lbl in ("OD", "EX", "SE", "HE", "MA") if item["masks"].get(lbl) is not None
        ]
        ctrl_col1, ctrl_col2 = st.columns([2.2, 1.0])
        selected_layers = ctrl_col1.multiselect(
            "Chọn các lớp Ground Truth hiển thị đồng thời",
            options=available_labels,
            default=available_labels,
            format_func=lambda k: f"{k} — {LESION_COLOR_MAP[k][0]}",
        )
        atlas_alpha = ctrl_col2.slider(
            "Độ đậm lớp phủ",
            min_value=0.2,
            max_value=1.0,
            value=0.70,
            step=0.05,
            key="atlas_alpha",
        )

        composite = item["rgb"].astype(np.float32).copy()
        mask_canvas = np.zeros_like(item["rgb"], dtype=np.uint8)
        if item.get("fov") is not None:
            mask_canvas[item["fov"]] = [15, 23, 42]

        fov_pixels = (
            max(int(item["fov"].sum()), 1)
            if item.get("fov") is not None
            else item["rgb"].shape[0] * item["rgb"].shape[1]
        )
        color_names_vi = {
            "OD": "Xanh Cyan",
            "EX": "Vàng",
            "SE": "Xanh dương nhạt",
            "HE": "Đỏ hồng",
            "MA": "Xanh lục",
        }
        layer_stats = []
        for code in ("OD", "EX", "SE", "HE", "MA"):
            m = item["masks"].get(code)
            name_vi, rgb_col = LESION_COLOR_MAP[code]
            if m is None:
                layer_stats.append(
                    {
                        "Mã": code,
                        "Cấu trúc / Tổn thương": name_vi,
                        "Màu quy ước": color_names_vi[code],
                        "Trạng thái": "Không có file annotation",
                        "Số vùng liên thông": "—",
                        "Diện tích (px)": "—",
                        "Tỷ lệ FOV (%)": "—",
                    }
                )
                continue
            comp_count = int(ndimage.label(m)[1])
            px_count = int(m.sum())
            pct_fov = px_count / fov_pixels * 100.0
            layer_stats.append(
                {
                    "Mã": code,
                    "Cấu trúc / Tổn thương": name_vi,
                    "Màu quy ước": color_names_vi[code],
                    "Trạng thái": "Có Ground Truth",
                    "Số vùng liên thông": str(comp_count),
                    "Diện tích (px)": f"{px_count:,}",
                    "Tỷ lệ FOV (%)": f"{pct_fov:.3f}%",
                }
            )
            if code in selected_layers:
                color_vec = np.asarray(rgb_col, dtype=np.float32)
                composite[m] = composite[m] * (1.0 - atlas_alpha) + color_vec * atlas_alpha
                mask_canvas[m] = rgb_col

        composite_u8 = np.clip(composite, 0, 255).astype(np.uint8)
        a_col1, a_col2, a_col3 = st.columns(3)
        a_col1.image(item["rgb"], caption="1. Ảnh đáy mắt gốc (RGB)", width="stretch")
        a_col2.image(
            mask_canvas,
            caption="2. Bản đồ tách lớp Ground Truth",
            width="stretch",
        )
        a_col3.image(
            composite_u8,
            caption="3. Chồng lớp tổng hợp trên nền võng mạc",
            width="stretch",
        )

        st.markdown("##### Bảng thống kê diện tích và số vùng theo từng lớp")
        st.dataframe(layer_stats, width="stretch", hide_index=True)

    with tab_quality:
        _render_quality_and_channels_section(item["rgb"], item.get("fov"), q_report)


# ==================== IDRiD2 DR GRADING ====================
else:
    tab_grading, tab_quality = st.tabs(
        ["Kết quả thử nghiệm", "Chất lượng ảnh"])

    with tab_grading:
        green_ch = item["rgb"][:, :, 1]
        clahe_green = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(green_ch)

        img_col1, img_col2 = st.columns(2)
        img_col1.image(item["rgb"], caption="1. Ảnh đáy mắt gốc (RGB)", width="stretch")
        img_col2.image(
            clahe_green,
            caption="2. Kênh Xanh lá sau CLAHE (đầu vào trích xuất đặc trưng HOG)",
            clamp=True,
            width="stretch",
        )

        st.divider()
        grade_model_path = IDRID_OUTPUT / "models" / "idrid_grade.joblib"
        edema_model_path = IDRID_OUTPUT / "models" / "idrid_edema_risk.joblib"

        ref_grade = item["grade"]
        ref_edema = item["edema_risk"]

        if not grade_model_path.is_file():
            st.warning(
                "Chưa có mô hình phân độ. Chạy lệnh "
                "`py -3.14 -m scripts.train_idrid_models --task grading`."
            )
        else:
            features = extract_grading_features(item["image_path"]).reshape(1, -1)
            grade_art = _load_grading_artifact(
                str(grade_model_path), grade_model_path.stat().st_mtime_ns
            )
            g_model = grade_art["model"]
            g_probs = g_model.predict_proba(features)[0]
            g_pred = int(g_model.predict(features)[0])
            g_classes = g_model.named_steps["sgdclassifier"].classes_

            e_pred = None
            if edema_model_path.is_file():
                edema_art = _load_grading_artifact(
                    str(edema_model_path), edema_model_path.stat().st_mtime_ns
                )
                e_model = edema_art["model"]
                e_pred = int(e_model.predict(features)[0])

            res_col1, res_col2 = st.columns([1.15, 1.25])

            with res_col1:
                st.markdown("##### Đối chiếu Nhãn tham chiếu & Dự đoán mô hình Baseline")
                comparison_rows = [
                    {
                        "Chỉ tiêu phân loại": "Mức độ bệnh võng mạc (DR Grade 0–4)",
                        "Nhãn chuẩn IDRiD2 (Ground Truth)": f"Mức {ref_grade} — {DR_GRADE_NAMES.get(ref_grade, '')}",
                        "Dự đoán của mô hình Baseline": f"Mức {g_pred} — {DR_GRADE_NAMES.get(g_pred, '')}",
                        "Kết quả đối chiếu": "Trùng khớp" if g_pred == ref_grade else "Khác nhãn chuẩn",
                    }
                ]
                if e_pred is not None:
                    comparison_rows.append(
                        {
                            "Chỉ tiêu phân loại": "Nguy cơ phù hoàng điểm (DME 0–2)",
                            "Nhãn chuẩn IDRiD2 (Ground Truth)": f"Mức {ref_edema} — {EDMA_RISK_NAMES.get(ref_edema, '')}",
                            "Dự đoán của mô hình Baseline": f"Mức {e_pred} — {EDMA_RISK_NAMES.get(e_pred, '')}",
                            "Kết quả đối chiếu": "Trùng khớp" if e_pred == ref_edema else "Khác nhãn chuẩn",
                        }
                    )
                st.dataframe(comparison_rows, width="stretch", hide_index=True)

                summary_path = IDRID_OUTPUT / "evaluation" / "grading_summary.json"
                if summary_path.is_file():
                    with summary_path.open(encoding="utf-8") as file:
                        summary = json.load(file)
                    gm = summary.get("grade", {})
                    em = summary.get("edema_risk", {})
                    st.markdown("##### Hiệu năng tổng thể của Baseline trên tập Test (103 ảnh)")
                    st.dataframe(
                        [
                            {
                                "Bài toán": "Phân độ DR (0–4)",
                                "Macro-F1": round(gm.get("macro_f1", 0.0), 4),
                                "Balanced Accuracy": round(gm.get("balanced_accuracy", 0.0), 4),
                                "Quadratic Kappa": round(gm.get("quadratic_weighted_kappa", 0.0), 4),
                            },
                            {
                                "Bài toán": "Nguy cơ phù hoàng điểm (0–2)",
                                "Macro-F1": round(em.get("macro_f1", 0.0), 4),
                                "Balanced Accuracy": round(em.get("balanced_accuracy", 0.0), 4),
                                "Quadratic Kappa": round(em.get("quadratic_weighted_kappa", 0.0), 4),
                            },
                        ],
                        width="stretch",
                        hide_index=True,
                    )

            with res_col2:
                st.markdown("##### Điểm đầu ra của mô hình trên 5 mức độ DR (chưa hiệu chuẩn)")
                prob_rows = []
                for cls_label, prob in zip(g_classes, g_probs):
                    cls_int = int(cls_label)
                    prob_rows.append(
                        {
                            "Mức nhãn": f"Mức {cls_int} — {DR_GRADE_NAMES.get(cls_int, '')}",
                            "Điểm mô hình (0–1)": round(float(prob), 3),
                            "Ghi chú": (
                                "Nhãn chuẩn & Dự đoán"
                                if (cls_int == ref_grade and cls_int == g_pred)
                                else "Nhãn chuẩn (GT)"
                                if cls_int == ref_grade
                                else "Dự đoán cao nhất"
                                if cls_int == g_pred
                                else ""
                            ),
                        }
                    )
                st.dataframe(
                    prob_rows,
                    column_config={
                        "Điểm mô hình (0–1)": st.column_config.ProgressColumn(
                            "Điểm mô hình (0–1)",
                            min_value=0.0,
                            max_value=1.0,
                            format="%.3f",
                        )
                    },
                    width="stretch",
                    hide_index=True,
                )

    with tab_quality:
        _render_quality_and_channels_section(item["rgb"], item.get("fov"), q_report)

st.divider()
st.caption(
    "Lưu ý: Công cụ phục vụ học tập và nghiên cứu môn Xử lý ảnh trên các bộ dữ liệu chuẩn (DRIVE, HRF, REFUGE2, IDRiD2). "
    "Các kết quả phân đoạn và dự đoán baseline chỉ dùng để minh họa thuật toán, không thay thế chẩn đoán lâm sàng."
)
