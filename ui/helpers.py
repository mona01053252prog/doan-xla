from pathlib import Path

import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from retina.idrid.lesion_model import load_lesion_model
from retina.vessels.report import render_skeleton_topology, vessel_measurements
from retina.vessels.pipeline import create_error_map, metrics, segment_with_steps
from retina.optic_disc.pipeline import (
    compute_cdr_metrics,
    evaluate_refuge_prediction,
    segment_od_oc_with_steps,
)


BASE = Path(__file__).resolve().parents[1]
ARCHIVE = BASE / "archive"
OUTPUT = BASE / "output"
IDRID_OUTPUT = OUTPUT / "idrid2"

OVERLAY_COLOR_PRESETS = {
    "Xanh lục (Tương phản cao)": (0, 230, 118),
    "Xanh lam (Cyan)": (0, 210, 255),
    "Vàng sáng": (255, 214, 0),
    "Đỏ": (255, 64, 64),
}

LESION_COLOR_MAP = {
    "OD": ("Đĩa thị (OD)", (0, 210, 255)),
    "EX": ("Xuất tiết cứng (EX)", (255, 214, 0)),
    "SE": ("Xuất tiết mềm (SE)", (56, 189, 248)),
    "HE": ("Xuất huyết (HE)", (244, 63, 94)),
    "MA": ("Vi phình mạch (MA)", (0, 230, 118)),
}


@st.cache_resource
def _load_grading_artifact(path, modified_time):
    del modified_time
    artifact = joblib.load(path)
    if artifact.get("feature_version") != 1:
        raise ValueError(f"Unsupported IDRiD2 grading model artifact: {path}")
    return artifact


@st.cache_resource
def _load_lesion_artifact(path, label, modified_time):
    del modified_time
    return load_lesion_model(path, expected_label=label)


@st.cache_data(show_spinner=False)
def _cached_vessel_pipeline(
    dataset_key,
    image_id,
    rgb,
    fov,
    gt,
    min_size,
    factor,
    clip_limit,
    normalize_scale,
):
    del dataset_key, image_id
    steps = segment_with_steps(
        rgb,
        fov,
        min_size=min_size,
        factor=factor,
        clip_limit=clip_limit,
        normalize_scale=normalize_scale,
    )
    mask = steps["final_mask"]
    score = steps["vesselness"]
    measurements, skeleton = vessel_measurements(mask, fov)
    skel_rgb = render_skeleton_topology(skeleton, fov)
    quality = metrics(mask, gt, score, fov) if gt is not None else None
    err_map = create_error_map(mask, gt, fov) if gt is not None else None
    return {
        "steps": steps,
        "mask": mask,
        "score": score,
        "measurements": measurements,
        "skeleton": skeleton,
        "skeleton_rgb": skel_rgb,
        "quality": quality,
        "error_map": err_map,
    }


@st.cache_data(show_spinner=False)
def _cached_refuge_pipeline(
    split,
    image_id,
    rgb,
    fov,
    gt_disc,
    gt_cup,
    disc_percentile,
    cup_rel_level,
    roi_radius_ratio,
):
    del split, image_id
    steps = segment_od_oc_with_steps(
        rgb,
        fov,
        disc_percentile=disc_percentile,
        cup_rel_level=cup_rel_level,
        roi_radius_ratio=roi_radius_ratio,
    )
    eval_res = (
        evaluate_refuge_prediction(
            steps["pred_disc"], steps["pred_cup"], gt_disc, gt_cup
        )
        if (gt_disc is not None and gt_cup is not None)
        else None
    )
    pred_cdr = (
        eval_res["pred_cdr"]
        if eval_res is not None
        else compute_cdr_metrics(steps["pred_disc"], steps["pred_cup"])
    )
    return {
        "steps": steps,
        "eval": eval_res,
        "pred_cdr": pred_cdr,
    }


def _colorize_heatmap(score_map, fov=None):
    """Convert a [0, 1] vesselness map into an Inferno heatmap."""
    norm_u8 = np.clip(score_map * 255.0, 0, 255).astype(np.uint8)
    colored_bgr = cv2.applyColorMap(norm_u8, cv2.COLORMAP_INFERNO)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
    if fov is not None:
        colored_rgb[~np.asarray(fov, dtype=bool)] = [12, 16, 24]
    return colored_rgb


def _render_threshold_histogram(valid_sqrt_values, otsu_raw, scaled_threshold):
    """Plot the vesselness sqrt histogram compatible with both light and dark themes."""
    fig, ax = plt.subplots(figsize=(6.4, 2.8), dpi=120)
    fig.patch.set_facecolor("#111827")
    ax.set_facecolor("#111827")

    vals = valid_sqrt_values[valid_sqrt_values > 0.01]
    if vals.size == 0:
        vals = valid_sqrt_values

    ax.hist(
        vals,
        bins=60,
        color="#38bdf8",
        alpha=0.8,
        edgecolor="none",
        label="Phân bố √v (pixel > 0.01 trong FOV)",
    )
    ax.axvline(
        otsu_raw,
        color="#fbbf24",
        linestyle="--",
        linewidth=1.6,
        label=f"Ngưỡng Otsu gốc = {otsu_raw:.4f}",
    )
    ax.axvline(
        scaled_threshold,
        color="#f43f5e",
        linestyle="-",
        linewidth=2.0,
        label=f"Ngưỡng thực tế T = {scaled_threshold:.4f}",
    )
    ax.set_title(
        "Phân bố đáp ứng mạch √v và vị trí ngưỡng cắt T",
        fontsize=9.5,
        color="#f8fafc",
        pad=8,
    )
    ax.set_xlabel("Giá trị đáp ứng √v", fontsize=8.5, color="#cbd5e1")
    ax.set_ylabel("Số lượng pixel", fontsize=8.5, color="#cbd5e1")
    ax.tick_params(colors="#cbd5e1", labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.grid(alpha=0.2, linestyle=":", color="#94a3b8")
    legend = ax.legend(fontsize=8, facecolor="#1e293b", edgecolor="#334155")
    for text in legend.get_texts():
        text.set_color("#f8fafc")
    fig.tight_layout()
    return fig


def _render_quality_and_channels_section(rgb, fov, q_report):
    """Render optical quality table and RGB channel viewer."""
    st.markdown("##### Chỉ số chất lượng quang học của ảnh")
    rows = [
        {
            "Chỉ số": item["label"],
            "Giá trị": round(item["value"], 2),
            "Đơn vị": item["unit"],
            "Nhận định": item["status"],
            "Giải thích": item["description"],
        }
        for item in q_report["assessments"]
    ]
    st.dataframe(rows, width="stretch", hide_index=True)

    st.markdown("##### Khảo sát tách kênh màu RGB & cân bằng mức xám cục bộ CLAHE")
    c_col1, c_col2 = st.columns([1.5, 1.0])
    channel_names = {
        "Kênh Xanh lá (Green — độ tương phản mạch máu cao nhất)": 1,
        "Kênh Đỏ (Red — phản xạ lớp sâu và đĩa thị)": 0,
        "Kênh Xanh dương (Blue — nhạy với tán xạ)": 2,
    }
    selected_label = c_col1.selectbox(
        "Kênh màu", list(channel_names), key="inspector_channel"
    )
    clip_val = c_col2.slider(
        "Hệ số CLAHE clipLimit",
        min_value=1.0,
        max_value=5.0,
        value=2.0,
        step=0.5,
        key="inspector_clahe_clip",
    )
    ch_idx = channel_names[selected_label]
    raw_ch = rgb[:, :, ch_idx]
    enh_ch = cv2.createCLAHE(
        clipLimit=float(clip_val), tileGridSize=(8, 8)
    ).apply(raw_ch)
    if fov is not None:
        enh_ch = enh_ch.copy()
        enh_ch[~np.asarray(fov, dtype=bool)] = 0

    img_col1, img_col2, img_col3 = st.columns(3)
    img_col1.image(rgb, caption="Ảnh gốc (RGB)", width="stretch")
    img_col2.image(raw_ch, caption="Kênh màu gốc", clamp=True, width="stretch")
    img_col3.image(
        enh_ch,
        caption=f"Sau CLAHE (clipLimit = {clip_val:.1f})",
        clamp=True,
        width="stretch",
    )
