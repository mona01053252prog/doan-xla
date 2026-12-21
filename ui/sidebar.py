from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

from retina.data.prep import (
    list_hrf,
    list_idrid_segmentation,
    list_refuge2,
    load_hrf_item,
    load_idrid_segmentation_item,
    load_refuge2_item,
    load_split,
)
from retina.idrid.models import grading_paths


TASK_NAMES = {
    "Mạch máu - DRIVE": "Tách mạch máu · DRIVE",
    "Mạch máu - HRF (đánh giá ngoài)": "Kiểm tra trên ảnh HRF",
    "Đĩa thị & Lõm đĩa thị (Glaucoma) - REFUGE2": "Đo đĩa thị và lõm đĩa thị",
    "Ground truth tổn thương/cấu trúc - IDRiD2": "Xem vùng tổn thương",
    "Phân độ DR - IDRiD2": "Thử phân độ bệnh",
}


def select_dataset(archive_dir: Path, output_dir: Path):
    st.sidebar.caption("Chọn nội dung và ảnh mẫu. Kết quả tự cập nhật khi bạn thay đổi lựa chọn.")
    split = None
    report_dir = None

    task = st.sidebar.selectbox(
        "Bạn muốn xem gì?",
        [
            "Mạch máu - DRIVE",
            "Mạch máu - HRF (đánh giá ngoài)",
            "Đĩa thị & Lõm đĩa thị (Glaucoma) - REFUGE2",
            "Ground truth tổn thương/cấu trúc - IDRiD2",
            "Phân độ DR - IDRiD2",
        ],
        format_func=TASK_NAMES.get,
        key="task_selector",
    )

    if task == "Mạch máu - DRIVE":
        split = st.sidebar.selectbox(
            "Tập dữ liệu DRIVE", ["training", "test"], key="drive_split",
            format_func=lambda x: "Huấn luyện · Có đáp án" if x == "training" else "Kiểm tra · Không có đáp án"
        )
        root = archive_dir / "DRIVE"
        items = load_split(str(root), split)
        if not items:
            st.error(f"Không tìm thấy ảnh trong {root / split / 'images'}")
            st.stop()
        image_id = st.sidebar.selectbox(
            "Mã ảnh", [item["id"] for item in items], key="drive_image_id"
        )
        item = next(value for value in items if value["id"] == image_id)
        dataset_name = f"DRIVE / {split}"
        report_dir = output_dir / "medical_reports" / "DRIVE" / split
        is_vessel_task = True
    elif task == "Mạch máu - HRF (đánh giá ngoài)":
        root = archive_dir / "HRF"
        try:
            items = list_hrf(root)
        except (FileNotFoundError, ValueError) as error:
            st.error(str(error))
            st.stop()
        group_labels = {
            "h": "Khỏe mạnh (Healthy)",
            "dr": "Võng mạc tiểu đường (DR)",
            "g": "Tăng nhãn áp (Glaucoma)",
        }
        image_id = st.sidebar.selectbox(
            "Mã ảnh HRF",
            [item["id"] for item in items],
            format_func=lambda x: (
                f"{x} ({group_labels.get(x.rsplit('_', 1)[-1].lower(), x)})"
            ),
            key="hrf_image_id",
        )
        item = load_hrf_item(next(value for value in items if value["id"] == image_id))
        dataset_name = "HRF / external"
        report_dir = output_dir / "medical_reports" / "HRF" / "external"
        is_vessel_task = True
    elif task == "Đĩa thị & Lõm đĩa thị (Glaucoma) - REFUGE2":
        split = st.sidebar.selectbox(
            "Tập dữ liệu REFUGE2", ["train", "val", "test"], key="refuge_split"
        )
        root = archive_dir / "refuge2"
        try:
            items = list_refuge2(root, split)
        except (FileNotFoundError, ValueError) as error:
            st.error(str(error))
            st.stop()
        group_by_id = {entry["id"]: entry["group"] for entry in items}
        image_id = st.sidebar.selectbox(
            "Mã ảnh REFUGE2",
            [entry["id"] for entry in items],
            format_func=lambda x: f"{x} ({group_by_id.get(x, '')})",
            key="refuge_image_id",
        )
        item = load_refuge2_item(next(entry for entry in items if entry["id"] == image_id))
        dataset_name = f"REFUGE2 / {split} ({item['group']})"
        is_vessel_task = False
    elif task == "Phân độ DR - IDRiD2":
        split = st.sidebar.selectbox(
            "Tập dữ liệu IDRiD2", ["test", "training"], key="grading_split"
        )
        root = archive_dir / "Idrid2"
        try:
            items = grading_paths(root, split)
        except (FileNotFoundError, ValueError) as error:
            st.error(str(error))
            st.stop()
        image_id = st.sidebar.selectbox(
            "Mã ảnh", [entry["id"] for entry in items], key="grading_image_id"
        )
        item = dict(next(entry for entry in items if entry["id"] == image_id))
        with Image.open(item["image_path"]) as source:
            item["rgb"] = np.asarray(source.convert("RGB"))
        item["fov"] = np.max(item["rgb"], axis=2) > 8
        dataset_name = f"IDRiD2 Phân độ DR / {split}"
        is_vessel_task = False
    else:
        split = st.sidebar.selectbox(
            "Tập dữ liệu IDRiD2", ["training", "test"], key="idrid_split"
        )
        root = archive_dir / "Idrid2"
        try:
            items = list_idrid_segmentation(str(root), split)
        except (FileNotFoundError, ValueError) as error:
            st.error(str(error))
            st.stop()
        image_id = st.sidebar.selectbox(
            "Mã ảnh", [item["id"] for item in items], key="idrid_image_id"
        )
        item = load_idrid_segmentation_item(
            next(value for value in items if value["id"] == image_id)
        )
        item["fov"] = np.max(item["rgb"], axis=2) > 8
        dataset_name = f"IDRiD2 Phân đoạn tổn thương / {split}"
        is_vessel_task = False

    return (
        task,
        split,
        image_id,
        item,
        dataset_name,
        report_dir,
        is_vessel_task,
    )
