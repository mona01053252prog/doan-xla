"""Tao bao cao ho tro phan tich anh day mat tu pipeline Frangi."""
import argparse
import csv
from datetime import datetime
import html
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.morphology import dilation, disk, skeletonize

from ..data.prep import load_split
from .pipeline import create_error_map, metrics, segment


MEASUREMENT_METADATA = [
    (
        "vessel_density_percent",
        "Mật độ diện tích mạch máu (Vessel Density)",
        "%",
        "Tỷ lệ phần trăm diện tích vùng võng mạc (FOV) được bao phủ bởi hệ mạch máu.",
    ),
    (
        "skeleton_length_px",
        "Tổng chiều dài trục mạch (Skeleton Length)",
        "px",
        "Tổng số pixel dọc theo tâm mạch sau khi làm mảnh hình thái học (skeletonization).",
    ),
    (
        "mean_vessel_width_px",
        "Khẩu kính mạch trung bình (Mean Caliber)",
        "px",
        "Độ rộng mạch máu trung bình ước lượng qua phép biến đổi khoảng cách Euclidean (2 × EDT).",
    ),
    (
        "max_vessel_width_px",
        "Khẩu kính mạch lớn nhất (Max Caliber)",
        "px",
        "Độ rộng tại nhánh mạch chính lớn nhất xuất phát gần vùng đĩa thị.",
    ),
    (
        "std_vessel_width_px",
        "Độ biến thiên khẩu kính mạch (Caliber Std)",
        "px",
        "Độ lệch chuẩn bề rộng mạch (phản ánh sự chênh lệch giữa mạch chính và mao mạch nhánh).",
    ),
    (
        "branch_points",
        "Số điểm phân nhánh (Bifurcations / Crossings)",
        "điểm",
        "Số vị trí giao cắt hoặc chia nhánh trên cây khung xương mạch (lân cận ≥ 3 nhánh).",
    ),
    (
        "endpoint_count",
        "Số điểm tận cùng (Terminal Endpoints)",
        "điểm",
        "Số đầu mút kết thúc của các nhánh mao mạch hoặc đoạn mạch đứt gãy.",
    ),
    (
        "branching_density_per_1000px",
        "Mật độ phân nhánh quy chuẩn",
        "điểm / 1000px",
        "Số điểm phân nhánh trung bình trên mỗi 1000 pixel chiều dài mạng mạch.",
    ),
    (
        "connected_components",
        "Số thành phần mạch liên thông",
        "vùng",
        "Số nhánh/cây mạch liên thông độc lập (càng ít chứng tỏ mạng mạch càng liền mạch).",
    ),
    (
        "relative_tortuosity",
        "Chỉ số độ phức tạp / chiều dài tương đối",
        "tỷ số",
        "Tỷ số giữa tổng chiều dài skeleton và đường chéo khung ảnh chuẩn hóa.",
    ),
]


def vessel_measurements(mask, fov):
    """Tinh cac dac trung hinh hoc mang mach, khong phai chi so chan doan."""
    valid = np.ones_like(mask, dtype=bool) if fov is None else fov.astype(bool)
    binary = mask.astype(bool) & valid
    skeleton = skeletonize(binary)
    neighbors = ndimage.convolve(
        skeleton.astype(np.uint8), np.ones((3, 3), dtype=np.uint8), mode="constant"
    )
    branch_mask = skeleton & (neighbors >= 4)
    endpoint_mask = skeleton & (neighbors == 2)
    branch_points = int(np.count_nonzero(branch_mask))
    endpoint_count = int(np.count_nonzero(endpoint_mask))

    distance = ndimage.distance_transform_edt(binary)
    widths = 2.0 * distance[skeleton]
    component_count = int(ndimage.label(binary)[1])
    length = float(skeleton.sum())
    density = float(binary.sum() / max(valid.sum(), 1) * 100.0)
    mean_width = float(widths.mean()) if widths.size else 0.0
    max_width = float(widths.max()) if widths.size else 0.0
    std_width = float(widths.std()) if widths.size else 0.0
    tortuosity = float(
        length / max(np.sqrt(binary.shape[0] ** 2 + binary.shape[1] ** 2), 1.0)
    )
    branch_density = float(branch_points / max(length, 1.0) * 1000.0) if length > 0 else 0.0

    return {
        "vessel_density_percent": density,
        "skeleton_length_px": length,
        "mean_vessel_width_px": mean_width,
        "max_vessel_width_px": max_width,
        "std_vessel_width_px": std_width,
        "branch_points": branch_points,
        "endpoint_count": endpoint_count,
        "branching_density_per_1000px": branch_density,
        "connected_components": component_count,
        "relative_tortuosity": tortuosity,
    }, skeleton


def render_skeleton_topology(skeleton, fov=None):
    """Render an annotated RGB skeleton image highlighting branch points and endpoints."""
    skel = np.asarray(skeleton, dtype=bool)
    canvas = np.zeros(skel.shape + (3,), dtype=np.uint8)
    if fov is not None:
        canvas[np.asarray(fov, dtype=bool)] = [15, 23, 42]

    neighbors = ndimage.convolve(
        skel.astype(np.uint8), np.ones((3, 3), dtype=np.uint8), mode="constant"
    )
    branch_mask = skel & (neighbors >= 4)
    endpoint_mask = skel & (neighbors == 2)

    thick_skel = dilation(skel, disk(1)) if max(skel.shape) > 900 else skel
    canvas[thick_skel] = [56, 189, 248]

    branch_dots = dilation(branch_mask, disk(2 if max(skel.shape) > 900 else 1))
    endpoint_dots = dilation(endpoint_mask, disk(2 if max(skel.shape) > 900 else 1))
    canvas[endpoint_dots] = [250, 204, 21]
    canvas[branch_dots] = [244, 63, 94]
    return canvas


def _overlay(rgb, mask, color=(0, 230, 118), alpha=0.65):
    """Blend predicted vessel mask onto the retinal image using high-contrast clinical green."""
    result = rgb.astype(np.float32).copy()
    mask_bool = np.asarray(mask, dtype=bool)
    alpha = float(np.clip(alpha, 0.0, 1.0))
    color_arr = np.asarray(color, dtype=np.float32)
    result[mask_bool] = result[mask_bool] * (1.0 - alpha) + color_arr * alpha
    return np.clip(result, 0, 255).astype(np.uint8)


def create_report(
    item,
    output_dir,
    min_size=100,
    factor=0.4,
    clip_limit=2.0,
    normalize_scale=False,
    overlay_color=(0, 230, 118),
    overlay_alpha=0.65,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    mask, score = segment(
        item["rgb"],
        item["fov"],
        min_size=min_size,
        factor=factor,
        clip_limit=clip_limit,
        normalize_scale=normalize_scale,
    )
    measurements, skeleton = vessel_measurements(mask, item["fov"])
    quality = None
    if item.get("gt") is not None:
        quality = metrics(mask, item["gt"], score, item["fov"])

    image_id = str(item["id"])
    overlay_img = _overlay(
        item["rgb"], mask, color=overlay_color, alpha=overlay_alpha
    )
    skel_rgb = render_skeleton_topology(skeleton, item.get("fov"))

    Image.fromarray(overlay_img).save(output_dir / f"{image_id}_overlay.png")
    Image.fromarray((mask * 255).astype(np.uint8)).save(
        output_dir / f"{image_id}_vessel_map.png"
    )
    Image.fromarray(skel_rgb).save(output_dir / f"{image_id}_skeleton.png")

    error_figure_html = ""
    if item.get("gt") is not None:
        err_map = create_error_map(mask, item["gt"], item.get("fov"))
        Image.fromarray(err_map).save(output_dir / f"{image_id}_error_map.png")
        error_figure_html = (
            f'<figure><img src="{html.escape(image_id)}_error_map.png">'
            "<figcaption>4. Bản đồ đối chiếu Ground Truth<br>"
            '<span class="subcap">Trắng: Đúng mạch | Đỏ: Dư (FP) | Xanh: Sót (FN)</span>'
            "</figcaption></figure>"
        )

    rows = [{"image_id": image_id, "source": "prediction", **measurements}]
    with (output_dir / f"{image_id}_measurements.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    metric_labels_vi = {
        "Dice": ("Hệ số tương đồng Dice (F1-Score)", "Độ trùng khớp tổng thể giữa mạch dự đoán và Ground Truth"),
        "IoU": ("Chỉ số giao trên hợp (Jaccard / IoU)", "Tỷ lệ diện tích vùng giao trên vùng hợp"),
        "Precision": ("Tỷ lệ tô đúng (Precision)", "Trong các điểm đã tô, tỷ lệ điểm thực sự là mạch máu"),
        "Sens": ("Độ nhạy (Sensitivity / Recall)", "Tỷ lệ pixel mạch máu thực tế được phát hiện đúng"),
        "Spec": ("Độ đặc hiệu (Specificity)", "Tỷ lệ pixel nền võng mạc được loại trừ đúng"),
        "Acc": ("Độ chính xác toàn cục (Accuracy)", "Tỷ lệ phân loại đúng trên toàn vùng FOV"),
        "AUC": ("Diện tích dưới đường cong ROC (AUC)", "Khả năng phân tách mạch/nền của đáp ứng bộ lọc Frangi"),
    }

    quality_html = ""
    if quality:
        q_rows = []
        for key in ("Dice", "IoU", "Sens", "Precision", "Spec", "Acc", "AUC"):
            if key not in quality:
                continue
            val = quality[key]
            name_vi, desc_vi = metric_labels_vi.get(key, (key, ""))
            pct = max(0.0, min(100.0, val * 100.0)) if np.isfinite(val) else 0.0
            q_rows.append(
                f"<tr>"
                f"<td><b>{html.escape(name_vi)}</b><br><small>{html.escape(desc_vi)}</small></td>"
                f"<td class='num'>{val:.4f}</td>"
                f"<td><div class='bar-bg'><div class='bar-fill' style='width:{pct:.1f}%'></div></div></td>"
                f"</tr>"
            )
        quality_html = (
            "<h2>II. Đánh giá kiểm định định lượng (Đối chiếu Ground Truth)</h2>"
            "<table><thead><tr><th>Chỉ số đánh giá</th><th>Giá trị</th><th>Biểu đồ tỷ lệ</th></tr></thead>"
            f"<tbody>{''.join(q_rows)}</tbody></table>"
        )

    measurement_rows_html = []
    for key, label_vi, unit_vi, desc_vi in MEASUREMENT_METADATA:
        if key not in measurements:
            continue
        val = measurements[key]
        val_str = f"{int(val)}" if key in ("branch_points", "endpoint_count", "connected_components") else f"{val:.2f}"
        measurement_rows_html.append(
            f"<tr>"
            f"<td><b>{html.escape(label_vi)}</b></td>"
            f"<td class='num'>{val_str}</td>"
            f"<td>{html.escape(unit_vi)}</td>"
            f"<td><small>{html.escape(desc_vi)}</small></td>"
            f"</tr>"
        )

    grid_cols = 4 if error_figure_html else 3
    timestamp_str = datetime.now().strftime("%d/%m/%Y %H:%M")
    h, w = item["rgb"].shape[:2]
    scale_note = "Bật (Chuẩn hóa FOV ~540px)" if normalize_scale else "Tắt (Giữ nguyên pixel gốc)"

    page = f"""<!doctype html>
<html lang="vi"><head><meta charset="utf-8">
<title>Phiếu Phân Tích Hình Ảnh Võng Mạc - {html.escape(image_id)}</title>
<style>
  @page {{ size: A4 landscape; margin: 12mm; }}
  body {{
    font-family: "Segoe UI", Roboto, Arial, sans-serif;
    max-width: 1240px;
    margin: 20px auto;
    padding: 0 16px;
    color: #0f172a;
    background: #f8fafc;
    line-height: 1.45;
  }}
  .sheet {{
    background: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 10px;
    padding: 24px 28px;
    box-shadow: 0 4px 16px rgba(15, 23, 42, 0.06);
  }}
  .header {{
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    border-bottom: 3px solid #0284c7;
    padding-bottom: 14px;
    margin-bottom: 18px;
  }}
  .header-left h1 {{
    margin: 0 0 4px 0;
    font-size: 22px;
    color: #0f172a;
    text-transform: uppercase;
    letter-spacing: 0.4px;
  }}
  .header-left p {{
    margin: 0;
    color: #475569;
    font-size: 13px;
  }}
  .meta-box {{
    background: #f1f5f9;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 8px 14px;
    font-size: 12.5px;
    min-width: 280px;
  }}
  .meta-box div {{ margin: 2px 0; }}
  h2 {{
    font-size: 16px;
    color: #0369a1;
    border-bottom: 1.5px solid #e2e8f0;
    padding-bottom: 6px;
    margin-top: 22px;
  }}
  .images {{
    display: grid;
    grid-template-columns: repeat({grid_cols}, 1fr);
    gap: 14px;
    margin: 14px 0 20px 0;
  }}
  figure {{
    margin: 0;
    background: #0f172a;
    border-radius: 8px;
    overflow: hidden;
    border: 1px solid #334155;
    display: flex;
    flex-direction: column;
  }}
  img {{
    width: 100%;
    aspect-ratio: 1 / 1;
    object-fit: contain;
    background: #090d16;
  }}
  figcaption {{
    text-align: center;
    font-weight: 600;
    font-size: 13px;
    padding: 8px 6px;
    color: #f8fafc;
    background: #1e293b;
  }}
  .subcap {{
    font-weight: 400;
    font-size: 11px;
    color: #94a3b8;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin-bottom: 18px;
    font-size: 13.5px;
  }}
  th, td {{
    border: 1px solid #cbd5e1;
    padding: 8px 12px;
    text-align: left;
    vertical-align: middle;
  }}
  th {{
    background: #f1f5f9;
    color: #1e293b;
    font-weight: 600;
  }}
  td.num {{
    font-family: "Consolas", monospace;
    font-weight: 700;
    font-size: 14px;
    color: #0369a1;
    text-align: right;
    white-space: nowrap;
  }}
  small {{ color: #64748b; }}
  .bar-bg {{
    width: 100%;
    height: 10px;
    background: #e2e8f0;
    border-radius: 5px;
    overflow: hidden;
  }}
  .bar-fill {{
    height: 100%;
    background: linear-gradient(90deg, #0284c7, #10b981);
  }}
  .notice {{
    background: #f8fafc;
    padding: 12px 16px;
    border-left: 4px solid #0284c7;
    border-radius: 4px;
    font-size: 12.5px;
    color: #475569;
    margin-top: 16px;
  }}
</style></head><body>
<div class="sheet">
  <div class="header">
    <div class="header-left">
      <h1>Phiếu Phân Tích Hình Thái Mạng Mạch Máu Võng Mạc</h1>
      <p>Hệ thống Xử lý ảnh Nhãn khoa Kỹ thuật số • Thuật toán Frangi Đa tỷ lệ & Hình thái học</p>
    </div>
    <div class="meta-box">
      <div><b>Mã hồ sơ ảnh:</b> {html.escape(image_id)}</div>
      <div><b>Độ phân giải:</b> {w} × {h} px</div>
      <div><b>Tham số xử lý:</b> CLAHE={clip_limit:.1f} | Factor={factor:.2f} | MinSize={int(min_size)}px</div>
      <div><b>Chuẩn hóa tỷ lệ:</b> {scale_note}</div>
      <div><b>Thời gian xuất:</b> {timestamp_str}</div>
    </div>
  </div>

  <h2>I. Trực quan hóa kết quả phân đoạn & Khung xương mạng mạch</h2>
  <div class="images">
    <figure>
      <img src="{html.escape(image_id)}_overlay.png">
      <figcaption>1. Chồng lớp mạch máu (Overlay)<br><span class="subcap">Màu xanh lục tương phản cao trên nền võng mạc</span></figcaption>
    </figure>
    <figure>
      <img src="{html.escape(image_id)}_vessel_map.png">
      <figcaption>2. Bản đồ nhị phân (Vessel Mask)<br><span class="subcap">Sau ngưỡng Otsu × {factor:.2f} & lọc hình thái học</span></figcaption>
    </figure>
    <figure>
      <img src="{html.escape(image_id)}_skeleton.png">
      <figcaption>3. Cây khung xương mạch (Skeleton)<br><span class="subcap">Đỏ: Điểm phân nhánh | Vàng: Điểm tận cùng</span></figcaption>
    </figure>
    {error_figure_html}
  </div>

  <h2>II. Bảng đo đạc đặc trưng hình học giải phẫu (Retinal Vascular Morphometry)</h2>
  <table>
    <thead>
      <tr>
        <th style="width:32%">Thông số hình học mạng mạch</th>
        <th style="width:12%; text-align:right">Giá trị đo</th>
        <th style="width:12%">Đơn vị</th>
        <th>Ý nghĩa kỹ thuật & Hỗ trợ bác sĩ quan sát</th>
      </tr>
    </thead>
    <tbody>
      {''.join(measurement_rows_html)}
    </tbody>
  </table>

  {quality_html}

  <div class="notice">
    <b>Ghi chú chuyên môn:</b> Phiếu phân tích tự động này cung cấp các số đo hình thái học khách quan từ ảnh đáy mắt nhằm hỗ trợ bác sĩ nhãn khoa quan sát hệ mạch máu. Kết quả phụ thuộc vào chất lượng quang học của ảnh chụp và cấu hình tham số xử lý ảnh; bác sĩ lâm sàng cần đối chiếu trực tiếp với ảnh gốc và triệu chứng lâm sàng.
  </div>
</div>
</body></html>"""
    (output_dir / f"{image_id}_report.html").write_text(page, encoding="utf-8")
    return mask, measurements, quality


def print_result(item, output_dir, measurements, quality):
    """In ket qua truc tiep de theo doi trong terminal VS Code."""
    image_id = item["id"]
    output_dir = Path(output_dir)
    print()
    print("=" * 68)
    print("PHAN TICH MANG MACH MAU VONG MAC")
    print("=" * 68)
    print(f"Ma anh              : {image_id}")
    print(f"Trang thai          : Da hoan tat")
    print(f"Kich thuoc anh      : {item['rgb'].shape[1]} x {item['rgb'].shape[0]}")
    print()
    print("DAC TRUNG HINH HOC TU MASK DU DOAN")
    print("-" * 68)
    for key, label, unit, _ in MEASUREMENT_METADATA:
        if key in measurements:
            print(f"{label:<44}: {measurements[key]:.4f} {unit}")
    if quality:
        print()
        print("DANH GIA CHAT LUONG (CO GROUND TRUTH)")
        print("-" * 68)
        for key, value in quality.items():
            print(f"{key:<38}: {value:.4f}")
    else:
        print()
        print("DANH GIA CHAT LUONG")
        print("-" * 68)
        print("Khong co ground truth: khong tinh Dice, IoU, Sens, Spec, AUC.")
    print()
    print("CANH BAO: Ket qua chi ho tro phan tich anh, khong thay the chan doan y khoa.")
    print()
    print("CAC FILE DA XUAT")
    print("-" * 68)
    for suffix in ("_overlay.png", "_vessel_map.png", "_skeleton.png", "_measurements.csv", "_report.html"):
        print(output_dir / f"{image_id}{suffix}")
    print("=" * 68)


def main():
    parser = argparse.ArgumentParser(description="Tao bao cao phan tich mach mau DRIVE")
    base = Path(__file__).resolve().parents[2]
    parser.add_argument("--root", default=str(base / "archive" / "DRIVE"))
    parser.add_argument("--split", choices=("training", "test"), default="training")
    parser.add_argument("--image-id", default=None)
    parser.add_argument("--output", default=str(base / "output" / "medical_reports"))
    args = parser.parse_args()
    items = load_split(args.root, args.split)
    image_id = args.image_id or items[0]["id"]
    item = next((value for value in items if value["id"] == image_id), None)
    if item is None:
        raise SystemExit(f"Khong tim thay anh {image_id} trong split {args.split}")
    _, measurements, quality = create_report(item, args.output)
    print_result(item, args.output, measurements, quality)


if __name__ == "__main__":
    main()
