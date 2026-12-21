"""Side-by-side inspection of labelled retinal examples."""
from collections import defaultdict

import cv2
import numpy as np
from PIL import Image
import streamlit as st

from retina.data.prep import (
    list_hrf, list_refuge2, list_idrid_segmentation, load_hrf_item,
    load_refuge2_item, load_idrid_segmentation_item,
)
from retina.idrid.models import DR_GRADE_NAMES, grading_paths
from retina.optic_disc.pipeline import (
    compute_cdr_metrics, render_od_oc_overlay, segment_od_oc_with_steps,
)
from retina.vessels.pipeline import segment
from retina.vessels.report import vessel_measurements
from retina.vessels.quality import assess_image_quality
from ui.helpers import LESION_COLOR_MAP

HRF = "Mạch máu · HRF"
DISC = "Đĩa thị và lõm đĩa thị · REFUGE2"
DR = "Mức độ bệnh võng mạc tiểu đường · IDRiD2"
GROUPS = {"h": "Khỏe mạnh", "dr": "Võng mạc tiểu đường", "g": "Glôcôm"}
VESSEL = [
    ("Diện tích mạch", "vessel_density_percent", "%", "Phần vùng võng mạc được đánh dấu là mạch máu."),
    ("Độ rộng trung bình", "mean_vessel_width_px", "px", "Độ rộng ước lượng trên ảnh, phụ thuộc độ phóng đại khi chụp."),
    ("Mật độ phân nhánh", "branching_density_per_1000px", "điểm", "Số điểm ảnh ở chỗ giao hoặc rẽ nhánh trên 1.000 điểm đường tâm. Một chỗ rẽ có thể gồm nhiều điểm."),
    ("Đầu mút", "endpoint_count", "điểm", "Số đầu đường mạch. Đoạn bị đứt khi tách ảnh cũng tạo thêm đầu mút."),
]
CUP = [
    ("Chiều cao · vCDR", "vCDR", "%", "Chiều cao vùng lõm chia cho chiều cao toàn đĩa thị."),
    ("Chiều rộng · hCDR", "hCDR", "%", "Chiều rộng vùng lõm chia cho chiều rộng toàn đĩa thị."),
    ("Diện tích lõm", "area_CDR", "%", "Phần diện tích đĩa thị nằm bên trong đường viền vàng."),
]
PHOTO = [
    ("Độ sáng", "brightness_mean", "/255", "Giá trị cao hơn cho biết ảnh sáng hơn."),
    ("Tương phản", "contrast_p90_p10", "mức xám", "Khoảng cách giữa các vùng sáng và tối. Số lớn hơn nghĩa là hai vùng khác nhau rõ hơn."),
]
REGIONS = ("Trên trái", "Trên giữa", "Trên phải", "Giữa trái", "Trung tâm",
           "Giữa phải", "Dưới trái", "Dưới giữa", "Dưới phải")


def region_crop(image, index):
    row, col = divmod(index, 3)
    h, w = image.shape[:2]
    return image[row*h//3:(row+1)*h//3, col*w//3:(col+1)*w//3]


def match_annotations(graded, annotated):
    """Only attach masks when the source files are identical across tasks."""
    candidates = defaultdict(list)
    for entry in annotated:
        candidates[entry["image_path"].stat().st_size].append(entry)
    matches = {}
    for entry in graded:
        path = entry["image_path"]
        for ann in candidates.get(path.stat().st_size, []):
            if path.read_bytes() == ann["image_path"].read_bytes():
                matches[path] = ann
                break
    return matches


@st.cache_data(show_spinner=False)
def grading_index(root):
    items = [dict(e, id=f"{split} / {e['id']}")
             for split in ("training", "test") for e in grading_paths(root, split)]
    masks = [e for split in ("training", "test") for e in list_idrid_segmentation(root, split)]
    return items, match_annotations(items, masks)


def choose_pair(root, task):
    side = st.sidebar
    if task == HRF:
        items = list_hrf(root / "HRF")
        group = side.selectbox("Nhóm đối chiếu", ["dr", "g"], format_func=GROUPS.get)
        groups = ["h", group]
        names = [GROUPS[g] for g in groups]
    elif task == DISC:
        items = list_refuge2(root / "refuge2", "train")
        groups = ["n", "g"]
        names = ["Bình thường", "Glôcôm"]
    else:
        items, matches = grading_index(root / "Idrid2")
        a = side.selectbox("Mức A", range(5), format_func=DR_GRADE_NAMES.get)
        b = side.selectbox("Mức B", [i for i in (2, 3, 4, 1, 0) if i != a],
                           format_func=DR_GRADE_NAMES.get)
        groups = [a, b]
        names = [DR_GRADE_NAMES[g] for g in groups]
    pair = []
    for letter, group, name in zip("AB", groups, names):
        if task == HRF:
            pool = [e for e in items if e["group"] == group]
        elif task == DISC:
            pool = [e for e in items if e["id"].lower().startswith(group) and e["mask_path"]]
        else:
            pool = sorted((e for e in items if e["grade"] == group),
                          key=lambda e: e["image_path"] not in matches)
        if not pool:
            raise ValueError(f"Không có ảnh mẫu cho nhóm {name}.")
        by_id = {e["id"]: e for e in pool}
        labels = {i: i + (" · Có bản đánh dấu" if task == DR and e["image_path"] in matches else "")
                  for i, e in by_id.items()}
        selected = side.selectbox(f"{letter} · {name}", list(by_id), format_func=labels.get,
                                  key=f"pair_{task}_{letter}_{group}")
        entry = dict(by_id[selected])
        if task == DR:
            entry["annotation"] = matches.get(entry["image_path"])
        pair.append(entry)
    return pair, names


def lesion_view(entry):
    ann = entry["annotation"]
    if ann is None:
        with Image.open(entry["image_path"]) as img:
            rgb = np.asarray(img.convert("RGB"))
        return rgb, rgb, {}, "Chưa có bản đánh dấu khớp ảnh. Đang hiện ảnh gốc."
    if entry["image_path"].read_bytes() != ann["image_path"].read_bytes():
        raise ValueError("Ảnh nguồn đã thay đổi. Không thể ghép nhãn.")
    item = load_idrid_segmentation_item(ann)
    rgb = item["rgb"]
    marked = rgb.copy()
    areas = {}
    for key in ("MA", "HE", "EX", "SE"):
        mask = item["masks"][key]
        if mask is None:
            continue
        areas[key] = int(mask.sum())
        if areas[key]:
            counts = [region_crop(mask, i).sum() for i in range(9)]
            areas[key + "_region"] = REGIONS[int(np.argmax(counts))]
        marked[mask] = LESION_COLOR_MAP[key][1]
        # Outline small markings so they remain visible at preview resolution.
        contours, _ = cv2.findContours(mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(marked, contours, -1, LESION_COLOR_MAP[key][1], 4)
    return rgb, marked, areas, f"Bản đánh dấu {ann['id']} · Viền tô dày để dễ nhìn."


def preview(rgb):
    scale = min(1, 1600 / max(rgb.shape[:2]))
    return cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


@st.cache_data(max_entries=8, show_spinner=False)
def inspect_sample(task, entry, machine):
    note = ""
    if task == DR:
        rgb, marked, values, note = lesion_view(entry)
        fov = np.max(rgb, axis=2) > 8
    elif task == HRF:
        data = load_hrf_item(entry)
        rgb, fov = data["rgb"], data["fov"]
        mask = segment(rgb, fov, normalize_scale=True)[0] if machine else data["gt"]
        values, _ = vessel_measurements(mask, fov)
        marked = rgb.copy()
        marked[mask] = (rgb[mask] * .25 + np.array([30, 185, 152])).astype(np.uint8)
    else:
        data = load_refuge2_item(entry)
        rgb, fov = data["rgb"], data["fov"]
        if machine:
            result = segment_od_oc_with_steps(rgb, fov)
            disc, cup = result["pred_disc"], result["pred_cup"]
        else:
            disc, cup = data["gt_disc"], data["gt_cup"]
        if not disc.any() or not (cup & disc).any():
            raise ValueError(f"Ảnh {entry['id']} thiếu vùng đĩa hoặc lõm. Hãy đổi ảnh hoặc nguồn đo.")
        ratios = compute_cdr_metrics(disc, cup)
        values = {key: ratios[key] * 100 for _, key, _, _ in CUP}
        marked = render_od_oc_overlay(rgb, disc, cup)
    quality = assess_image_quality(rgb, fov)
    if task == DISC:
        x, y, w, h = cv2.boundingRect(disc.astype("uint8"))
        cx, cy, r = x + w // 2, y + h // 2, int(.85 * max(w, h))
        box = np.s_[max(0, cy-r):cy+r, max(0, cx-r):cx+r]
        raw, marked = rgb[box], marked[box]
        note = "Cắt quanh đĩa thị của từng ảnh. So tỷ lệ, không so kích thước trên màn hình."
    else:
        raw = rgb
    return preview(rgb), preview(raw), preview(marked), values, note, quality


def differences(fields, first, second):
    rows = []
    for title, key, unit, explanation in fields:
        a, b = first[key], second[key]
        delta = round(b - a, 2)
        direction = "cao hơn" if delta > 0 else "thấp hơn"
        suffix = "điểm phần trăm" if unit == "%" else unit
        change = f"B {direction} {abs(delta):g} {suffix}" if delta else "Bằng nhau khi làm tròn"
        rows.append((title, f"{a:.2f} {unit}", f"{b:.2f} {unit}", change, explanation))
    return rows


def render_comparison_page(root):
    task = st.sidebar.selectbox("Nội dung so sánh", [HRF, DISC, DR])
    pair, names = choose_pair(root, task)
    source = "Bản đánh dấu có sẵn"
    if task != DR:
        source = st.sidebar.radio("Nguồn đo", [source, "Thuật toán của đồ án"])
    machine = source == "Thuật toán của đồ án"
    st.caption(f"SO SÁNH HAI MẮT   /   {task}")
    st.title(f"{names[0]} và {names[1]}")
    st.caption("Hai ảnh mẫu độc lập. Tên nhóm lấy từ dữ liệu. Chênh lệch giữa hai ảnh không chứng minh nguyên nhân hay diễn tiến bệnh.")
    if task == HRF:
        hint = "Xanh ngọc là mạch máu. Quan sát độ rộng và các nhánh nhỏ ở rìa ảnh."
        if machine:
            hint += " Máy tách mạch với chuẩn hóa tỷ lệ và thông số mặc định."
    elif task == DISC:
        hint = "Viền xanh bao quanh đĩa thị. Viền vàng bao quanh vùng lõm. Hãy xem vùng vàng chiếm bao nhiêu phần bên trong viền xanh."
    else:
        hint = "Mức 0 chỉ có nghĩa là không có bệnh võng mạc tiểu đường theo nhãn. Chọn mức 2 hoặc 3 có bản đánh dấu để xem vị trí tổn thương."
    views = ["Vùng đánh dấu", "Ảnh gốc"] + (["Phóng to đĩa thị"] if task == DISC else [])
    mode = st.segmented_control("Cách xem", views, default=views[0], key=f"view_{task}",
                                label_visibility="collapsed") or views[0]
    st.write(hint if mode == views[0] else "Đang xem ảnh không tô màu. Số đo bên dưới vẫn dùng cùng nguồn.")
    if task == DR and mode == views[0]:
        st.caption("Xanh lục · Vi phình mạch　 Đỏ · Xuất huyết　 Vàng · Xuất tiết cứng　 Xanh lam · Xuất tiết mềm")
    focus = st.sidebar.selectbox("Phóng to cùng vùng trên hai ảnh", ["Toàn khung", *REGIONS])
    if focus != "Toàn khung":
        st.caption(f"Đang xem ô {focus.lower()} trong lưới 3 × 3. Hai ảnh chưa căn chỉnh giải phẫu. Số đo vẫn tính trên toàn ảnh.")
    with st.spinner("Đang đọc và đo hai ảnh…"):
        results = [inspect_sample(task, e, machine) for e in pair]
    for col, letter, name, entry, result in zip(st.columns(2), "AB", names, pair, results):
        full, raw, marked, values, note, quality = result
        with col:
            st.markdown(f"**{letter} · {name}**　{entry['id']}")
            image = marked if mode == views[0] else full if mode == views[1] else raw
            if focus != "Toàn khung":
                image = region_crop(image, REGIONS.index(focus))
            st.image(image, width="stretch")
            if note:
                st.caption(note)
            alerts = [q["status"] for q in quality["assessments"] if q["level"] == "alert"]
            if alerts:
                st.warning("Kiểm tra chất lượng ảnh · " + ", ".join(alerts))
    st.subheader("Hai ảnh khác nhau ở đâu?")
    a, b = [r[3] for r in results]
    summary = [task, source] + [f"{letter} · {name} · {item['id']}" for letter, name, item in zip("AB", names, pair)]
    if task == DR:
        st.caption("Nhãn từ IDRiD2. Diện tích tính bằng số điểm ảnh trên bản đánh dấu gốc, không tính nét viền minh họa.")
        rows = []
        for field, title in [("grade", "Mức bệnh (0–4)"), ("edema_risk", "Nhãn nguy cơ phù hoàng điểm (0–2)")]:
            x, y = [item[field] for item in pair]
            change = "Cùng mức" if x == y else f"B ở mức {'cao' if y > x else 'thấp'} hơn A"
            rows.append((title, str(x), str(y), change, "Nhãn phân nhóm có sẵn, không phải điểm dự đoán."))
        for key, color in zip(("MA", "HE", "EX", "SE"), ("Xanh lục", "Đỏ", "Vàng", "Xanh lam")):
            title = LESION_COLOR_MAP[key][0]
            locations = [f"{letter} · {d[key + '_region']}" for letter, d in zip("AB", (a, b))
                         if key + "_region" in d]
            detail = color + " · Diện tích được đánh dấu."
            if locations:
                detail += " Ô có nhiều điểm được tô nhất trên ảnh đầy đủ — " + ", ".join(locations) + "."
            if key in a and key in b:
                rows += differences([(title, key, "px", detail)], a, b)
            else:
                rows.append((title, *[f"{d[key]} px" if key in d else "Chưa có nhãn" for d in (a, b)],
                             "Chưa đủ dữ liệu để so", detail + " Thiếu nhãn không có nghĩa là không có tổn thương."))
    else:
        st.caption(f"Nguồn đo · {source}. Các tỷ lệ được so bằng điểm phần trăm. Ví dụ 12% so với 10% là cao hơn 2 điểm phần trăm.")
        rows = differences(VESSEL if task == HRF else CUP, a, b)
    for title, x, y, change, explanation in rows:
        with st.container(border=True):
            left, right = st.columns([3, 2])
            left.markdown(f"**{title}**")
            right.markdown(f"**{change}**")
            left.write(f"A · {x}　 /　 B · {y}")
            st.caption(explanation)
        summary.append(f"{title} | A: {x} | B: {y} | {change}. {explanation}")
    with st.expander("Điều kiện chụp có ảnh hưởng gì?"):
        st.write("Độ sáng, độ nét và góc chụp có thể làm mạch trông khác nhau hoặc làm máy bỏ sót chi tiết. Các số dưới đây mô tả ảnh, không đo mức bệnh.")
        for title, x, y, change, explanation in differences(PHOTO, *[r[5]["indicators"] for r in results]):
            st.write(f"**{title}** · A {x} · B {y}")
            st.caption(explanation)
    notes = st.text_area("Ghi chú khi đọc ảnh", key="note_" + task + source + "_".join(e["id"] for e in pair),
                         placeholder="Ví dụ: kiểm tra lại những nhánh nhỏ ở rìa ảnh B.")
    summary.extend(["Ghi chú: " + notes, "Hai ảnh mẫu độc lập. Chỉ phục vụ học tập, không dùng để chẩn đoán."])
    ids = "_".join(e["id"].replace(" / ", "_") for e in pair)
    st.download_button("Tải phiếu so sánh và ghi chú", "\n".join(summary).encode("utf-8-sig"),
                       file_name=f"doi_chieu_{ids}.txt", mime="text/plain")
