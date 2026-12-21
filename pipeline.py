"""Pipeline phan doan mach mau vong mac (DRIVE/HRF) bang phuong phap co dien.
Chay: python3 pipeline.py <thu_muc_DRIVE> <thu_muc_ra>
Cac buoc: kenh xanh -> CLAHE -> Gaussian Blur -> Frangi -> Otsu -> hinh thai hoc -> danh gia.
"""
import sys, os, csv
import numpy as np, cv2
from scipy import ndimage
from skimage.filters import frangi, threshold_otsu
from skimage.morphology import opening, disk
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_prep import load_split

REFERENCE_FOV_DIAMETER = 540.0


def _estimate_fov_diameter(fov):
    """Estimate retinal field diameter in pixels from the FOV mask."""
    if fov is None or not np.any(fov):
        return REFERENCE_FOV_DIAMETER
    ys, xs = np.where(fov)
    span_x = float(xs.max() - xs.min() + 1)
    span_y = float(ys.max() - ys.min() + 1)
    return max(span_x, span_y, 1.0)


def green_otsu(rgb, fov, clip_limit=2.0):
    g = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(8, 8)).apply(rgb[:, :, 1])
    t = threshold_otsu(g[fov])
    return (g < t) & fov


def vesselness(rgb, fov, clip_limit=2.0):
    g = rgb[:, :, 1]
    g = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(8, 8)).apply(g)
    g = cv2.GaussianBlur(g, (3, 3), 0).astype(float) / 255.0
    # thu nho FOV de tranh vien vong tron cho phan ung manh
    fov_in = cv2.erode(
        fov.astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)),
    ).astype(bool)
    bg = g[fov].mean() if np.any(fov) else 0.0
    g = np.where(fov, g, bg)
    v = frangi(g, sigmas=[1.5, 2, 2.5, 3], black_ridges=True)
    v[~fov_in] = 0
    return v, fov_in


def segment_with_steps(
    rgb,
    fov,
    min_size=100,
    factor=0.4,
    clip_limit=2.0,
    normalize_scale=False,
):
    """Run the full vessel segmentation pipeline and return intermediate stages."""
    if fov is None:
        fov = np.max(rgb, axis=2) > 8
    fov = np.asarray(fov, dtype=bool)
    orig_h, orig_w = rgb.shape[:2]

    fov_diameter = _estimate_fov_diameter(fov)
    scale = 1.0
    if normalize_scale and abs(fov_diameter - REFERENCE_FOV_DIAMETER) / REFERENCE_FOV_DIAMETER > 0.15:
        scale = REFERENCE_FOV_DIAMETER / fov_diameter

    if scale != 1.0:
        work_w = max(64, round(orig_w * scale))
        work_h = max(64, round(orig_h * scale))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        work_rgb = cv2.resize(rgb, (work_w, work_h), interpolation=interp)
        work_fov = cv2.resize(
            fov.astype(np.uint8), (work_w, work_h), interpolation=cv2.INTER_NEAREST
        ).astype(bool)
    else:
        work_rgb = rgb
        work_fov = fov

    green = work_rgb[:, :, 1]
    clahe_img = cv2.createCLAHE(
        clipLimit=float(clip_limit), tileGridSize=(8, 8)
    ).apply(green)
    blurred_u8 = cv2.GaussianBlur(clahe_img, (3, 3), 0)
    g_float = blurred_u8.astype(float) / 255.0

    fov_in = cv2.erode(
        work_fov.astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)),
    ).astype(bool)
    if not np.any(fov_in):
        fov_in = work_fov.copy()

    bg = g_float[work_fov].mean() if np.any(work_fov) else 0.0
    g_filled = np.where(work_fov, g_float, bg)
    v = frangi(g_filled, sigmas=[1.5, 2, 2.5, 3], black_ridges=True)
    v[~fov_in] = 0.0
    v_norm = v / (v[fov_in].max() + 1e-9) if np.any(fov_in) else v
    v_sqrt = np.sqrt(np.clip(v_norm, 0.0, None))

    otsu_raw = float(threshold_otsu(v_sqrt[fov_in])) if np.any(fov_in) else 0.0
    threshold = float(factor) * otsu_raw
    raw_mask = (v_sqrt > threshold) & fov_in
    opened_mask = opening(raw_mask, disk(1))
    final_mask = remove_small_components(opened_mask, int(min_size))

    if scale != 1.0:
        final_mask_full = (
            cv2.resize(
                final_mask.astype(np.uint8),
                (orig_w, orig_h),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
            & fov
        )
        raw_mask_full = (
            cv2.resize(
                raw_mask.astype(np.uint8),
                (orig_w, orig_h),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
            & fov
        )
        opened_mask_full = (
            cv2.resize(
                opened_mask.astype(np.uint8),
                (orig_w, orig_h),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
            & fov
        )
        v_norm_full = cv2.resize(
            v_norm.astype(np.float32),
            (orig_w, orig_h),
            interpolation=cv2.INTER_LINEAR,
        )
        v_norm_full[~fov] = 0.0
        clahe_full = cv2.createCLAHE(
            clipLimit=float(clip_limit), tileGridSize=(8, 8)
        ).apply(rgb[:, :, 1])
    else:
        final_mask_full = final_mask
        raw_mask_full = raw_mask
        opened_mask_full = opened_mask
        v_norm_full = v_norm
        clahe_full = clahe_img

    return {
        "green": rgb[:, :, 1],
        "clahe": clahe_full,
        "fov_in": fov_in,
        "vesselness": v_norm_full,
        "vesselness_sqrt": np.sqrt(np.clip(v_norm_full, 0.0, None)),
        "otsu_raw": otsu_raw,
        "threshold": threshold,
        "raw_mask": raw_mask_full,
        "opened_mask": opened_mask_full,
        "final_mask": final_mask_full,
        "scale_factor": float(scale),
        "fov_diameter_px": float(fov_diameter),
        "valid_sqrt_values": v_sqrt[fov_in],
    }


def segment(rgb, fov, min_size=100, factor=0.4, clip_limit=2.0, normalize_scale=False):
    if not normalize_scale and clip_limit == 2.0:
        v, fov_in = vesselness(rgb, fov)
        v = v / (v[fov_in].max() + 1e-9)
        t = factor * threshold_otsu(np.sqrt(v[fov_in]))  # Otsu x 0.4 (chon bang tune.py, tune/kiem tra tach rieng)
        mask = (np.sqrt(v) > t) & fov_in
        mask = opening(mask, disk(1))
        mask = remove_small_components(mask, min_size)
        return mask, v
    steps = segment_with_steps(
        rgb,
        fov,
        min_size=min_size,
        factor=factor,
        clip_limit=clip_limit,
        normalize_scale=normalize_scale,
    )
    return steps["final_mask"], steps["vesselness"]


def remove_small_components(mask, min_size):
    """Remove 4-connected foreground components of min_size pixels or less."""
    mask = np.asarray(mask, dtype=bool)
    if min_size <= 1:
        return mask
    labels, count = ndimage.label(
        mask, structure=ndimage.generate_binary_structure(2, 1)
    )
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    keep = sizes > min_size
    keep[0] = False
    return keep[labels]


def create_error_map(pred, gt, fov=None):
    """Create an RGB error visualization comparing prediction against ground truth.

    Colors:
      - White [255, 255, 255]: True Positive (bat dung mach)
      - Red   [255, 68, 68]  : False Positive (bat thua / nhieu)
      - Cyan  [56, 189, 248] : False Negative (bo sot mach)
      - Dark  [15, 23, 42]   : True Negative (nen dung)
    """
    pred = np.asarray(pred, dtype=bool)
    gt = np.asarray(gt, dtype=bool)
    if pred.shape != gt.shape:
        raise ValueError("Prediction and ground truth shapes must match")
    valid = np.ones_like(pred, dtype=bool) if fov is None else np.asarray(fov, dtype=bool)

    tp_mask = pred & gt & valid
    fp_mask = pred & ~gt & valid
    fn_mask = ~pred & gt & valid

    canvas = np.zeros(pred.shape + (3,), dtype=np.uint8)
    canvas[valid] = [18, 24, 38]
    canvas[tp_mask] = [255, 255, 255]
    canvas[fp_mask] = [255, 68, 68]
    canvas[fn_mask] = [56, 189, 248]
    return canvas


def metrics(pred, gt, score, fov):
    pred = np.asarray(pred, dtype=bool)
    gt = np.asarray(gt, dtype=bool)
    score = np.asarray(score)
    fov = np.asarray(fov, dtype=bool)
    if pred.shape != gt.shape or pred.shape != score.shape or pred.shape != fov.shape:
        raise ValueError("Prediction, ground truth, score, and FOV shapes must match")
    if not fov.any():
        raise ValueError("Cannot evaluate an empty FOV")

    p, g, s = pred[fov], gt[fov], score[fov]
    tp = (p & g).sum(); tn = (~p & ~g).sum(); fp = (p & ~g).sum(); fn = (~p & g).sum()

    def ratio(numerator, denominator):
        return float(numerator / denominator) if denominator else float("nan")

    auc = roc_auc_score(g, s) if np.unique(g).size == 2 else float("nan")
    return dict(
        Acc=ratio(tp + tn, tp + tn + fp + fn),
        Sens=ratio(tp, tp + fn),
        Spec=ratio(tn, tn + fp),
        Dice=ratio(2 * tp, 2 * tp + fp + fn),
        IoU=ratio(tp, tp + fp + fn),
        AUC=float(auc),
    )


def evaluate_single_image_baselines(rgb, gt, fov):
    """Compare the 3 ablation methods on a single image that has ground truth."""
    g_pred = green_otsu(rgb, fov)
    g_score = (255.0 - rgb[:, :, 1].astype(float)) / 255.0
    m_green = metrics(g_pred, gt, g_score, fov)

    v, fov_in = vesselness(rgb, fov)
    v_norm = v / (v[fov_in].max() + 1e-9)
    t = 0.4 * threshold_otsu(np.sqrt(v_norm[fov_in]))
    raw_pred = (np.sqrt(v_norm) > t) & fov_in
    m_frangi_raw = metrics(raw_pred, gt, v_norm, fov)

    full_pred = remove_small_components(opening(raw_pred, disk(1)), 100)
    m_frangi_morph = metrics(full_pred, gt, v_norm, fov)

    return [
        {"Phương pháp": "1. Green + CLAHE + Otsu (Baseline)", **m_green},
        {"Phương pháp": "2. Frangi + Otsu (Chưa lọc hình thái)", **m_frangi_raw},
        {"Phương pháp": "3. Frangi + Morphology (Đề xuất)", **m_frangi_morph},
    ]


def evaluate_baselines(train):
    methods = {"Green + CLAHE + Otsu": [], "Frangi + Otsu": [], "Frangi + morphology": []}
    for it in train:
        g_pred = green_otsu(it["rgb"], it["fov"])
        g_score = it["rgb"][:, :, 1].astype(float) / 255.0
        methods["Green + CLAHE + Otsu"].append(
            metrics(g_pred, it["gt"], g_score, it["fov"])
        )

        v, fov_in = vesselness(it["rgb"], it["fov"])
        v = v / (v[fov_in].max() + 1e-9)
        t = 0.4 * threshold_otsu(np.sqrt(v[fov_in]))
        raw_pred = (np.sqrt(v) > t) & fov_in
        methods["Frangi + Otsu"].append(
            metrics(raw_pred, it["gt"], v, it["fov"])
        )

        full_pred = remove_small_components(opening(raw_pred, disk(1)), 100)
        methods["Frangi + morphology"].append(
            metrics(full_pred, it["gt"], v, it["fov"])
        )
    return methods


if __name__ == "__main__":
    if len(sys.argv) == 1:
        base = os.path.dirname(os.path.abspath(__file__))
        root = os.path.join(base, "archive", "DRIVE")
        out = os.path.join(base, "output")
    elif len(sys.argv) == 3:
        root, out = sys.argv[1], sys.argv[2]
    else:
        raise SystemExit(
            "Cach dung: python pipeline.py <thu_muc_DRIVE> <thu_muc_ra>"
        )
    os.makedirs(out + "/test_masks", exist_ok=True)
    train, test = load_split(root, "training"), load_split(root, "test")
    rows, show = [], []
    for it in train:
        m, v = segment(it['rgb'], it['fov'])
        r = metrics(m, it['gt'], v, it['fov']); r['id'] = it['id']; rows.append(r)
        if len(show) < 3: show.append((it, m))
    keys = ["Acc", "Sens", "Spec", "Dice", "IoU", "AUC"]
    with open(out + "/metrics_train.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id"] + keys); w.writeheader(); w.writerows(rows)
    print("Trung binh tren 20 anh train:")
    for k in keys:
        vals = [r[k] for r in rows]; print(f"  {k:5s} {np.mean(vals):.4f} (+/- {np.std(vals):.4f})")

    baseline_results = evaluate_baselines(train)
    with open(out + "/baseline_comparison.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method"] + keys)
        for method, method_rows in baseline_results.items():
            w.writerow([method] + [f"{np.mean([r[k] for r in method_rows]):.4f}" for k in keys])
        w.writerow(["Proposed: Frangi + morphology"] +
                   [f"{np.mean([r[k] for r in rows]):.4f}" for k in keys])
    print("So sanh baseline:")
    for method, method_rows in baseline_results.items():
        print(f"  {method}: Dice={np.mean([r['Dice'] for r in method_rows]):.4f}, "
              f"IoU={np.mean([r['IoU'] for r in method_rows]):.4f}")

    ids = [r["id"] for r in rows]
    fig_metrics, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].bar(ids, [r["Dice"] for r in rows], color="steelblue")
    axes[0].axhline(np.mean([r["Dice"] for r in rows]), color="red", linestyle="--", label="Trung binh")
    axes[0].set_title("Dice theo tung anh training"); axes[0].set_xlabel("ID"); axes[0].set_ylabel("Dice")
    axes[0].legend()
    axes[1].bar(ids, [r["IoU"] for r in rows], color="darkorange")
    axes[1].axhline(np.mean([r["IoU"] for r in rows]), color="red", linestyle="--", label="Trung binh")
    axes[1].set_title("IoU theo tung anh training"); axes[1].set_xlabel("ID"); axes[1].set_ylabel("IoU")
    axes[1].legend()
    fig_metrics.tight_layout(); fig_metrics.savefig(out + "/metrics_per_image.png", dpi=110)
    plt.close(fig_metrics)

    for it in test:                                   # du doan tap test (khong co GT)
        m, _ = segment(it['rgb'], it['fov'])
        cv2.imwrite(f"{out}/test_masks/{it['id']}_pred.png", (m * 255).astype(np.uint8))
    fig, ax = plt.subplots(3, 4, figsize=(14, 10))
    for r, (it, m) in enumerate(show):
        err = np.zeros(m.shape + (3,)); gt = it['gt']
        err[m & gt] = [1, 1, 1]; err[m & ~gt] = [1, 0, 0]; err[~m & gt] = [0, 0.5, 1]
        for c, (im, t) in enumerate([(it['rgb'], "Anh goc"), (gt, "Ground truth"), (m, "Ket qua Frangi+Otsu"), (err, "Sai khac: do=thua, xanh=sot")]):
            ax[r, c].imshow(im, cmap="gray"); ax[r, c].axis("off")
            if r == 0: ax[r, c].set_title(t)
    plt.tight_layout(); plt.savefig(out + "/segmentation_result.png", dpi=110)
