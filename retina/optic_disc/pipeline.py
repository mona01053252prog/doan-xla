"""Pipeline xu ly anh co dien phan doan Dia thi (OD), Lom dia thi (OC) va tinh ty le CDR tren REFUGE2."""

import cv2
import numpy as np
from scipy import ndimage
from skimage.filters import threshold_otsu


WORK_MAX_SIDE = 640


def _largest_component_near_point(binary_mask, target_xy):
    """Select the connected component closest to target_xy (weighted by area)."""
    mask = np.asarray(binary_mask, dtype=bool)
    if not np.any(mask):
        return mask
    labels, count = ndimage.label(mask)
    if count == 1:
        return mask

    tx, ty = target_xy
    best_label = 1
    best_score = -1e18
    for lbl in range(1, count + 1):
        ys, xs = np.where(labels == lbl)
        area = float(ys.size)
        if area < 20:
            continue
        cx, cy = float(xs.mean()), float(ys.mean())
        dist = np.hypot(cx - tx, cy - ty)
        score = area - 8.0 * dist
        if score > best_score:
            best_score = score
            best_label = lbl
    return labels == best_label


def _fit_smooth_ellipse_mask(binary_mask):
    """Fit a smooth anatomical ellipse (or convex hull fallback) to a binary mask."""
    mask_u8 = np.asarray(binary_mask, dtype=np.uint8) * 255
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.asarray(binary_mask, dtype=bool)
    contour = max(contours, key=cv2.contourArea)
    out = np.zeros_like(mask_u8)
    if len(contour) >= 5:
        ellipse = cv2.fitEllipse(contour)
        (cx, cy), (ma, MA), angle = ellipse
        if 0 < ma < max(mask_u8.shape) and 0 < MA < max(mask_u8.shape):
            cv2.ellipse(out, ellipse, 255, thickness=-1)
            if np.any(out):
                return out > 0
    hull = cv2.convexHull(contour)
    cv2.drawContours(out, [hull], -1, 255, thickness=-1)
    return out > 0


def segment_od_oc_with_steps(
    rgb,
    fov=None,
    disc_percentile=78.0,
    cup_rel_level=0.60,
    roi_radius_ratio=0.14,
):
    """Segment Optic Disc (OD) and Optic Cup (OC) via classical morphological image processing."""
    if fov is None:
        fov = np.max(rgb, axis=2) > 10
    fov = np.asarray(fov, dtype=bool)
    orig_h, orig_w = rgb.shape[:2]

    scale = min(1.0, WORK_MAX_SIDE / max(orig_h, orig_w))
    work_w = max(128, round(orig_w * scale))
    work_h = max(128, round(orig_h * scale))
    work_rgb = (
        cv2.resize(rgb, (work_w, work_h), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else rgb.copy()
    )
    work_fov = (
        cv2.resize(fov.astype(np.uint8), (work_w, work_h), interpolation=cv2.INTER_NEAREST).astype(bool)
        if scale < 1.0
        else fov.copy()
    )

    ys, xs = np.where(work_fov)
    fov_diam = float(max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1)) if ys.size else float(min(work_w, work_h))

    erode_k = max(15, int(round(fov_diam * 0.06)) | 1)
    fov_in = cv2.erode(
        work_fov.astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_k, erode_k)),
    ).astype(bool)
    if not np.any(fov_in):
        fov_in = work_fov.copy()

    r_ch = work_rgb[:, :, 0].astype(np.float32)
    g_ch = work_rgb[:, :, 1].astype(np.float32)
    disc_intensity = (0.55 * r_ch + 0.45 * g_ch).astype(np.uint8)

    close_k = max(11, int(round(fov_diam * 0.032)) | 1)
    se_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
    vessel_closed = cv2.morphologyEx(disc_intensity, cv2.MORPH_CLOSE, se_close)

    bg_val = float(vessel_closed[fov_in].mean()) if np.any(fov_in) else 0.0
    filled_for_blur = np.where(fov_in, vessel_closed.astype(np.float32), bg_val)
    sigma_loc = max(9.0, fov_diam * 0.035)
    loc_heatmap = cv2.GaussianBlur(filled_for_blur, (0, 0), sigmaX=sigma_loc, sigmaY=sigma_loc)
    loc_heatmap[~fov_in] = -1.0

    peak_y, peak_x = np.unravel_index(int(np.argmax(loc_heatmap)), loc_heatmap.shape)

    yy, xx = np.ogrid[:work_h, :work_w]
    roi_radius = max(24.0, fov_diam * float(roi_radius_ratio))
    roi_mask = ((xx - peak_x) ** 2 + (yy - peak_y) ** 2 <= roi_radius ** 2) & fov_in

    clahe_disc = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(vessel_closed)
    roi_vals = clahe_disc[roi_mask]
    disc_thresh = float(np.percentile(roi_vals, float(disc_percentile))) if roi_vals.size else 180.0
    raw_disc = (clahe_disc >= disc_thresh) & roi_mask
    raw_disc = _largest_component_near_point(raw_disc, (peak_x, peak_y))
    pred_disc_work = _fit_smooth_ellipse_mask(raw_disc) & work_fov

    if not np.any(pred_disc_work):
        pred_disc_work = ((xx - peak_x) ** 2 + (yy - peak_y) ** 2 <= (roi_radius * 0.55) ** 2) & work_fov

    cup_source = cv2.morphologyEx(work_rgb[:, :, 1], cv2.MORPH_CLOSE, se_close)
    cup_smooth = cv2.GaussianBlur(cup_source, (5, 5), 0)
    disc_pixels = cup_smooth[pred_disc_work]
    if disc_pixels.size > 10 and np.unique(disc_pixels).size > 1:
        p15, p99 = np.percentile(disc_pixels, [15, 99])
        otsu_c = float(threshold_otsu(disc_pixels))
        rel_t = p15 + float(cup_rel_level) * (p99 - p15)
        cup_thresh = float(0.55 * rel_t + 0.45 * (otsu_c * (0.48 + float(cup_rel_level))))
    else:
        cup_thresh = 200.0

    disc_ys, disc_xs = np.where(pred_disc_work)
    disc_cx = float(disc_xs.mean()) if disc_xs.size else float(peak_x)
    disc_cy = float(disc_ys.mean()) if disc_ys.size else float(peak_y)

    raw_cup = (cup_smooth >= cup_thresh) & pred_disc_work
    raw_cup = _largest_component_near_point(raw_cup, (disc_cx, disc_cy))
    pred_cup_work = (_fit_smooth_ellipse_mask(raw_cup) & pred_disc_work) if np.any(raw_cup) else raw_cup

    if scale < 1.0:
        pred_disc = cv2.resize(
            pred_disc_work.astype(np.uint8), (orig_w, orig_h), interpolation=cv2.INTER_NEAREST
        ).astype(bool)
        pred_cup = cv2.resize(
            pred_cup_work.astype(np.uint8), (orig_w, orig_h), interpolation=cv2.INTER_NEAREST
        ).astype(bool) & pred_disc
        vessel_closed_full = cv2.resize(
            vessel_closed, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR
        )
        cup_smooth_full = cv2.resize(
            cup_smooth, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR
        )
        cx_full = int(round(disc_cx / scale))
        cy_full = int(round(disc_cy / scale))
        roi_r_full = int(round(roi_radius / scale))
    else:
        pred_disc = pred_disc_work
        pred_cup = pred_cup_work & pred_disc
        vessel_closed_full = vessel_closed
        cup_smooth_full = cup_smooth
        cx_full = int(round(disc_cx))
        cy_full = int(round(disc_cy))
        roi_r_full = int(round(roi_radius))

    return {
        "pred_disc": pred_disc,
        "pred_cup": pred_cup,
        "pred_rim": pred_disc & ~pred_cup,
        "vessel_closed": vessel_closed_full,
        "cup_channel_closed": cup_smooth_full,
        "disc_center_xy": (cx_full, cy_full),
        "roi_radius_px": roi_r_full,
        "disc_threshold": disc_thresh,
        "cup_threshold": cup_thresh,
    }


def _bbox_dimensions(mask):
    """Return vertical height and horizontal width of a binary mask."""
    ys, xs = np.where(np.asarray(mask, dtype=bool))
    if ys.size == 0:
        return 0, 0
    height = int(ys.max() - ys.min() + 1)
    width = int(xs.max() - xs.min() + 1)
    return height, width


def compute_cdr_metrics(disc_mask, cup_mask):
    """Compute clinical Cup-to-Disc Ratio (CDR) and area measurements."""
    disc = np.asarray(disc_mask, dtype=bool)
    cup = np.asarray(cup_mask, dtype=bool) & disc

    disc_h, disc_w = _bbox_dimensions(disc)
    cup_h, cup_w = _bbox_dimensions(cup)
    disc_area = int(disc.sum())
    cup_area = int(cup.sum())
    rim_area = max(0, disc_area - cup_area)

    v_cdr = float(cup_h / disc_h) if disc_h > 0 else 0.0
    h_cdr = float(cup_w / disc_w) if disc_w > 0 else 0.0
    area_cdr = float(cup_area / disc_area) if disc_area > 0 else 0.0

    if v_cdr < 0.50:
        risk_status = "Bình thường (vCDR < 0.50)"
    elif v_cdr < 0.60:
        risk_status = "Theo dõi / Nghi ngờ (0.50 ≤ vCDR < 0.60)"
    else:
        risk_status = "Nguy cơ cao Glaucoma (vCDR ≥ 0.60)"

    return {
        "vCDR": v_cdr,
        "hCDR": h_cdr,
        "area_CDR": area_cdr,
        "disc_height_px": disc_h,
        "cup_height_px": cup_h,
        "disc_width_px": disc_w,
        "cup_width_px": cup_w,
        "disc_area_px": disc_area,
        "cup_area_px": cup_area,
        "rim_area_px": rim_area,
        "risk_status": risk_status,
    }


def _binary_dice_iou(pred, gt):
    p = np.asarray(pred, dtype=bool)
    g = np.asarray(gt, dtype=bool)
    tp = int(np.count_nonzero(p & g))
    fp = int(np.count_nonzero(p & ~g))
    fn = int(np.count_nonzero(~p & g))
    dice = (2.0 * tp) / (2.0 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    return float(dice), float(iou)


def evaluate_refuge_prediction(pred_disc, pred_cup, gt_disc, gt_cup):
    """Compare predicted Optic Disc & Optic Cup masks against REFUGE2 Ground Truth."""
    disc_dice, disc_iou = _binary_dice_iou(pred_disc, gt_disc)
    cup_dice, cup_iou = _binary_dice_iou(pred_cup, gt_cup)
    pred_rim = np.asarray(pred_disc, dtype=bool) & ~np.asarray(pred_cup, dtype=bool)
    gt_rim = np.asarray(gt_disc, dtype=bool) & ~np.asarray(gt_cup, dtype=bool)
    rim_dice, rim_iou = _binary_dice_iou(pred_rim, gt_rim)

    pred_cdr = compute_cdr_metrics(pred_disc, pred_cup)
    gt_cdr = compute_cdr_metrics(gt_disc, gt_cup)

    return {
        "disc_dice": disc_dice,
        "disc_iou": disc_iou,
        "cup_dice": cup_dice,
        "cup_iou": cup_iou,
        "rim_dice": rim_dice,
        "rim_iou": rim_iou,
        "vCDR_error": abs(pred_cdr["vCDR"] - gt_cdr["vCDR"]),
        "hCDR_error": abs(pred_cdr["hCDR"] - gt_cdr["hCDR"]),
        "pred_cdr": pred_cdr,
        "gt_cdr": gt_cdr,
    }


def render_od_oc_overlay(rgb, disc_mask, cup_mask, alpha=0.32):
    """Render an RGB image with Optic Disc contour (Cyan) and Optic Cup contour (Yellow)."""
    canvas = rgb.astype(np.float32).copy()
    disc = np.asarray(disc_mask, dtype=bool)
    cup = np.asarray(cup_mask, dtype=bool) & disc
    rim = disc & ~cup

    canvas[rim] = canvas[rim] * (1.0 - alpha) + np.array([0, 210, 255], dtype=np.float32) * alpha
    canvas[cup] = canvas[cup] * (1.0 - alpha) + np.array([255, 214, 0], dtype=np.float32) * alpha
    out = np.clip(canvas, 0, 255).astype(np.uint8)

    thickness = max(2, int(round(max(rgb.shape[:2]) / 450)))
    disc_contours, _ = cv2.findContours(
        disc.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cup_contours, _ = cv2.findContours(
        cup.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(out, disc_contours, -1, (0, 229, 255), thickness)
    cv2.drawContours(out, cup_contours, -1, (255, 230, 0), thickness)
    return out


def render_od_oc_mask_map(disc_mask, cup_mask, fov=None):
    """Render a clean color-coded mask map: Rim = Cyan, Cup = Yellow, Background = Dark."""
    disc = np.asarray(disc_mask, dtype=bool)
    cup = np.asarray(cup_mask, dtype=bool) & disc
    canvas = np.zeros(disc.shape + (3,), dtype=np.uint8)
    if fov is not None:
        canvas[np.asarray(fov, dtype=bool)] = [15, 23, 42]
    canvas[disc & ~cup] = [0, 210, 255]
    canvas[cup] = [255, 214, 0]
    return canvas


def crop_optic_disc_roi(image, center_xy, radius_px, margin_factor=1.45):
    """Crop a square zoom-in region around the Optic Disc center for detailed inspection."""
    h, w = image.shape[:2]
    cx, cy = center_xy
    half = max(40, int(round(radius_px * margin_factor)))
    x0 = max(0, cx - half)
    x1 = min(w, cx + half)
    y0 = max(0, cy - half)
    y1 = min(h, cy + half)
    if x1 <= x0 or y1 <= y0:
        return image
    return image[y0:y1, x0:x1]
