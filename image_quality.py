"""Image-quality indicators for review before retinal image processing."""

import cv2
import numpy as np


def image_quality_indicators(rgb, fov=None):
    """Return descriptive image-quality measurements, not clinical thresholds."""
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected an RGB image with shape (height, width, 3)")

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    valid = np.ones(gray.shape, dtype=bool) if fov is None else fov.astype(bool)
    if valid.shape != gray.shape:
        raise ValueError("FOV mask and image dimensions do not match")
    if not valid.any():
        raise ValueError("FOV mask contains no valid pixels")

    values = gray[valid].astype(np.float32)
    laplacian = cv2.Laplacian(gray, cv2.CV_32F)
    denoised_proxy = cv2.medianBlur(gray, 3)
    high_frequency_residual = (
        gray.astype(np.float32) - denoised_proxy.astype(np.float32)
    )[valid]
    p10, p90 = np.percentile(values, [10, 90])

    return {
        "brightness_mean": float(values.mean()),
        "contrast_p90_p10": float(p90 - p10),
        "dark_pixel_percent": float(np.mean(values <= 5) * 100.0),
        "bright_pixel_percent": float(np.mean(values >= 250) * 100.0),
        "sharpness_laplacian_variance": float(np.var(laplacian[valid])),
        "high_frequency_residual_std": float(np.std(high_frequency_residual)),
    }


def assess_image_quality(rgb, fov=None):
    """Provide human-readable technical assessments alongside raw indicators."""
    ind = image_quality_indicators(rgb, fov)

    b = ind["brightness_mean"]
    if 65.0 <= b <= 165.0:
        b_status, b_level = "Đạt chuẩn", "good"
    elif 45.0 <= b < 65.0:
        b_status, b_level = "Hơi tối", "warn"
    elif 165.0 < b <= 190.0:
        b_status, b_level = "Hơi sáng", "warn"
    else:
        b_status, b_level = "Cần lưu ý phơi sáng", "alert"

    c = ind["contrast_p90_p10"]
    if c >= 55.0:
        c_status, c_level = "Tương phản tốt", "good"
    elif c >= 32.0:
        c_status, c_level = "Tương phản vừa", "good"
    else:
        c_status, c_level = "Tương phản thấp (nên tăng CLAHE)", "warn"

    s = ind["sharpness_laplacian_variance"]
    if s >= 12.0:
        s_status, s_level = "Rõ nét", "good"
    elif s >= 5.0:
        s_status, s_level = "Độ nét trung bình", "warn"
    else:
        s_status, s_level = "Ảnh mịn / độ phân giải cao", "info"

    exposure_clip = ind["dark_pixel_percent"] + ind["bright_pixel_percent"]
    if exposure_clip < 3.0:
        e_status, e_level = "Không bão hòa sáng/tối", "good"
    elif exposure_clip < 10.0:
        e_status, e_level = "Có vùng tối/chói nhẹ", "warn"
    else:
        e_status, e_level = "Nhiều vùng mất chi tiết", "alert"

    items = [
        {
            "key": "brightness_mean",
            "label": "Độ sáng trung bình (FOV)",
            "value": ind["brightness_mean"],
            "unit": "/ 255",
            "status": b_status,
            "level": b_level,
            "description": "Cường độ sáng trung bình trong vùng võng mạc hợp lệ.",
        },
        {
            "key": "contrast_p90_p10",
            "label": "Độ tương phản (P90 – P10)",
            "value": ind["contrast_p90_p10"],
            "unit": "mức xám",
            "status": c_status,
            "level": c_level,
            "description": "Độ trải rộng phân vị mức xám giữa vùng sáng (P90) và tối (P10).",
        },
        {
            "key": "sharpness_laplacian_variance",
            "label": "Độ sắc nét (Phương sai Laplacian)",
            "value": ind["sharpness_laplacian_variance"],
            "unit": "var",
            "status": s_status,
            "level": s_level,
            "description": "Đánh giá độ sắc của biên mạch máu và cấu trúc đáy mắt.",
        },
        {
            "key": "exposure_clip",
            "label": "Tỷ lệ pixel bão hòa (Tối ≤5 / Sáng ≥250)",
            "value": exposure_clip,
            "unit": "%",
            "status": e_status,
            "level": e_level,
            "description": (
                f"Tối: {ind['dark_pixel_percent']:.2f}% | "
                f"Chói sáng: {ind['bright_pixel_percent']:.2f}%"
            ),
        },
        {
            "key": "high_frequency_residual_std",
            "label": "Biến thiên tần số cao (Proxy chi tiết/nhiễu)",
            "value": ind["high_frequency_residual_std"],
            "unit": "std",
            "status": "Thông số tham khảo",
            "level": "info",
            "description": "Độ lệch chuẩn phần dư sau lọc trung vị 3x3 (gồm cả mao mạch nhỏ và nhiễu hạt).",
        },
    ]
    return {"indicators": ind, "assessments": items}
