"""Dataset readers for DRIVE, HRF, and IDRiD2."""
import glob
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


IDRID_SEGMENTATION_LABELS = {
    "MA": "Vi phinh mach (MA)",
    "HE": "Xuat huyet (HE)",
    "EX": "Xuat tiet cung (EX)",
    "SE": "Xuat tiet mem (SE)",
    "OD": "Dia thi (OD)",
}


def _read_rgb(path):
    return np.array(Image.open(path).convert("RGB"))


def _read_binary_mask(path):
    return np.array(Image.open(path).convert("L")) > 0


def _check_shape(image, mask, path):
    if image.shape[:2] != mask.shape:
        raise ValueError(
            f"Kich thuoc anh va ground truth khong khop: {path} "
            f"({mask.shape} != {image.shape[:2]})"
        )


def load_split(root, split):
    """Load a DRIVE split with its FOV and manual vessel annotation."""
    items = []
    image_paths = sorted(Path(root, split, "images").glob("*.tif"))
    for path in image_paths:
        idx = path.stem.split("_")[0]
        rgb = _read_rgb(path)
        mask_paths = glob.glob(str(Path(root, split, "mask", f"{idx}_*mask.gif")))
        gt_paths = glob.glob(str(Path(root, split, "1st_manual", f"{idx}_manual1.gif")))
        fov = _read_binary_mask(mask_paths[0]) if mask_paths else None
        gt = _read_binary_mask(gt_paths[0]) if gt_paths else None
        if fov is not None:
            _check_shape(rgb, fov, mask_paths[0])
        if gt is not None:
            _check_shape(rgb, gt, gt_paths[0])
        items.append(dict(id=idx, rgb=rgb, fov=fov, gt=gt))
    return items


def list_hrf(root):
    """Return HRF paths without loading the full-resolution images into memory."""
    root = Path(root)
    image_dir = root / "images"
    manual_dir = root / "manual1"
    fov_dir = root / "mask"
    image_paths = sorted(
        path for path in image_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg"}
    ) if image_dir.is_dir() else []
    if not image_paths:
        raise FileNotFoundError(f"Khong tim thay anh HRF trong: {image_dir}")

    items = []
    for image_path in image_paths:
        image_id = image_path.stem
        gt_path = manual_dir / f"{image_id}.tif"
        fov_path = fov_dir / f"{image_id}_mask.tif"
        if not gt_path.is_file():
            raise FileNotFoundError(f"Thieu ground truth mach HRF: {gt_path}")
        if not fov_path.is_file():
            raise FileNotFoundError(f"Thieu mask FOV HRF: {fov_path}")
        items.append({
            "id": image_id,
            "group": image_id.rsplit("_", 1)[-1],
            "image_path": image_path,
            "gt_path": gt_path,
            "fov_path": fov_path,
        })
    return items


def load_hrf_item(item):
    """Load one HRF image, vessel ground truth, and FOV mask."""
    rgb = _read_rgb(item["image_path"])
    gt = _read_binary_mask(item["gt_path"])
    fov = _read_binary_mask(item["fov_path"])
    _check_shape(rgb, gt, item["gt_path"])
    _check_shape(rgb, fov, item["fov_path"])
    return {**item, "rgb": rgb, "gt": gt, "fov": fov}


def list_idrid_segmentation(root, split):
    """Return IDRiD2 segmentation paths; absent class masks stay unavailable."""
    split_names = {
        "training": ("a. Training Set", "training"),
        "test": ("b. Testing Set", "test"),
        "testing": ("b. Testing Set", "test"),
    }
    if split not in split_names:
        raise ValueError("IDRiD2 split must be 'training' or 'test'")
    folder_name, split_label = split_names[split]
    task_root = Path(root) / "A. Segmentation" / "A. Segmentation"
    image_dir = task_root / "1. Original Images" / folder_name
    annotation_dir = task_root / "2. All Segmentation Groundtruths" / folder_name
    image_paths = sorted(image_dir.glob("*.jpg"))
    if not image_paths:
        raise FileNotFoundError(f"Khong tim thay anh IDRiD2 trong: {image_dir}")

    annotation_folders = {
        "MA": "1. Microaneurysms",
        "HE": "2. Haemorrhages",
        "EX": "3. Hard Exudates",
        "SE": "4. Soft Exudates",
        "OD": "5. Optic Disc",
    }
    items = []
    for image_path in image_paths:
        image_id = image_path.stem
        masks = {}
        for label, folder in annotation_folders.items():
            suffix_path = annotation_dir / folder / f"{image_id}_{label}.tif"
            masks[label] = suffix_path if suffix_path.is_file() else None
        items.append({
            "id": image_id,
            "split": split_label,
            "image_path": image_path,
            "mask_paths": masks,
        })
    return items


def load_idrid_segmentation_item(item):
    """Load one IDRiD2 image and its available pixel-level annotations."""
    rgb = _read_rgb(item["image_path"])
    masks = {}
    for label, path in item["mask_paths"].items():
        if path is None:
            masks[label] = None
            continue
        mask = _read_binary_mask(path)
        _check_shape(rgb, mask, path)
        masks[label] = mask
    return {**item, "rgb": rgb, "masks": masks, "fov": None, "gt": None}


def list_refuge2(root, split="train"):
    """Return image and ground-truth mask paths for a REFUGE2 split (train, val, test)."""
    root = Path(root)
    if (root / "REFUGE2").is_dir():
        root = root / "REFUGE2"
    if split not in ("train", "val", "test"):
        raise ValueError("REFUGE2 split must be 'train', 'val', or 'test'")

    image_dir = root / split / "images"
    mask_dir = root / split / "mask"
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Khong tim thay thu muc anh REFUGE2: {image_dir}")

    image_paths = sorted(
        p for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    )
    if not image_paths:
        raise FileNotFoundError(f"Khong tim thay anh REFUGE2 trong: {image_dir}")

    items = []
    for image_path in image_paths:
        image_id = image_path.stem
        mask_path = None
        for ext in (".bmp", ".png", ".tif", ".jpg"):
            candidate = mask_dir / f"{image_id}{ext}"
            if candidate.is_file():
                mask_path = candidate
                break
        prefix = image_id[0].lower()
        if prefix == "g":
            group = "Glaucoma (Tăng nhãn áp)"
        elif prefix == "n":
            group = "Normal (Bình thường)"
        else:
            group = f"Tập {split}"
        items.append({
            "id": image_id,
            "split": split,
            "group": group,
            "image_path": image_path,
            "mask_path": mask_path,
        })
    return items


def load_refuge2_item(item):
    """Load one REFUGE2 image along with its Optic Disc (OD) and Optic Cup (OC) ground truth.

    REFUGE2 mask convention:
      - 0   : Optic Cup (OC - Lom dia thi)
      - 128 : Neuroretinal Rim (Vien than kinh dia thi)
      - 255 : Background (Nen vong mac)
      => Optic Disc (OD) = (mask < 200), Optic Cup (OC) = (mask < 64)
    """
    rgb = _read_rgb(item["image_path"])
    fov = np.max(rgb, axis=2) > 10
    gt_disc = None
    gt_cup = None
    gt_rim = None
    if item.get("mask_path") is not None and Path(item["mask_path"]).is_file():
        raw_mask = np.array(Image.open(item["mask_path"]).convert("L"))
        _check_shape(rgb, raw_mask, item["mask_path"])
        gt_disc = raw_mask < 200
        gt_cup = raw_mask < 64
        gt_rim = gt_disc & ~gt_cup
    return {
        **item,
        "rgb": rgb,
        "fov": fov,
        "gt_disc": gt_disc,
        "gt_cup": gt_cup,
        "gt_rim": gt_rim,
    }


def preprocess(rgb, fov):
    """Prepare the green channel for vessel visualization (CLAHE -> GaussianBlur)."""
    g = rgb[:, :, 1]
    g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)
    g = cv2.GaussianBlur(g, (3, 3), 0)
    if fov is not None:
        g = g.copy()
        g[~fov] = 0
    return g


if __name__ == "__main__":
    if len(sys.argv) == 1:
        base = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        root = os.path.join(base, "archive", "DRIVE")
        out = os.path.join(base, "output")
    elif len(sys.argv) == 3:
        root, out = sys.argv[1], sys.argv[2]
    else:
        raise SystemExit(
            "Cach dung: python -m retina.data.prep <thu_muc_DRIVE> <thu_muc_ra>"
        )
    os.makedirs(out, exist_ok=True)
    train, test = load_split(root, "training"), load_split(root, "test")
    print(f"Train: {len(train)} anh | Test: {len(test)} anh | Kich thuoc: {train[0]['rgb'].shape}")
    vessel = np.mean([t['gt'][t['fov']].mean() for t in train])
    print(f"Ty le pixel mach mau (train, trong FOV): {vessel*100:.1f}%")
    print(f"Test co ground truth: {test[0]['gt'] is not None}")

    # Hinh minh hoa: anh goc | kenh xanh | sau CLAHE | ground truth
    fig, ax = plt.subplots(3, 4, figsize=(14, 10))
    for r, it in enumerate(train[:3]):
        pre = preprocess(it['rgb'], it['fov'])
        for c, (im, t, cm) in enumerate([(it['rgb'], "Anh goc (RGB)", None),
                (it['rgb'][:, :, 1], "Kenh xanh luc", "gray"),
                (pre, "Sau CLAHE", "gray"), (it['gt'], "Ground truth", "gray")]):
            ax[r, c].imshow(im, cmap=cm); ax[r, c].axis("off")
            if r == 0: ax[r, c].set_title(t)
    plt.tight_layout(); plt.savefig(f"{out}/preprocess_demo.png", dpi=110)
    print("Da luu", f"{out}/preprocess_demo.png")
