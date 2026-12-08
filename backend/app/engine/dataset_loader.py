import csv
import json
import re
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
from PIL import Image

from backend.app.models.schemas import DatasetInspectionResponse

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def normalize_class_label(label: str) -> str:
    """Normalizes class labels for robust cross-format matching."""
    cleaned = re.sub(r"[_\-\s/]+", " ", str(label)).strip().lower()
    return cleaned


def preprocess_single_image(image_path: Path, prep_cfg: Dict[str, Any]) -> np.ndarray:
    """
    Applies the EXACT preprocessing configuration of the uploaded original model
    (resize, optional center crop, color mode, rescale, normalization, tensor layout).
    Returns array of shape (1, C, H, W) or (1, H, W, C) as float32.
    """
    color_mode = str(prep_cfg.get("color_mode", "RGB")).upper()
    pil_mode = "RGB" if color_mode == "RGB" else ("L" if color_mode in {"L", "GRAY", "GRAYSCALE"} else "RGBA")
    layout = str(prep_cfg.get("layout", "NCHW")).upper()

    resize_dims = prep_cfg.get("resize") or [224, 224]
    crop_dims = prep_cfg.get("crop_size")

    with Image.open(image_path) as img:
        img_conv = img.convert(pil_mode)

        if crop_dims and len(crop_dims) == 2 and len(resize_dims) == 2:
            target_dim = int(resize_dims[0])
            w, h = img_conv.size
            if w < h:
                new_w = target_dim
                new_h = max(int(crop_dims[1]), int(h * (target_dim / max(1, w))))
            else:
                new_h = target_dim
                new_w = max(int(crop_dims[0]), int(w * (target_dim / max(1, h))))
            img_resized = img_conv.resize((new_w, new_h), Image.Resampling.BILINEAR)
            cw, ch = int(crop_dims[0]), int(crop_dims[1])
            left = max(0, (new_w - cw) // 2)
            top = max(0, (new_h - ch) // 2)
            img_final = img_resized.crop((left, top, left + cw, top + ch))
        else:
            rw = int(resize_dims[1]) if len(resize_dims) == 2 else 224
            rh = int(resize_dims[0]) if len(resize_dims) == 2 else 224
            img_final = img_conv.resize((rw, rh), Image.Resampling.BILINEAR)

        rescale = float(prep_cfg.get("rescale", 1.0 / 255.0))
        arr = np.array(img_final, dtype=np.float32) * rescale

        mean = np.array(prep_cfg.get("mean", [0.485, 0.456, 0.406]), dtype=np.float32)
        std = np.array(prep_cfg.get("std", [0.229, 0.224, 0.225]), dtype=np.float32)

        if pil_mode == "L":
            if arr.ndim == 2:
                arr = (arr - float(mean[0])) / max(float(std[0]), 1e-6)
                arr = np.expand_dims(arr, axis=-1)
        else:
            if arr.ndim == 3 and arr.shape[2] >= len(mean):
                arr = (arr[:, :, :len(mean)] - mean) / np.maximum(std, 1e-6)

        if layout == "NCHW":
            arr = np.transpose(arr, (2, 0, 1))

        return np.expand_dims(arr, axis=0).astype(np.float32)


def _match_dataset_classes_to_model(
    dataset_classes: List[str],
    model_classes: List[str],
    model_num_classes: int,
) -> Tuple[str, List[str], List[str], List[str], Dict[str, int], List[str]]:
    """
    Matches uploaded dataset class folders/labels against the original model's output classes.
    Returns:
      match_status, matched_classes, unmatched_dataset_classes, missing_model_classes,
      class_mapping_used, warnings
    """
    warnings: List[str] = []
    dataset_classes_sorted = sorted(dataset_classes)

    if not model_classes:
        # Fallback alphabetical mapping when model didn't bundle class names
        mapping = {cls_name: idx for idx, cls_name in enumerate(dataset_classes_sorted)}
        if model_num_classes > 0 and len(dataset_classes_sorted) > model_num_classes:
            warnings.append(
                f"Dataset has {len(dataset_classes_sorted)} classes, exceeding model output dimension ({model_num_classes})."
            )
            return "mismatch", [], dataset_classes_sorted, [], mapping, warnings
        warnings.append(
            "Original model archive did not include class label names; mapped dataset folders alphabetically."
        )
        return "model_classes_unknown", dataset_classes_sorted, [], [], mapping, warnings

    norm_to_model_idx: Dict[str, int] = {}
    for idx, m_cls in enumerate(model_classes):
        norm_to_model_idx[normalize_class_label(m_cls)] = idx

    matched: List[str] = []
    unmatched: List[str] = []
    mapping: Dict[str, int] = {}
    matched_model_indices = set()

    for d_cls in dataset_classes_sorted:
        norm_d = normalize_class_label(d_cls)
        if norm_d in norm_to_model_idx:
            m_idx = norm_to_model_idx[norm_d]
            mapping[d_cls] = m_idx
            matched.append(d_cls)
            matched_model_indices.add(m_idx)
        elif d_cls.isdigit() and int(d_cls) < len(model_classes):
            m_idx = int(d_cls)
            mapping[d_cls] = m_idx
            matched.append(d_cls)
            matched_model_indices.add(m_idx)
        else:
            unmatched.append(d_cls)

    missing_model = [m_cls for idx, m_cls in enumerate(model_classes) if idx not in matched_model_indices]

    if unmatched and not matched:
        status = "mismatch"
        warnings.append(
            f"None of the dataset classes ({', '.join(unmatched[:5])}) match the model's classes. "
            "Accuracy evaluation may fail or report near-random results."
        )
    elif unmatched or missing_model:
        status = "partial_match"
        if unmatched:
            warnings.append(f"Unmatched dataset classes (ignored in evaluation): {', '.join(unmatched[:5])}")
        if missing_model:
            warnings.append(
                f"{len(missing_model)} model classes are absent from the uploaded validation dataset: "
                f"{', '.join(missing_model[:4])}{'...' if len(missing_model) > 4 else ''}"
            )
    else:
        status = "exact_match"

    return status, matched, unmatched, missing_model, mapping, warnings


def _collect_image_records(extract_dir: Path) -> Tuple[Dict[str, List[Tuple[Path, str]]], str]:
    """
    Discovers image files and split structure inside an extracted dataset directory.
    Returns (splits_dict {'train': [...], 'val': [...], 'test': [...], 'flat': [...]}, format_name).
    Each entry is (image_path, class_label_str).
    """
    # Check for CSV/JSON manifest first if no clear directory class structure exists
    all_images = [
        p for p in extract_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS and "__macosx" not in str(p).lower()
    ]

    if not all_images:
        return {}, "empty"

    # Strip single top-level wrapper folder if present
    root = extract_dir
    top_entries = [p for p in root.iterdir() if p.name != "__MACOSX"]
    while len(top_entries) == 1 and top_entries[0].is_dir():
        sub_dirs = [p for p in top_entries[0].iterdir() if p.is_dir()]
        if sub_dirs:
            root = top_entries[0]
            top_entries = [p for p in root.iterdir() if p.name != "__MACOSX"]
        else:
            break

    top_dir_names = {p.name.lower(): p for p in root.iterdir() if p.is_dir() and p.name != "__MACOSX"}
    split_keys = {
        "train": ["train", "training"],
        "val": ["val", "valid", "validation"],
        "test": ["test", "testing", "eval", "evaluation"],
    }

    splits: Dict[str, List[Tuple[Path, str]]] = {"train": [], "val": [], "test": [], "flat": []}
    found_explicit_splits = False

    for split_name, aliases in split_keys.items():
        for alias in aliases:
            if alias in top_dir_names:
                found_explicit_splits = True
                split_root = top_dir_names[alias]
                for cls_dir in sorted(split_root.iterdir()):
                    if cls_dir.is_dir():
                        for img_p in sorted(cls_dir.rglob("*")):
                            if img_p.is_file() and img_p.suffix.lower() in IMAGE_EXTENSIONS:
                                splits[split_name].append((img_p, cls_dir.name))

    if found_explicit_splits and any(splits[k] for k in ["train", "val", "test"]):
        return splits, "image_folders"

    # Check flat folder-per-class directly under root
    class_dirs = [p for p in root.iterdir() if p.is_dir() and p.name != "__MACOSX"]
    if class_dirs:
        for cls_dir in sorted(class_dirs):
            imgs = [p for p in sorted(cls_dir.rglob("*")) if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
            for img_p in imgs:
                splits["flat"].append((img_p, cls_dir.name))
        if splits["flat"]:
            return splits, "image_folders"

    # Check CSV manifest fallback
    csv_files = [p for p in extract_dir.rglob("*.csv") if p.is_file()]
    if csv_files:
        img_by_name = {p.name: p for p in all_images}
        with open(csv_files[0], "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                fname = row.get("filename") or row.get("image") or row.get("file") or row.get("path")
                label = row.get("label") or row.get("class") or row.get("disease")
                if fname and label:
                    img_p = img_by_name.get(Path(fname).name)
                    if img_p:
                        splits["flat"].append((img_p, str(label)))
        if splits["flat"]:
            return splits, "manifest"

    return splits, "unknown"


def inspect_and_prepare_dataset(
    session_id: str,
    dataset_extract_dir: Path,
    dataset_zip_path: Path,
    model_context: Dict[str, Any],
) -> Tuple[DatasetInspectionResponse, Dict[str, Any]]:
    """
    Inspects an uploaded dataset ZIP, validates classes against the uploaded model,
    builds stratified held-out test and calibration/recovery splits, and prepares
    exact preprocessing caches aligned with the original model.
    """
    model_classes: List[str] = model_context.get("class_names") or []
    model_num_classes: int = int(model_context.get("num_classes") or 0)
    prep_cfg: Dict[str, Any] = model_context.get("preprocessing_config") or {
        "resize": [224, 224],
        "color_mode": "RGB",
        "layout": "NCHW",
        "rescale": 1.0 / 255.0,
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
    }

    # Check for NumPy dataset first (.npy/.npz)
    npz_files = [f for f in dataset_extract_dir.rglob("*.npz") if f.is_file()]
    npy_x = next((f for f in dataset_extract_dir.rglob("*.npy") if any(k in f.name.lower() for k in ("val", "test", "data", "x")) and "target" not in f.name.lower() and "label" not in f.name.lower()), None)
    npy_y = next((f for f in dataset_extract_dir.rglob("*.npy") if any(k in f.name.lower() for k in ("target", "label", "y"))), None)

    splits, fmt = _collect_image_records(dataset_extract_dir)

    if fmt in {"image_folders", "manifest"}:
        all_records = splits["train"] + splits["val"] + splits["test"] + splits["flat"]
        class_counts: Dict[str, int] = {}
        for _, cls_name in all_records:
            class_counts[cls_name] = class_counts.get(cls_name, 0) + 1

        classes_detected = sorted(class_counts.keys())
        match_status, matched, unmatched, missing_model, mapping, warnings = _match_dataset_classes_to_model(
            classes_detected, model_classes, model_num_classes
        )

        # Build strictly separated held-out test set and calibration/recovery set
        test_items: List[Tuple[Path, int, str]] = []
        calib_items: List[Tuple[Path, int, str]] = []

        if splits["test"] or splits["val"]:
            eval_src = splits["test"] if splits["test"] else splits["val"]
            train_src = splits["train"] if splits["train"] else (splits["val"] if splits["test"] else [])
            for p, c_name in eval_src:
                if c_name in mapping:
                    test_items.append((p, mapping[c_name], c_name))
            for p, c_name in train_src:
                if c_name in mapping:
                    calib_items.append((p, mapping[c_name], c_name))
            split_strategy = (
                f"Explicit Split (Held-out {'Test' if splits['test'] else 'Val'}: {len(test_items)} images"
                f"{f', Train/Calib: {len(calib_items)} images' if calib_items else ''})"
            )
            if not calib_items and len(test_items) > len(classes_detected) * 2:
                # Carve small non-overlapping calibration set (~20% up to 32) from eval_src cleanly
                new_test = []
                by_cls: Dict[str, List[Tuple[Path, int, str]]] = {}
                for item in test_items:
                    by_cls.setdefault(item[2], []).append(item)
                for c_name, items in by_cls.items():
                    if len(items) >= 3:
                        n_cal = max(1, min(3, len(items) // 5))
                        calib_items.extend(items[:n_cal])
                        new_test.extend(items[n_cal:])
                    else:
                        new_test.extend(items)
                test_items = new_test
                split_strategy = f"Stratified Held-Out Split (Test: {len(test_items)}, Calibration: {len(calib_items)})"
        else:
            # Flat class folders: deterministic stratified split (80% held-out test, 20% calibration/recovery when >= 3/class)
            by_cls: Dict[str, List[Tuple[Path, int, str]]] = {}
            for p, c_name in splits["flat"]:
                if c_name in mapping:
                    by_cls.setdefault(c_name, []).append((p, mapping[c_name], c_name))
            for c_name, items in sorted(by_cls.items()):
                if len(items) >= 3:
                    n_cal = max(1, min(4, len(items) // 5))
                    calib_items.extend(items[:n_cal])
                    test_items.extend(items[n_cal:])
                else:
                    test_items.extend(items)
            split_strategy = (
                f"Stratified Auto-Split (Held-out Test: {len(test_items)} images, "
                f"Calibration/Fine-tuning: {len(calib_items)} images)"
            )

        if not test_items:
            raise ValueError(
                "No evaluable images matched the model's output classes. "
                f"Dataset classes found: {', '.join(classes_detected[:10])}"
            )

        # Save calibration & optional recovery tensors to disk for optimizer/quantization/QAT
        cache_dir = dataset_extract_dir.parent / "prepared"
        cache_dir.mkdir(parents=True, exist_ok=True)
        calib_npy_path: Optional[Path] = None
        train_npz_path: Optional[Path] = None

        calib_source = calib_items[:40]
        if calib_source:
            try:
                calib_tensors = [preprocess_single_image(p, prep_cfg) for p, _, _ in calib_source]
                calib_x = np.concatenate(calib_tensors, axis=0)
                calib_y = np.array([lbl for _, lbl, _ in calib_source], dtype=np.int64)
                calib_npy_path = cache_dir / "calib_split.npy"
                np.save(str(calib_npy_path), calib_x)
                train_npz_path = cache_dir / "train_split.npz"
                np.savez(str(train_npz_path), x=calib_x, y=calib_y)
            except Exception:
                pass

        resp = DatasetInspectionResponse(
            session_id=session_id,
            dataset_filename=dataset_zip_path.name,
            dataset_format=fmt,
            total_images=len(all_records),
            num_classes_detected=len(classes_detected),
            classes_detected=classes_detected,
            class_counts=class_counts,
            model_num_classes=model_num_classes or len(model_classes),
            model_classes=model_classes,
            classes_match_status=match_status,
            matched_classes=matched,
            unmatched_dataset_classes=unmatched,
            missing_model_classes=missing_model,
            class_mapping_used=mapping,
            split_strategy=split_strategy,
            test_samples_count=len(test_items),
            calibration_samples_count=len(calib_items),
            preprocessing_applied=prep_cfg,
            warnings=warnings,
        )

        dataset_context = {
            "format": fmt,
            "dataset_filename": dataset_zip_path.name,
            "test_items": [(str(p), lbl, c_name) for p, lbl, c_name in test_items],
            "calib_npy_path": str(calib_npy_path) if calib_npy_path else None,
            "train_npz_path": str(train_npz_path) if train_npz_path else None,
            "class_mapping_used": mapping,
            "preprocessing_config": prep_cfg,
            "split_strategy": split_strategy,
            "classes_match_status": match_status,
            "total_images": len(all_records),
            "test_samples_count": len(test_items),
            "calibration_samples_count": len(calib_items),
        }
        return resp, dataset_context

    # Fallback: NumPy array validation dataset (.npz / .npy)
    if npz_files or (npy_x and npy_y):
        if npz_files:
            with np.load(str(npz_files[0])) as data:
                keys = list(data.keys())
                if len(keys) < 2:
                    raise ValueError("NPZ dataset must contain both input arrays and target labels.")
                x_arr = data[keys[0]]
                y_arr = data[keys[1]]
        else:
            x_arr = np.load(str(npy_x))
            y_arr = np.load(str(npy_y))

        n_samples = len(x_arr)
        unique_labels = sorted([int(v) for v in np.unique(y_arr)])
        classes_detected = [model_classes[i] if i < len(model_classes) else f"Class {i}" for i in unique_labels]
        class_counts = {
            (model_classes[i] if i < len(model_classes) else f"Class {i}"): int(np.sum(y_arr == i))
            for i in unique_labels
        }
        mapping = {c_name: idx for c_name, idx in zip(classes_detected, unique_labels)}

        cache_dir = dataset_extract_dir.parent / "prepared"
        cache_dir.mkdir(parents=True, exist_ok=True)
        n_cal = min(32, n_samples // 5) if n_samples >= 10 else 0
        test_npz = cache_dir / "test_arrays.npz"
        np.savez(str(test_npz), x=x_arr[n_cal:], y=y_arr[n_cal:])
        calib_npy_path = None
        train_npz_path = None
        if n_cal > 0:
            calib_npy_path = cache_dir / "calib_split.npy"
            np.save(str(calib_npy_path), x_arr[:n_cal])
            train_npz_path = cache_dir / "train_split.npz"
            np.savez(str(train_npz_path), x=x_arr[:n_cal], y=y_arr[:n_cal])

        resp = DatasetInspectionResponse(
            session_id=session_id,
            dataset_filename=dataset_zip_path.name,
            dataset_format="numpy_arrays",
            total_images=n_samples,
            num_classes_detected=len(unique_labels),
            classes_detected=classes_detected,
            class_counts=class_counts,
            model_num_classes=model_num_classes or len(model_classes),
            model_classes=model_classes,
            classes_match_status="exact_match" if not model_classes or len(unique_labels) == len(model_classes) else "partial_match",
            matched_classes=classes_detected,
            unmatched_dataset_classes=[],
            missing_model_classes=[],
            class_mapping_used=mapping,
            split_strategy=f"Array Split (Test: {n_samples - n_cal}, Calibration: {n_cal})",
            test_samples_count=n_samples - n_cal,
            calibration_samples_count=n_cal,
            preprocessing_applied=prep_cfg,
            warnings=[],
        )

        dataset_context = {
            "format": "numpy_arrays",
            "dataset_filename": dataset_zip_path.name,
            "test_npz_path": str(test_npz),
            "calib_npy_path": str(calib_npy_path) if calib_npy_path else None,
            "train_npz_path": str(train_npz_path) if train_npz_path else None,
            "class_mapping_used": mapping,
            "preprocessing_config": prep_cfg,
            "split_strategy": resp.split_strategy,
            "classes_match_status": resp.classes_match_status,
            "total_images": n_samples,
            "test_samples_count": n_samples - n_cal,
            "calibration_samples_count": n_cal,
        }
        return resp, dataset_context

    # Fallback: Tabular CSV dataset (numeric features + integer/named label column)
    csv_files = [f for f in dataset_extract_dir.rglob("*.csv") if f.is_file() and "__macosx" not in str(f).lower()]
    if csv_files:
        rows_x: List[List[float]] = []
        raw_y: List[str] = []
        with open(csv_files[0], "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if not header or len(header) < 2:
                raise ValueError("CSV dataset must have feature columns and a target label column.")
            for row in reader:
                if len(row) < 2:
                    continue
                try:
                    feats = [float(v) for v in row[:-1]]
                    rows_x.append(feats)
                    raw_y.append(str(row[-1]).strip())
                except ValueError:
                    continue
        if rows_x:
            x_arr = np.array(rows_x, dtype=np.float32)
            # Map raw labels (int or string) cleanly
            try:
                y_arr = np.array([int(float(v)) for v in raw_y], dtype=np.int64)
                unique_labels = sorted([int(v) for v in np.unique(y_arr)])
                classes_detected = [model_classes[i] if i < len(model_classes) else f"Class {i}" for i in unique_labels]
                mapping = {c_name: idx for c_name, idx in zip(classes_detected, unique_labels)}
            except ValueError:
                uniq_names = sorted(set(raw_y))
                str_to_idx = {n: i for i, n in enumerate(uniq_names)}
                y_arr = np.array([str_to_idx[v] for v in raw_y], dtype=np.int64)
                classes_detected = uniq_names
                mapping = str_to_idx
                unique_labels = list(range(len(uniq_names)))

            n_samples = len(x_arr)
            class_counts = {
                (model_classes[i] if i < len(model_classes) else classes_detected[idx_pos]): int(np.sum(y_arr == i))
                for idx_pos, i in enumerate(unique_labels)
            }
            cache_dir = dataset_extract_dir.parent / "prepared"
            cache_dir.mkdir(parents=True, exist_ok=True)
            n_cal = min(32, n_samples // 5) if n_samples >= 10 else 0
            test_npz = cache_dir / "test_arrays.npz"
            np.savez(str(test_npz), x=x_arr[n_cal:], y=y_arr[n_cal:])
            calib_npy_path = None
            train_npz_path = None
            if n_cal > 0:
                calib_npy_path = cache_dir / "calib_split.npy"
                np.save(str(calib_npy_path), x_arr[:n_cal])
                train_npz_path = cache_dir / "train_split.npz"
                np.savez(str(train_npz_path), x=x_arr[:n_cal], y=y_arr[:n_cal])

            resp = DatasetInspectionResponse(
                session_id=session_id,
                dataset_filename=dataset_zip_path.name,
                dataset_format="csv_tabular",
                total_images=n_samples,
                num_classes_detected=len(unique_labels),
                classes_detected=classes_detected,
                class_counts=class_counts,
                model_num_classes=model_num_classes or len(model_classes),
                model_classes=model_classes,
                classes_match_status="exact_match" if not model_classes or len(unique_labels) == len(model_classes) else "partial_match",
                matched_classes=classes_detected,
                unmatched_dataset_classes=[],
                missing_model_classes=[],
                class_mapping_used=mapping,
                split_strategy=f"Tabular CSV Split (Test: {n_samples - n_cal}, Calibration: {n_cal})",
                test_samples_count=n_samples - n_cal,
                calibration_samples_count=n_cal,
                preprocessing_applied={"format": "tabular_float32", "features": int(x_arr.shape[1])},
                warnings=[],
            )
            dataset_context = {
                "format": "numpy_arrays",
                "dataset_filename": dataset_zip_path.name,
                "test_npz_path": str(test_npz),
                "calib_npy_path": str(calib_npy_path) if calib_npy_path else None,
                "train_npz_path": str(train_npz_path) if train_npz_path else None,
                "class_mapping_used": mapping,
                "preprocessing_config": prep_cfg,
                "split_strategy": resp.split_strategy,
                "classes_match_status": resp.classes_match_status,
                "total_images": n_samples,
                "test_samples_count": n_samples - n_cal,
                "calibration_samples_count": n_cal,
            }
            return resp, dataset_context

    raise ValueError(
        "No supported labelled image folders, CSV tabular data, or .npy/.npz validation dataset found in the uploaded ZIP archive."
    )

