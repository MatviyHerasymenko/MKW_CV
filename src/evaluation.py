"""Модуль оцінки якості сегментації (проти ESA WorldCover 10m) та геометричної точності векторизації."""

from dataclasses import dataclass
import cv2
import numpy as np
import rasterio

from vectorization import VectorizedField


@dataclass
class EvaluationMetrics:
    gt_cropland_fraction: float
    pred_field_fraction: float
    gt_iou: float
    gt_f1_dice: float
    gt_precision: float
    gt_recall: float
    gt_pixel_accuracy: float
    vectorization_fidelity_iou: float
    boundary_alignment_score: float
    mean_intra_field_ndvi_std: float


def evaluate_scene(
    clean_labels: np.ndarray,
    fields: list[VectorizedField],
    gradient_map: np.ndarray,
    ndvi_smooth: np.ndarray,
    worldcover_path: str,
) -> tuple[EvaluationMetrics, np.ndarray]:
    """Обчислює метрики якості виявлення полів та відповідності векторних меж."""
    with rasterio.open(worldcover_path) as src:
        wc = src.read(1)

    gt_mask = wc == 40
    pred_mask = clean_labels > 0

    tp = int(np.count_nonzero(pred_mask & gt_mask))
    fp = int(np.count_nonzero(pred_mask & (~gt_mask)))
    fn = int(np.count_nonzero((~pred_mask) & gt_mask))
    tn = int(np.count_nonzero((~pred_mask) & (~gt_mask)))

    iou = tp / max(1, tp + fp + fn)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
    acc = (tp + tn) / max(1, tp + tn + fp + fn)

    h, w = clean_labels.shape
    vec_mask = np.zeros((h, w), dtype=np.uint8)
    boundary_mask = np.zeros((h, w), dtype=np.uint8)
    for f in fields:
        if f.geom_px.geom_type != "Polygon":
            continue
        pts = np.round(np.array(f.geom_px.exterior.coords)).astype(np.int32)
        cv2.fillPoly(vec_mask, [pts], 1)
        cv2.polylines(boundary_mask, [pts], isClosed=True, color=1, thickness=2)

    vec_bool = vec_mask.astype(bool)
    vec_fidelity_iou = np.count_nonzero(vec_bool & pred_mask) / max(1, np.count_nonzero(vec_bool | pred_mask))

    grad_ridges = gradient_map >= np.percentile(gradient_map, 65.0)
    grad_ridges_dilated = cv2.dilate(
        grad_ridges.astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
    ).astype(bool)
    b_pixels = boundary_mask.astype(bool)
    boundary_align = np.count_nonzero(b_pixels & grad_ridges_dilated) / max(1, np.count_nonzero(b_pixels))

    stds = [float(np.std(ndvi_smooth[clean_labels == f.field_id])) for f in fields]
    mean_intra_std = float(np.mean(stds)) if stds else 0.0

    err_vis = np.zeros((h, w, 3), dtype=np.uint8)
    err_vis[pred_mask & gt_mask] = (46, 204, 113)
    err_vis[pred_mask & (~gt_mask)] = (231, 76, 60)
    err_vis[(~pred_mask) & gt_mask] = (52, 152, 219)

    metrics = EvaluationMetrics(
        gt_cropland_fraction=round(float(np.mean(gt_mask)), 4),
        pred_field_fraction=round(float(np.mean(pred_mask)), 4),
        gt_iou=round(iou, 4),
        gt_f1_dice=round(f1, 4),
        gt_precision=round(precision, 4),
        gt_recall=round(recall, 4),
        gt_pixel_accuracy=round(acc, 4),
        vectorization_fidelity_iou=round(vec_fidelity_iou, 4),
        boundary_alignment_score=round(boundary_align, 4),
        mean_intra_field_ndvi_std=round(mean_intra_std, 4),
    )
    return metrics, err_vis
