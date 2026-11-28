"""Модуль візуалізації етапів обробки та зведених графіків оцінки якості."""

from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evaluation import EvaluationMetrics
from preprocessing import PreprocessedData
from segmentation import SegmentationResult
from vectorization import VectorizedField


def _save_rgb(path: Path, rgb: np.ndarray) -> None:
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def _label_to_color(labels: np.ndarray, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    max_lbl = int(labels.max())
    palette = np.zeros((max_lbl + 1, 3), dtype=np.uint8)
    if max_lbl > 0:
        palette[1:] = rng.integers(55, 245, size=(max_lbl, 3), dtype=np.uint8)
    return palette[labels]


def save_stage_visualizations(
    scene_name: str,
    prep: PreprocessedData,
    seg: SegmentationResult,
    fields: list[VectorizedField],
    eval_metrics: EvaluationMetrics,
    err_vis: np.ndarray,
    out_dir: Path,
) -> None:
    """Зберігає зображення кожного етапу обробки та панель порівняння з еталоном."""
    out_dir.mkdir(parents=True, exist_ok=True)

    _save_rgb(out_dir / "01_original_rgb.png", prep.rgb_raw)
    _save_rgb(out_dir / "02_preprocessed_clahe_bilateral.png", prep.rgb_smooth)

    fig, ax = plt.subplots(figsize=(8, 8), dpi=150)
    im = ax.imshow(prep.ndvi_smooth, cmap="RdYlGn", vmin=-0.2, vmax=0.85)
    ax.set_title(f"{scene_name} — Вегетаційний індекс NDVI")
    ax.axis("off")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.savefig(out_dir / "03_ndvi_heatmap.png", bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)

    grad_u8 = (np.clip(seg.gradient_map, 0.0, 1.0) * 255).astype(np.uint8)
    cv2.imwrite(str(out_dir / "04_gradient_boundaries.png"), grad_u8)

    clean_rgb = _label_to_color(seg.clean_labels)
    _save_rgb(out_dir / "05_cleaned_field_instances.png", clean_rgb)

    overlay = prep.rgb_raw.copy()
    fill_layer = prep.rgb_raw.copy()
    for f in fields:
        if f.geom_px.geom_type != "Polygon":
            continue
        ext_pts = np.round(np.array(f.geom_px.exterior.coords)).astype(np.int32)
        color = (0, 230, 118) if f.crop_state == "вегетуючі_посіви" else (255, 193, 7)
        cv2.fillPoly(fill_layer, [ext_pts], color)
        cv2.polylines(overlay, [ext_pts], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA)

    blended = cv2.addWeighted(fill_layer, 0.22, overlay, 0.78, 0)
    _save_rgb(out_dir / "06_vectorized_overlay.png", blended)
    _save_rgb(out_dir / "07_gt_comparison_map.png", err_vis)

    fig, axes = plt.subplots(2, 4, figsize=(20, 10.5), dpi=150)
    panels = [
        (prep.rgb_raw, "1. Вихідний знімок Sentinel-2 (RGB)", None),
        (prep.rgb_smooth, "2. CLAHE + білатеральна фільтрація", None),
        (prep.ndvi_smooth, "3. Спектральний індекс NDVI", "RdYlGn"),
        (seg.gradient_map, "4. Багатоканальний градієнт Шарра", "inferno"),
        (clean_rgb, "5. Вододіл + морфологічне очищення", None),
        (blended, f"6. Векторизовані полігони (n={len(fields)})", None),
        (err_vis, f"7. Проти ESA WorldCover (IoU={eval_metrics.gt_iou:.3f})", None),
        (None, "8. Кількісні метрики якості", None),
    ]
    for ax, (img, title, cmap) in zip(axes.ravel(), panels):
        if img is not None:
            if cmap is None:
                ax.imshow(img)
            elif cmap == "RdYlGn":
                ax.imshow(img, cmap=cmap, vmin=-0.2, vmax=0.85)
            else:
                ax.imshow(img, cmap=cmap, vmin=0.0, vmax=0.7)
            ax.set_title(title, fontsize=10.5, fontweight="bold")
            ax.axis("off")
        else:
            ax.axis("off")
            ax.set_title(title, fontsize=10.5, fontweight="bold")
            txt = (
                f"Сцена: {scene_name}\n\n"
                f"Еталон (ESA WorldCover 10m):\n"
                f"  IoU (Jaccard):     {eval_metrics.gt_iou:.4f}\n"
                f"  F1-score (Dice):   {eval_metrics.gt_f1_dice:.4f}\n"
                f"  Precision:         {eval_metrics.gt_precision:.4f}\n"
                f"  Recall:            {eval_metrics.gt_recall:.4f}\n"
                f"  Pixel Accuracy:    {eval_metrics.gt_pixel_accuracy:.4f}\n\n"
                f"Якість векторизації:\n"
                f"  Raster-Vector IoU:  {eval_metrics.vectorization_fidelity_iou:.4f}\n"
                f"  Boundary Alignment: {eval_metrics.boundary_alignment_score:.4f}\n"
                f"  Intra-Field NDVI σ: {eval_metrics.mean_intra_field_ndvi_std:.4f}\n\n"
                f"Легенда (панель 7):\n"
                f"  Зелений  — True Positive (TP)\n"
                f"  Червоний — False Positive (FP)\n"
                f"  Синій    — False Negative (FN)"
            )
            ax.text(
                0.05, 0.95, txt, transform=ax.transAxes,
                fontsize=9.5, verticalalignment="top", fontfamily="DejaVu Sans",
                bbox=dict(boxstyle="round,pad=0.5", facecolor="#f4f6f8", edgecolor="#cfd8dc"),
            )

    plt.tight_layout()
    fig.savefig(out_dir / "08_pipeline_summary.png", bbox_inches="tight", dpi=150)
    plt.close(fig)


def save_cross_scene_comparison(all_summaries: list[dict], out_root: Path) -> None:
    """Будує порівняльну діаграму метрик якості по всіх досліджених сценах."""
    names = [s["scene_name"] for s in all_summaries]
    ious = [s["evaluation"]["gt_iou"] for s in all_summaries]
    f1s = [s["evaluation"]["gt_f1_dice"] for s in all_summaries]
    precs = [s["evaluation"]["gt_precision"] for s in all_summaries]
    recs = [s["evaluation"]["gt_recall"] for s in all_summaries]
    vfid = [s["evaluation"]["vectorization_fidelity_iou"] for s in all_summaries]

    x = np.arange(len(names))
    w = 0.16

    fig, ax = plt.subplots(figsize=(12, 5.5), dpi=160)
    ax.bar(x - 2 * w, ious, w, label="IoU (vs WorldCover)", color="#2980b9")
    ax.bar(x - w, f1s, w, label="F1-score (Dice)", color="#27ae60")
    ax.bar(x, precs, w, label="Precision", color="#f39c12")
    ax.bar(x + w, recs, w, label="Recall", color="#8e44ad")
    ax.bar(x + 2 * w, vfid, w, label="Vectorization Fidelity IoU", color="#16a085")

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=10, fontweight="bold")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Значення метрики [0..1]", fontsize=11)
    ax.set_title("Порівняльна оцінка якості сегментації та векторизації по 4 сценах", fontsize=13, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", ncol=2, fontsize=9)

    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.2f", fontsize=7.5, padding=2)

    plt.tight_layout()
    fig.savefig(out_root / "cross_scene_evaluation.png", bbox_inches="tight", dpi=160)
    plt.close(fig)
