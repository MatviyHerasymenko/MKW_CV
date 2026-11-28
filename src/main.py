"""Головний скрипт: запуск повного пайплайну обробки, векторизації та оцінки для всіх сцен."""

from dataclasses import asdict
import json
import time
from pathlib import Path

from evaluation import evaluate_scene
from fetch_data import SCENES
from preprocessing import load_and_preprocess
from segmentation import segment_fields
from vectorization import vectorize_fields, export_geojson
from visualization import save_stage_visualizations, save_cross_scene_comparison


def process_scene(scene_name: str, data_dir: Path, out_dir: Path) -> dict:
    t0 = time.perf_counter()
    tci_path = data_dir / "sentinel2_tci.tif"
    bands_path = data_dir / "sentinel2_bands.tif"
    wc_path = data_dir / "worldcover_gt.tif"

    print(f"\n=== Обробка сцени: {scene_name} ===")
    prep = load_and_preprocess(str(tci_path), str(bands_path))
    seg = segment_fields(prep.lab_smooth, prep.ndvi_smooth, min_field_area_px=220, min_seed_area_px=110)
    fields, summary = vectorize_fields(
        seg.clean_labels, prep.ndvi_smooth, prep.transform, prep.crs, simplify_tolerance_m=20.0
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    utm_path, wgs84_path = export_geojson(fields, prep.crs, out_dir)
    eval_metrics, err_vis = evaluate_scene(
        seg.clean_labels, fields, seg.gradient_map, prep.ndvi_smooth, str(wc_path)
    )
    save_stage_visualizations(scene_name, prep, seg, fields, eval_metrics, err_vis, out_dir)

    elapsed = round(time.perf_counter() - t0, 2)
    summary["scene_name"] = scene_name
    summary["processing_time_sec"] = elapsed
    summary["geojson_utm"] = utm_path.name
    summary["geojson_wgs84"] = wgs84_path.name
    summary["evaluation"] = asdict(eval_metrics)
    summary["top_5_largest_fields"] = [
        {
            "field_id": f.field_id,
            "area_ha": f.area_ha,
            "compactness": f.compactness,
            "mean_ndvi": f.mean_ndvi,
            "crop_state": f.crop_state,
        }
        for f in fields[:5]
    ]

    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f_out:
        json.dump(summary, f_out, indent=2, ensure_ascii=False)

    print(
        f"[{scene_name}] полів={summary['total_fields']}, "
        f"площа={summary['total_vectorized_area_ha']} га, "
        f"IoU={eval_metrics.gt_iou:.4f}, F1={eval_metrics.gt_f1_dice:.4f}, "
        f"Precision={eval_metrics.gt_precision:.4f}, Recall={eval_metrics.gt_recall:.4f}, "
        f"Vectorization IoU={eval_metrics.vectorization_fidelity_iou:.4f}"
    )
    return summary


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    data_root = project_root / "data"
    out_root = project_root / "output"
    out_root.mkdir(parents=True, exist_ok=True)

    all_summaries = []
    for scene in SCENES:
        name = scene["name"]
        s_data = data_root / name
        if not (s_data / "sentinel2_tci.tif").exists():
            print(f"[{name}] Відсутні вхідні дані, сцену пропущено.")
            continue
        all_summaries.append(process_scene(name, s_data, out_root / name))

    if all_summaries:
        save_cross_scene_comparison(all_summaries, out_root)
        mean_iou = round(sum(s["evaluation"]["gt_iou"] for s in all_summaries) / len(all_summaries), 4)
        mean_f1 = round(sum(s["evaluation"]["gt_f1_dice"] for s in all_summaries) / len(all_summaries), 4)
        mean_prec = round(sum(s["evaluation"]["gt_precision"] for s in all_summaries) / len(all_summaries), 4)
        mean_rec = round(sum(s["evaluation"]["gt_recall"] for s in all_summaries) / len(all_summaries), 4)
        mean_vfid = round(
            sum(s["evaluation"]["vectorization_fidelity_iou"] for s in all_summaries) / len(all_summaries), 4
        )
        aggregate = {
            "num_scenes": len(all_summaries),
            "mean_gt_iou": mean_iou,
            "mean_gt_f1_dice": mean_f1,
            "mean_gt_precision": mean_prec,
            "mean_gt_recall": mean_rec,
            "mean_vectorization_fidelity_iou": mean_vfid,
            "scenes": all_summaries,
        }
        with open(out_root / "summary_all_scenes.json", "w", encoding="utf-8") as f_out:
            json.dump(aggregate, f_out, indent=2, ensure_ascii=False)
        print("\n=== ЗВЕДЕНІ РЕЗУЛЬТАТИ ПО ВСІХ СЦЕНАХ ===")
        print(
            f"Mean IoU: {mean_iou} | Mean F1: {mean_f1} | "
            f"Precision: {mean_prec} | Recall: {mean_rec} | "
            f"Vectorization Fidelity IoU: {mean_vfid}"
        )


if __name__ == "__main__":
    main()
