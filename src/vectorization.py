"""Модуль векторизації: перетворення масок у полігони, спрощення Дугласа–Пекера та експорт у GeoJSON."""

import json
import math
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from rasterio.features import shapes
from rasterio.transform import Affine
from rasterio.warp import transform_geom
from shapely.geometry import shape, mapping
from shapely.validation import make_valid


@dataclass
class VectorizedField:
    field_id: int
    geom_utm: object
    geom_px: object
    area_ha: float
    perimeter_m: float
    compactness: float
    vertices_raw: int
    vertices_simplified: int
    mean_ndvi: float
    crop_state: str


def _count_vertices(geom) -> int:
    if geom.geom_type == "Polygon":
        n = len(geom.exterior.coords) - 1
        for interior in geom.interiors:
            n += len(interior.coords) - 1
        return n
    if geom.geom_type == "MultiPolygon":
        return sum(_count_vertices(g) for g in geom.geoms)
    return 0


def vectorize_fields(
    clean_labels: np.ndarray,
    ndvi: np.ndarray,
    transform,
    crs,
    simplify_tolerance_m: float = 20.0,
) -> tuple[list[VectorizedField], dict]:
    """Перетворює сегментовані маски у спрощені полігони та обчислює геометричні метрики."""
    mask = clean_labels > 0
    utm_shapes = list(shapes(clean_labels.astype(np.int32), mask=mask, transform=transform))
    px_shapes = {
        int(val): shape(geom)
        for geom, val in shapes(clean_labels.astype(np.int32), mask=mask, transform=Affine.identity())
        if int(val) > 0
    }

    fields: list[VectorizedField] = []
    px_tol = simplify_tolerance_m / abs(transform.a)

    for geom_dict, val in utm_shapes:
        fid = int(val)
        if fid <= 0 or fid not in px_shapes:
            continue

        poly_raw = make_valid(shape(geom_dict))
        if poly_raw.geom_type == "MultiPolygon":
            poly_raw = max(poly_raw.geoms, key=lambda g: g.area)
        if poly_raw.geom_type != "Polygon" or poly_raw.is_empty:
            continue

        v_raw = _count_vertices(poly_raw)
        poly_simp = make_valid(poly_raw.simplify(simplify_tolerance_m, preserve_topology=True))
        if poly_simp.geom_type == "MultiPolygon":
            poly_simp = max(poly_simp.geoms, key=lambda g: g.area)
        if poly_simp.geom_type != "Polygon" or poly_simp.is_empty:
            continue
        v_simp = _count_vertices(poly_simp)

        px_poly = make_valid(px_shapes[fid]).simplify(px_tol, preserve_topology=True)
        if px_poly.geom_type == "MultiPolygon":
            px_poly = max(px_poly.geoms, key=lambda g: g.area)

        area_m2 = float(poly_simp.area)
        perim_m = float(poly_simp.length)
        compactness = (4.0 * math.pi * area_m2) / (perim_m ** 2 + 1e-9)
        mean_ndvi = float(np.mean(ndvi[clean_labels == fid]))
        crop_state = "вегетуючі_посіви" if mean_ndvi >= 0.30 else "рілля_або_зібраний_врожай"

        fields.append(
            VectorizedField(
                field_id=fid,
                geom_utm=poly_simp,
                geom_px=px_poly,
                area_ha=round(area_m2 / 10000.0, 2),
                perimeter_m=round(perim_m, 1),
                compactness=round(compactness, 4),
                vertices_raw=v_raw,
                vertices_simplified=v_simp,
                mean_ndvi=round(mean_ndvi, 4),
                crop_state=crop_state,
            )
        )

    fields.sort(key=lambda f: f.area_ha, reverse=True)

    total_raw_v = sum(f.vertices_raw for f in fields)
    total_simp_v = sum(f.vertices_simplified for f in fields)
    summary = {
        "total_fields": len(fields),
        "vegetated_fields": sum(1 for f in fields if f.crop_state == "вегетуючі_посіви"),
        "bare_or_harvested_fields": sum(1 for f in fields if f.crop_state == "рілля_або_зібраний_врожай"),
        "total_vectorized_area_ha": round(sum(f.area_ha for f in fields), 2),
        "mean_field_area_ha": round(float(np.mean([f.area_ha for f in fields])), 2) if fields else 0.0,
        "mean_compactness": round(float(np.mean([f.compactness for f in fields])), 4) if fields else 0.0,
        "total_vertices_raw": total_raw_v,
        "total_vertices_simplified": total_simp_v,
        "vertex_reduction_percent": round(100.0 * (1.0 - total_simp_v / max(1, total_raw_v)), 2),
        "simplify_tolerance_m": simplify_tolerance_m,
        "crs": str(crs),
    }
    return fields, summary


def export_geojson(fields: list[VectorizedField], crs, out_dir: Path) -> tuple[Path, Path]:
    """Експортує векторизовані полігони у GeoJSON (UTM та WGS84)."""
    utm_features = []
    wgs84_features = []

    for f in fields:
        props = {
            "field_id": f.field_id,
            "area_ha": f.area_ha,
            "perimeter_m": f.perimeter_m,
            "compactness": f.compactness,
            "mean_ndvi": f.mean_ndvi,
            "crop_state": f.crop_state,
            "vertices_raw": f.vertices_raw,
            "vertices_simplified": f.vertices_simplified,
        }
        utm_geom = mapping(f.geom_utm)
        wgs84_geom = transform_geom(crs, "EPSG:4326", utm_geom)
        utm_features.append({"type": "Feature", "properties": props, "geometry": utm_geom})
        wgs84_features.append({"type": "Feature", "properties": props, "geometry": wgs84_geom})

    utm_path = out_dir / "fields_utm.geojson"
    wgs84_path = out_dir / "fields_wgs84.geojson"
    with open(utm_path, "w", encoding="utf-8") as f_out:
        json.dump({"type": "FeatureCollection", "features": utm_features}, f_out, indent=2, ensure_ascii=False)
    with open(wgs84_path, "w", encoding="utf-8") as f_out:
        json.dump({"type": "FeatureCollection", "features": wgs84_features}, f_out, indent=2, ensure_ascii=False)

    return utm_path, wgs84_path
