"""Завантаження сцен Sentinel-2 L2A та еталонних масок ESA WorldCover 10m."""

import json
from pathlib import Path
import cv2
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform
from rasterio.windows import Window

SCENES = [
    {
        "name": "01_cherkasy_summer",
        "description": "Черкаська область — великі геометричні поля, село та ліс (серпень 2024)",
        "scene_id": "S2A_36UUV_20240824_0_L2A",
        "base_url": "https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/36/U/UV/2024/8/S2A_36UUV_20240824_0_L2A",
        "acquisition_date": "2024-08-24T09:06:37.550Z",
        "cloud_cover_percent": 0.06,
        "lon": 31.55,
        "lat": 49.02,
        "worldcover_tile": "N48E030",
    },
    {
        "name": "02_kherson_steppe",
        "description": "Південний степ — прямокутні та зрошувані поля (серпень 2024)",
        "scene_id": "S2B_36TWS_20240823_0_L2A",
        "base_url": "https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/36/T/WS/2024/8/S2B_36TWS_20240823_0_L2A",
        "acquisition_date": "2024-08-23T08:47:20.656Z",
        "cloud_cover_percent": 0.04,
        "lon": 33.55,
        "lat": 46.55,
        "worldcover_tile": "N45E033",
    },
    {
        "name": "03_poltava_spring",
        "description": "Полтавська область — весняні посіви та рілля (травень 2024)",
        "scene_id": "S2B_36UWV_20240508_0_L2A",
        "base_url": "https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/36/U/WV/2024/5/S2B_36UWV_20240508_0_L2A",
        "acquisition_date": "2024-05-08T08:56:35.544Z",
        "cloud_cover_percent": 0.46,
        "lon": 33.80,
        "lat": 49.45,
        "worldcover_tile": "N48E033",
    },
    {
        "name": "04_podillia_mosaic",
        "description": "Поділля — мозаїчні та витягнуті ділянки (серпень 2024)",
        "scene_id": "S2B_35UNQ_20240825_0_L2A",
        "base_url": "https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/35/U/NQ/2024/8/S2B_35UNQ_20240825_0_L2A",
        "acquisition_date": "2024-08-25T09:26:42.939Z",
        "cloud_cover_percent": 0.0,
        "lon": 27.45,
        "lat": 49.25,
        "worldcover_tile": "N48E027",
    },
]

CROP_SIZE = 1024


def fetch_scene(scene: dict, data_root: Path) -> None:
    scene_dir = data_root / scene["name"]
    scene_dir.mkdir(parents=True, exist_ok=True)

    tci_path = scene_dir / "sentinel2_tci.tif"
    bands_path = scene_dir / "sentinel2_bands.tif"
    wc_path = scene_dir / "worldcover_gt.tif"
    meta_path = scene_dir / "metadata.json"

    if tci_path.exists() and bands_path.exists() and wc_path.exists() and meta_path.exists():
        print(f"[{scene['name']}] Дані вже кешовано, завантаження пропущено.")
        return

    base_url = scene["base_url"]
    tci_url = f"{base_url}/TCI.tif"
    print(f"[{scene['name']}] Відкриття віддаленого COG: {tci_url}")

    with rasterio.open(tci_url) as src:
        xs, ys = transform("EPSG:4326", src.crs, [scene["lon"]], [scene["lat"]])
        row, col = src.index(xs[0], ys[0])
        half = CROP_SIZE // 2
        row_off = max(0, min(src.height - CROP_SIZE, row - half))
        col_off = max(0, min(src.width - CROP_SIZE, col - half))
        win = Window(col_off, row_off, CROP_SIZE, CROP_SIZE)
        win_transform = src.window_transform(win)
        crs = src.crs
        bounds = rasterio.windows.bounds(win, src.transform)

        if not tci_path.exists():
            tci = src.read([1, 2, 3], window=win)
            tci_profile = src.profile.copy()
            tci_profile.update(
                driver="GTiff", height=CROP_SIZE, width=CROP_SIZE,
                transform=win_transform, count=3, compress="deflate",
            )
            with rasterio.open(tci_path, "w", **tci_profile) as dst:
                dst.write(tci)
            rgb = np.transpose(tci, (1, 2, 0))
            cv2.imwrite(str(scene_dir / "sentinel2_rgb.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            print(f"[{scene['name']}] Збережено TCI (втрачені пікселі: {np.mean(tci == 0)*100:.2f}%)")

    if not bands_path.exists():
        band_names = ["B04", "B03", "B02", "B08"]
        bands_data = []
        band_profile = None
        for b in band_names:
            print(f"[{scene['name']}] Читання каналу {b}...")
            with rasterio.open(f"{base_url}/{b}.tif") as bsrc:
                bands_data.append(bsrc.read(1, window=win))
                if band_profile is None:
                    band_profile = bsrc.profile.copy()
        stacked = np.stack(bands_data, axis=0)
        band_profile.update(
            driver="GTiff", height=CROP_SIZE, width=CROP_SIZE,
            transform=win_transform, count=4, compress="deflate",
        )
        with rasterio.open(bands_path, "w", **band_profile) as dst:
            dst.write(stacked)
            dst.descriptions = ("Red (B04)", "Green (B03)", "Blue (B02)", "NIR (B08)")
        print(f"[{scene['name']}] Збережено 4-канальний GeoTIFF.")

    if not wc_path.exists():
        wc_tile = scene["worldcover_tile"]
        wc_url = (
            f"https://esa-worldcover.s3.eu-central-1.amazonaws.com/"
            f"v200/2021/map/ESA_WorldCover_10m_2021_v200_{wc_tile}_Map.tif"
        )
        print(f"[{scene['name']}] Проєктування еталона ESA WorldCover ({wc_tile})...")
        with rasterio.open(wc_url) as wc_src:
            with WarpedVRT(
                wc_src, crs=crs, transform=win_transform,
                width=CROP_SIZE, height=CROP_SIZE, resampling=Resampling.nearest,
            ) as vrt:
                wc_arr = vrt.read(1)
        wc_profile = {
            "driver": "GTiff", "dtype": "uint8", "count": 1,
            "width": CROP_SIZE, "height": CROP_SIZE,
            "crs": crs, "transform": win_transform, "compress": "deflate",
        }
        with rasterio.open(wc_path, "w", **wc_profile) as dst:
            dst.write(wc_arr, 1)
        cv2.imwrite(str(scene_dir / "worldcover_cropland.png"), ((wc_arr == 40).astype(np.uint8)) * 255)
        print(f"[{scene['name']}] Збережено еталон WorldCover (рілля: {np.mean(wc_arr == 40)*100:.1f}%).")

    metadata = {
        "name": scene["name"],
        "description": scene["description"],
        "scene_id": scene["scene_id"],
        "acquisition_date": scene["acquisition_date"],
        "cloud_cover_percent": scene["cloud_cover_percent"],
        "source": "Copernicus Sentinel-2 L2A (AWS Earth Search STAC)",
        "ground_truth_source": f"ESA WorldCover 10m v200 2021 ({scene['worldcover_tile']})",
        "target_lon_lat": [scene["lon"], scene["lat"]],
        "crop_size_px": [CROP_SIZE, CROP_SIZE],
        "resolution_m": 10,
        "crs": str(crs),
        "bounds_crs": list(bounds),
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    data_root = project_root / "data"
    for scene in SCENES:
        fetch_scene(scene, data_root)
    print("Усі сцени та еталонні маски готові.")


if __name__ == "__main__":
    main()
