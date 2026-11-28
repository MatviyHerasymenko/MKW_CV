"""Модуль попередньої обробки: обчислення NDVI, корекція контрасту CLAHE та білатеральне згладжування."""

from dataclasses import dataclass
import cv2
import numpy as np
import rasterio


@dataclass
class PreprocessedData:
    rgb_raw: np.ndarray
    rgb_clahe: np.ndarray
    rgb_smooth: np.ndarray
    lab_smooth: np.ndarray
    ndvi: np.ndarray
    ndvi_smooth: np.ndarray
    transform: object
    crs: object


def load_and_preprocess(tci_path: str, bands_path: str) -> PreprocessedData:
    """Завантажує знімки Sentinel-2 та виконує радіометричну й просторову попередню обробку."""
    with rasterio.open(tci_path) as src:
        tci = src.read([1, 2, 3])
        rgb_raw = np.transpose(tci, (1, 2, 0)).astype(np.uint8)
        transform = src.transform
        crs = src.crs

    with rasterio.open(bands_path) as bsrc:
        red = bsrc.read(1).astype(np.float32)
        nir = bsrc.read(4).astype(np.float32)

    ndvi = np.clip((nir - red) / (nir + red + 1e-6), -1.0, 1.0)
    ndvi_smooth = cv2.GaussianBlur(ndvi, (5, 5), sigmaX=1.0)

    lab = cv2.cvtColor(rgb_raw, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab_clahe = cv2.merge([clahe.apply(l_ch), a_ch, b_ch])
    rgb_clahe = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2RGB)

    rgb_smooth = cv2.bilateralFilter(rgb_clahe, d=9, sigmaColor=35, sigmaSpace=35)
    lab_smooth = cv2.cvtColor(rgb_smooth, cv2.COLOR_RGB2LAB).astype(np.float32)

    return PreprocessedData(
        rgb_raw=rgb_raw,
        rgb_clahe=rgb_clahe,
        rgb_smooth=rgb_smooth,
        lab_smooth=lab_smooth,
        ndvi=ndvi,
        ndvi_smooth=ndvi_smooth,
        transform=transform,
        crs=crs,
    )
