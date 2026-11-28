"""Модуль сегментації та морфологічного очищення окремих сільськогосподарських полів."""

from dataclasses import dataclass
import cv2
import numpy as np
from scipy import ndimage
from skimage.segmentation import watershed


@dataclass
class SegmentationResult:
    gradient_map: np.ndarray
    texture_map: np.ndarray
    candidate_mask: np.ndarray
    markers: np.ndarray
    raw_labels: np.ndarray
    clean_labels: np.ndarray


def _scharr_magnitude(channel: np.ndarray) -> np.ndarray:
    gx = cv2.Scharr(channel, cv2.CV_32F, 1, 0)
    gy = cv2.Scharr(channel, cv2.CV_32F, 0, 1)
    return np.hypot(gx, gy)


def segment_fields(
    lab_smooth: np.ndarray,
    ndvi_smooth: np.ndarray,
    min_field_area_px: int = 220,
    min_seed_area_px: int = 110,
) -> SegmentationResult:
    """Виділяє окремі поля за допомогою багатоканального градієнтного вододілу (Watershed)."""
    l_ch = lab_smooth[:, :, 0] / 255.0
    a_ch = lab_smooth[:, :, 1] / 255.0
    b_ch = lab_smooth[:, :, 2] / 255.0

    g_l = _scharr_magnitude(l_ch)
    g_a = _scharr_magnitude(a_ch)
    g_b = _scharr_magnitude(b_ch)
    g_ndvi = _scharr_magnitude((ndvi_smooth + 1.0) * 0.5)

    grad_raw = 0.35 * g_l + 0.20 * g_a + 0.20 * g_b + 0.25 * g_ndvi
    p99 = np.percentile(grad_raw, 99.0) + 1e-6
    gradient_map = np.clip(grad_raw / p99, 0.0, 1.0).astype(np.float32)

    texture_map = cv2.GaussianBlur(gradient_map, (0, 0), sigmaX=6.0)
    forest_mask = (l_ch < 0.28) & (ndvi_smooth > 0.50)
    urban_mask = texture_map > np.percentile(texture_map, 82.0)

    candidate_mask = (~forest_mask) & (~urban_mask)
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    candidate_mask = cv2.morphologyEx(
        candidate_mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel_close
    ).astype(bool)

    grad_thresh = np.percentile(gradient_map[candidate_mask], 68.0)
    sure_fg = (gradient_map < grad_thresh) & candidate_mask
    kernel_seed = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    sure_fg = cv2.morphologyEx(sure_fg.astype(np.uint8), cv2.MORPH_CLOSE, kernel_seed)
    sure_fg = cv2.erode(sure_fg, kernel_seed, iterations=1)

    num_labels, cc_labels, stats, _ = cv2.connectedComponentsWithStats(sure_fg, connectivity=4)
    markers = np.zeros_like(cc_labels, dtype=np.int32)
    next_id = 1
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] >= min_seed_area_px:
            markers[cc_labels == lbl] = next_id
            next_id += 1

    grad_surface = cv2.GaussianBlur(gradient_map, (3, 3), sigmaX=0.8)
    raw_labels = watershed(grad_surface, markers=markers, mask=candidate_mask)

    clean_labels = np.zeros_like(raw_labels, dtype=np.int32)
    kernel_morph = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    out_id = 1
    for lbl in range(1, next_id):
        mask = raw_labels == lbl
        if np.count_nonzero(mask) < min_field_area_px:
            continue

        m_u8 = mask.astype(np.uint8)
        m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_CLOSE, kernel_morph)
        m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_OPEN, kernel_morph)
        m_bool = ndimage.binary_fill_holes(m_u8.astype(bool))

        n_cc, cc, cc_stats, _ = cv2.connectedComponentsWithStats(m_bool.astype(np.uint8), connectivity=4)
        if n_cc <= 1:
            continue
        largest_lbl = 1 + int(np.argmax(cc_stats[1:, cv2.CC_STAT_AREA]))
        area = int(cc_stats[largest_lbl, cv2.CC_STAT_AREA])
        if area < min_field_area_px:
            continue

        comp_mask = cc == largest_lbl
        contours, _ = cv2.findContours(comp_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        hull_area = cv2.contourArea(cv2.convexHull(contours[0])) + 1e-6
        if (area / hull_area) < 0.55:
            continue

        clean_labels[comp_mask] = out_id
        out_id += 1

    return SegmentationResult(
        gradient_map=gradient_map,
        texture_map=texture_map,
        candidate_mask=candidate_mask,
        markers=markers,
        raw_labels=raw_labels,
        clean_labels=clean_labels,
    )
