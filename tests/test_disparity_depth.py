"""
Unit test untuk modul disparity map, LR-check, dan konversi kedalaman Z (cm).
"""

from __future__ import annotations

import cv2
import numpy as np

from src.config import muat_config
from src.disparity_depth import (
    buat_matcher_sgbm,
    disparity_ke_kedalaman,
    hitung_disparity,
    hitung_num_disparities,
    hitung_resolusi_kedalaman,
)


def test_num_disparities_kelipatan_16() -> None:
    """Memastikan numDisparities selalu kelipatan 16 dan mencakup jarak minimum."""
    nd = hitung_num_disparities(1039.0, 21.94, 100.0, 0.5)
    assert nd % 16 == 0 and nd >= 112


def test_konversi_kedalaman_dan_resolusi() -> None:
    """Menguji rumus Z = f*B/d dan delta_Z = Z^2 / (f*B)."""
    disp = np.array([[100.0, 0.0, np.nan]], dtype=np.float32)
    z = disparity_ke_kedalaman(disp, 1000.0, 20.0)
    assert abs(float(z[0, 0]) - 200.0) < 1e-4
    assert np.isnan(z[0, 1]) and np.isnan(z[0, 2])

    dz = hitung_resolusi_kedalaman(200.0, 1000.0, 20.0, 1.0)
    assert abs(dz - 2.0) < 1e-6


def test_sgbm_sintetis_geser_20px() -> None:
    """Menguji SGBM + LR-check core pada pasangan citra bertekstur geser 20 px."""
    cfg = muat_config()
    cfg["disparity"]["scale"] = 1.0
    cfg["disparity"]["z_min_cm"] = 200.0
    cfg["disparity"]["lr_check"] = True

    rng = np.random.default_rng(42)
    img_l = cv2.GaussianBlur(rng.integers(40, 220, size=(240, 640), dtype=np.uint8), (3, 3), 0.8)
    img_r = np.roll(img_l, -20, axis=1)

    matchers = buat_matcher_sgbm(cfg, 1000.0, 20.0)
    disp = hitung_disparity(img_l, img_r, matchers, cfg)
    med_d = float(np.nanmedian(disp[30:-30, 150:-150]))
    assert abs(med_d - 20.0) < 0.5

    depth = disparity_ke_kedalaman(disp[30:-30, 150:-150], 1000.0, 20.0)
    med_z = float(np.nanmedian(depth))
    assert abs(med_z - 1000.0) < 25.0
