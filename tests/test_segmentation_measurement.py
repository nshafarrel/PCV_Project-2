"""
Unit test untuk segmentasi subjek, estimasi lantai RANSAC, dimensi P/L/T objek,
dan agregasi MAD.
"""

from __future__ import annotations

import numpy as np

from src.config import muat_config
from src.measurement import agregasi_hasil, ukur_dimensi_objek, ukur_tinggi_subjek
from src.segmentation import estimasi_bidang_lantai, hapus_lantai_dari_mask


def test_ukur_tinggi_subjek_dan_terpotong() -> None:
    """Menguji pengukuran tinggi mask sintetis serta deteksi tepi terpotong."""
    cfg = muat_config()
    mask = np.zeros((720, 1280), dtype=np.uint8)
    mask[160:560, 500:600] = 255
    intr = {"f": 1000.0, "cx": 640.0, "cy": 360.0, "B": 20.0}

    res = ukur_tinggi_subjek(mask, 250.0, intr, None, cfg)
    assert res["valid_subjek"] is True
    assert res["terpotong"] is False
    assert abs(res["tinggi_metode_a_cm"] - 100.0) < 0.5

    mask_potong = mask.copy()
    mask_potong[0:10, 500:600] = 255
    res_potong = ukur_tinggi_subjek(mask_potong, 250.0, intr, None, cfg)
    assert res_potong["terpotong"] is True


def test_estimasi_dan_hapus_lantai_ransac() -> None:
    """Menguji RANSAC bidang lantai y=90 cm pada point cloud sintetis + outlier."""
    cfg = muat_config()
    pts3d = np.full((720, 1280, 3), np.nan, dtype=np.float32)
    xs_g = np.linspace(-80, 80, 1280)[None, :]
    zs_g = np.linspace(200, 350, 180)[:, None]
    pts3d[540:, :, 0] = np.broadcast_to(xs_g, (180, 1280))
    pts3d[540:, :, 1] = 90.0
    pts3d[540:, :, 2] = np.broadcast_to(zs_g, (180, 1280))

    plane = estimasi_bidang_lantai(pts3d, (500, 100, 180, 550), cfg)
    assert plane is not None
    assert abs(abs(float(plane[1])) - 1.0) < 0.05

    mask = np.zeros((720, 1280), dtype=np.uint8)
    mask[200:710, 540:640] = 255
    pts3d[700:710, 540:640, 1] = 90.0
    pts3d[700:710, 540:640, 2] = 250.0
    mask_bersih = hapus_lantai_dari_mask(mask, pts3d, plane, 4.0, 0.15)
    assert np.sum(mask_bersih[700:710, 540:640]) == 0


def test_ukur_dimensi_objek_kuboid() -> None:
    """Menguji dimensi minAreaRect (12x8 cm) dan PCA 3D (tinggi ≈ 8 cm) pada kuboid sintetis."""
    rng = np.random.default_rng(0)
    pts = rng.uniform([-10, -6, 196], [10, 6, 204], size=(2400, 3))
    pts_img = np.full((100, 100, 3), np.nan, dtype=np.float32)
    mask_o = np.zeros((100, 100), dtype=np.uint8)
    mask_o[20:60, 20:80] = 255
    ys, xs = np.where(mask_o > 0)
    idx = np.arange(len(ys)) % len(pts)
    pts_img[ys, xs] = pts[idx]

    res = ukur_dimensi_objek(mask_o, pts_img[:, :, 2], pts_img, 200.0, {"f": 1000.0, "cx": 50.0, "cy": 50.0, "B": 20.0})
    assert res["valid_objek"] is True
    assert abs(res["panjang_objek_cm"] - 12.0) < 0.5
    assert abs(res["lebar_objek_cm"] - 8.0) < 0.5
    assert abs(res["tinggi_objek_cm"] - 8.0) < 1.0


def test_agregasi_mad() -> None:
    """Menguji pembuangan outlier ekstrem memakai metode MAD pada 12 frame."""
    cfg = muat_config()
    nilai = [170.0, 171.0, 169.0, 170.5, 170.2, 169.8, 170.1, 170.4, 169.9, 170.3, 45.0, 310.0]
    rows = [
        {
            "valid_subjek": True,
            "terpotong": False,
            "z_subjek_cm": 250.0,
            "tinggi_metode_a_cm": v,
            "tinggi_metode_b_cm": v,
            "valid_objek": True,
            "z_objek_cm": 220.0,
            "panjang_objek_cm": 15.0,
            "lebar_objek_cm": 8.0,
            "tinggi_objek_cm": 4.0,
        }
        for v in nilai
    ]
    agg = agregasi_hasil(rows, cfg)
    stat = agg["metrik"]["tinggi_metode_a_cm"]
    assert abs(stat["median"] - 170.15) < 0.05
    assert stat["n_valid"] == 10
    assert stat["cukup"] is True
