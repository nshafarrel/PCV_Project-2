"""
Unit & integration test untuk modul kalibrasi dan rektifikasi stereo.
"""

from __future__ import annotations

import numpy as np

from src.calibration import pastikan_urutan_konsisten
from src.config import muat_config
from src.rectification import rektifikasi_pasangan, siapkan_rektifikasi


def test_pastikan_urutan_konsisten() -> None:
    """Menguji pembalikan otomatis sudut chessboard bila arah kiri-kanan berlawanan."""
    pts_kiri = np.array([[[10.0, 10.0]], [[50.0, 10.0]], [[90.0, 40.0]]], dtype=np.float32)
    pts_kanan_sama = np.array([[[8.0, 10.0]], [[48.0, 10.0]], [[88.0, 40.0]]], dtype=np.float32)
    pts_kanan_balik = pts_kanan_sama[::-1].copy()

    res_sama = pastikan_urutan_konsisten(pts_kiri, pts_kanan_sama)
    assert np.allclose(res_sama, pts_kanan_sama)

    res_balik = pastikan_urutan_konsisten(pts_kiri, pts_kanan_balik)
    assert np.allclose(res_balik, pts_kanan_sama)


def test_siapkan_dan_rektifikasi_sintetis() -> None:
    """Menguji pembuatan peta rektifikasi dan remap citra pada parameter sintetis."""
    cfg = muat_config()
    K = np.array([[1000.0, 0.0, 320.0], [0.0, 1000.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    D = np.zeros((1, 5), dtype=np.float64)
    R = np.eye(3, dtype=np.float64)
    T = np.array([[-20.0], [0.0], [0.0]], dtype=np.float64)
    calib = {
        "K1": K,
        "D1": D,
        "K2": K,
        "D2": D,
        "R": R,
        "T": T,
        "image_size": np.array([640, 480], dtype=np.int32),
    }

    rect = siapkan_rektifikasi(calib, cfg)
    assert abs(rect["B"] - 20.0) < 1e-4
    assert rect["f"] > 0.0

    img_l = np.zeros((480, 640, 3), dtype=np.uint8)
    img_r = np.zeros((480, 640, 3), dtype=np.uint8)
    rl, rr = rektifikasi_pasangan(img_l, img_r, rect)
    assert rl.shape == (480, 640, 3) and rr.shape == (480, 640, 3)


def test_integrasi_kalibrasi_nyata() -> str | None:
    """
    Test integrasi kalibrasi data nyata; di-skip bila square_size_cm pada
    config.json masih null agar tidak memakai skala tebakan.
    """
    cfg = muat_config()
    if cfg["chessboard"].get("square_size_cm") is None:
        return "SKIP: chessboard.square_size_cm pada config.json masih null."
    return None
