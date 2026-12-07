"""
Modul Tahap 3: Perhitungan disparity map menggunakan StereoSGBM + Left-Right
Consistency Check murni OpenCV core, serta konversi ke kedalaman Z (cm) dan 3D.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

MODE_SGBM = {
    "SGBM_3WAY": cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    "SGBM": cv2.STEREO_SGBM_MODE_SGBM,
    "HH": cv2.STEREO_SGBM_MODE_HH,
}


def hitung_num_disparities(f: float, B: float, z_min_cm: float, scale: float) -> int:
    """
    Menghitung jumlah disparity maksimum (kelipatan 16) agar objek sedekat
    z_min_cm tetap berada dalam jangkauan pencocokan SGBM pada skala citra aktif.
    """
    if f <= 0.0 or B <= 0.0 or z_min_cm <= 0.0:
        raise ValueError("Nilai f, B, dan z_min_cm harus positif.")
    disp_max_scaled = (float(f) * float(B) / float(z_min_cm)) * float(scale)
    return max(16, int(math.ceil(disp_max_scaled / 16.0)) * 16)


def buat_matcher_sgbm(
    cfg: dict[str, Any],
    f: float,
    B: float,
) -> tuple[cv2.StereoSGBM, cv2.StereoSGBM | None]:
    """
    Membuat matcher StereoSGBM kiri (dan kanan jika lr_check=True) untuk citra
    grayscale 1 kanal.
    """
    d_cfg = cfg["disparity"]
    bs = int(d_cfg["block_size"])
    scale = float(d_cfg["scale"])
    z_min = float(d_cfg["z_min_cm"])
    num_disp = hitung_num_disparities(f, B, z_min, scale)

    mode_str = str(d_cfg["mode"]).upper()
    mode_cv = MODE_SGBM.get(mode_str, cv2.STEREO_SGBM_MODE_SGBM_3WAY)

    params = dict(
        minDisparity=0,
        numDisparities=num_disp,
        blockSize=bs,
        P1=8 * (bs ** 2),
        P2=32 * (bs ** 2),
        disp12MaxDiff=int(d_cfg["disp12_max_diff"]),
        uniquenessRatio=int(d_cfg["uniqueness_ratio"]),
        speckleWindowSize=int(d_cfg["speckle_window"]),
        speckleRange=int(d_cfg["speckle_range"]),
        preFilterCap=int(d_cfg["pre_filter_cap"]),
        mode=mode_cv,
    )

    matcher_kiri = cv2.StereoSGBM_create(**params)
    matcher_kanan = cv2.StereoSGBM_create(**params) if bool(d_cfg.get("lr_check", True)) else None
    return matcher_kiri, matcher_kanan


def hitung_disparity(
    gray_kiri: np.ndarray,
    gray_kanan: np.ndarray,
    matchers: tuple[cv2.StereoSGBM, cv2.StereoSGBM | None],
    cfg: dict[str, Any],
) -> np.ndarray:
    """
    Menghitung disparity map float32 pada resolusi penuh (setara piksel penuh).
    Piksel tidak valid atau gagal LR-check diberi nilai np.nan.
    """
    if gray_kiri.ndim == 3:
        gray_kiri = cv2.cvtColor(gray_kiri, cv2.COLOR_BGR2GRAY)
    if gray_kanan.ndim == 3:
        gray_kanan = cv2.cvtColor(gray_kanan, cv2.COLOR_BGR2GRAY)

    h_asal, w_asal = gray_kiri.shape[:2]
    d_cfg = cfg["disparity"]
    scale = float(d_cfg["scale"])
    lr_check = bool(d_cfg.get("lr_check", True))
    lr_max_diff = float(d_cfg.get("lr_max_diff_px", 1.0))

    if scale < 1.0:
        w_kecil = max(16, int(round(w_asal * scale)))
        h_kecil = max(16, int(round(h_asal * scale)))
        gk = cv2.resize(gray_kiri, (w_kecil, h_kecil), interpolation=cv2.INTER_AREA)
        gkn = cv2.resize(gray_kanan, (w_kecil, h_kecil), interpolation=cv2.INTER_AREA)
        skala_aktual = w_kecil / float(w_asal)
    else:
        gk, gkn = gray_kiri, gray_kanan
        skala_aktual = 1.0

    matcher_kiri, matcher_kanan = matchers
    disp_kiri = matcher_kiri.compute(gk, gkn).astype(np.float32) / 16.0
    valid = disp_kiri > 0.0

    if lr_check and matcher_kanan is not None:
        disp_kanan = np.fliplr(
            matcher_kanan.compute(np.fliplr(gkn), np.fliplr(gk)).astype(np.float32) / 16.0
        )
        h_s, w_s = disp_kiri.shape
        xs = np.broadcast_to(np.arange(w_s, dtype=np.int32), (h_s, w_s))
        xr = np.round(xs - np.where(valid, disp_kiri, 0.0)).astype(np.int32)
        in_bounds = (xr >= 0) & (xr < w_s)
        xr_aman = np.clip(xr, 0, w_s - 1)
        d_kanan_cocok = np.take_along_axis(disp_kanan, xr_aman, axis=1)
        konsisten = in_bounds & (d_kanan_cocok > 0.0) & (np.abs(disp_kiri - d_kanan_cocok) <= lr_max_diff)
        valid = valid & konsisten

    disp_penuh_scaled = np.where(valid, disp_kiri / skala_aktual, np.nan).astype(np.float32)
    if scale < 1.0:
        disp_out = cv2.resize(disp_penuh_scaled, (w_asal, h_asal), interpolation=cv2.INTER_NEAREST)
    else:
        disp_out = disp_penuh_scaled
    return disp_out


def disparity_ke_kedalaman(disp: np.ndarray, f: float, B: float) -> np.ndarray:
    """Mengonversi disparity map (piksel penuh) menjadi peta kedalaman Z dalam cm."""
    depth = np.full(disp.shape, np.nan, dtype=np.float32)
    valid = np.isfinite(disp) & (disp > 0.0)
    depth[valid] = (float(f) * float(B)) / disp[valid]
    return depth


def disparity_ke_titik_3d(disp: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """
    Memproyeksikan ulang disparity map ke koordinat 3D (X, Y, Z) dalam cm
    menggunakan matriks Q, dengan memastikan tanda Z positif pada piksel valid.
    """
    valid = np.isfinite(disp) & (disp > 0.0)
    disp_aman = np.where(valid, disp, 0.0).astype(np.float32)
    pts3d = cv2.reprojectImageTo3D(disp_aman, Q).astype(np.float32)

    if np.any(valid):
        z_med = float(np.nanmedian(pts3d[:, :, 2][valid]))
        if z_med < 0.0:
            pts3d = -pts3d

    pts3d[~valid] = np.nan
    return pts3d


def hitung_resolusi_kedalaman(z_cm: float, f: float, B: float, delta_d: float = 1.0) -> float:
    """Menghitung ketidakpastian kedalaman delta_Z (cm) akibat pergeseran delta_d piksel."""
    if f <= 0.0 or B <= 0.0:
        raise ValueError("Nilai f dan B harus positif.")
    return float(((float(z_cm) ** 2) / (float(f) * float(B))) * float(delta_d))
