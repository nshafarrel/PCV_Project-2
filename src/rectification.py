"""
Modul Tahap 2: Stereo rectification beserta pembuktian visual dan kuantitatif
bahwa titik korespondensi berada pada baris epipolar yang sama.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.calibration import (
    deteksi_sudut_chessboard,
    muat_daftar_pasangan_kalibrasi,
    pastikan_urutan_konsisten,
)
from src.config import siapkan_direktori_output
from src.stereo_io import baca_pasangan_frame


def muat_parameter_kalibrasi(path_npz: str | Path) -> dict[str, Any]:
    """Memuat seluruh matriks dan metadata kalibrasi dari file stereo_calib.npz."""
    p = Path(path_npz)
    if not p.exists():
        raise FileNotFoundError(
            f"File kalibrasi '{p}' tidak ditemukan. Jalankan perintah 'calibrate' terlebih dahulu."
        )
    with np.load(str(p)) as data:
        return {k: data[k] for k in data.files}


def siapkan_rektifikasi(calib: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    """
    Menghitung matriks rektifikasi stereo (R1, R2, P1, P2, Q) dan lookup map
    undistort-rectify untuk kamera kiri dan kanan saat runtime.
    """
    K1, D1 = calib["K1"], calib["D1"]
    K2, D2 = calib["K2"], calib["D2"]
    R, T = calib["R"], calib["T"]
    img_sz = calib["image_size"].ravel()
    ukuran_gambar = (int(img_sz[0]), int(img_sz[1]))

    alpha = float(cfg["rectification"]["alpha"])
    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        K1,
        D1,
        K2,
        D2,
        ukuran_gambar,
        R,
        T,
        flags=cv2.CALIB_ZERO_DISPARITY,
        alpha=alpha,
    )

    map1_kiri, map2_kiri = cv2.initUndistortRectifyMap(K1, D1, R1, P1, ukuran_gambar, cv2.CV_16SC2)
    map1_kanan, map2_kanan = cv2.initUndistortRectifyMap(K2, D2, R2, P2, ukuran_gambar, cv2.CV_16SC2)

    f = float(P1[0, 0])
    cx = float(P1[0, 2])
    cy = float(P1[1, 2])
    baseline_cm = float(-P2[0, 3] / P2[0, 0])

    nama_valid = calib.get("nama_pasangan_valid")
    if nama_valid is not None:
        nama_valid = [str(x) for x in list(nama_valid)]

    return {
        "R1": R1,
        "R2": R2,
        "P1": P1,
        "P2": P2,
        "Q": Q,
        "roi1": roi1,
        "roi2": roi2,
        "map1_kiri": map1_kiri,
        "map2_kiri": map2_kiri,
        "map1_kanan": map1_kanan,
        "map2_kanan": map2_kanan,
        "f": f,
        "cx": cx,
        "cy": cy,
        "B": baseline_cm,
        "ukuran_gambar": ukuran_gambar,
        "nama_pasangan_valid": nama_valid,
    }


def rektifikasi_pasangan(
    frame_kiri: np.ndarray,
    frame_kanan: np.ndarray,
    rect: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Menerapkan peta undistort-rectify pada sepasang frame kiri dan kanan."""
    rk = cv2.remap(frame_kiri, rect["map1_kiri"], rect["map2_kiri"], cv2.INTER_LINEAR)
    rkn = cv2.remap(frame_kanan, rect["map1_kanan"], rect["map2_kanan"], cv2.INTER_LINEAR)
    return rk, rkn


def evaluasi_epipolar_chessboard(rect: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    """
    Mengukur error keselarasan baris epipolar |y_L - y_R| pada sudut chessboard
    setelah kedua gambar direktifikasi.
    """
    cb = cfg["chessboard"]
    pola = (int(cb["cols"]), int(cb["rows"]))
    cal_cfg = cfg["calibration"]
    subpix_win = int(cal_cfg["subpix_win"])
    use_sb = bool(cal_cfg.get("use_sb_detector", False))
    maks_eval = int(cfg["rectification"]["n_chessboard_eval"])

    pasangan = muat_daftar_pasangan_kalibrasi(cfg["paths"]["calib_left"], cfg["paths"]["calib_right"])
    valid_set = set(rect["nama_pasangan_valid"]) if rect.get("nama_pasangan_valid") else None
    if valid_set is not None:
        pasangan = [p for p in pasangan if p[0] in valid_set]

    selisih_y: list[np.ndarray] = []
    jumlah_pasangan_dievaluasi = 0

    for _, path_k, path_kn in pasangan:
        if jumlah_pasangan_dievaluasi >= maks_eval:
            break
        img_k = cv2.imread(path_k)
        img_kn = cv2.imread(path_kn)
        if img_k is None or img_kn is None:
            continue

        rk, rkn = rektifikasi_pasangan(img_k, img_kn, rect)
        ck = deteksi_sudut_chessboard(rk, pola, subpix_win, use_sb=use_sb)
        ckn = deteksi_sudut_chessboard(rkn, pola, subpix_win, use_sb=use_sb)
        if ck is None or ckn is None:
            continue

        ckn = pastikan_urutan_konsisten(ck, ckn)
        dy = np.abs(ck.reshape(-1, 2)[:, 1] - ckn.reshape(-1, 2)[:, 1])
        selisih_y.append(dy)
        jumlah_pasangan_dievaluasi += 1

    if not selisih_y:
        raise RuntimeError("Tidak ada sudut chessboard yang berhasil dideteksi setelah rektifikasi.")

    semua_dy = np.concatenate(selisih_y)
    return {
        "jumlah_pasangan": jumlah_pasangan_dievaluasi,
        "jumlah_titik": int(semua_dy.size),
        "mean_dy_px": float(np.mean(semua_dy)),
        "median_dy_px": float(np.median(semua_dy)),
        "p95_dy_px": float(np.percentile(semua_dy, 95)),
        "max_dy_px": float(np.max(semua_dy)),
    }


def evaluasi_epipolar_orb(
    rect_kiri: np.ndarray,
    rect_kanan: np.ndarray,
    path_gambar: str,
    ratio: float = 0.75,
    dy_tol_px: float = 1.5,
) -> dict[str, Any]:
    """
    Mendeteksi korespondensi fitur ORB pada pasangan frame video ter-rektifikasi,
    menggambar garis kecocokan, dan menghitung error vertikal |dy|.
    """
    gk = cv2.cvtColor(rect_kiri, cv2.COLOR_BGR2GRAY)
    gkn = cv2.cvtColor(rect_kanan, cv2.COLOR_BGR2GRAY)

    orb = cv2.ORB_create(nfeatures=1200)
    kp_k, des_k = orb.detectAndCompute(gk, None)
    kp_kn, des_kn = orb.detectAndCompute(gkn, None)

    if des_k is None or des_kn is None or len(kp_k) < 2 or len(kp_kn) < 2:
        cv2.imwrite(path_gambar, cv2.hconcat([rect_kiri, rect_kanan]))
        return {"jumlah_kecocokan": 0, "median_dy_px": None, "persen_sejajar": 0.0}

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    knn_matches = matcher.knnMatch(des_k, des_kn, k=2)
    bagus = []
    for pair in knn_matches:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < ratio * n.distance:
            pt_k = kp_k[m.queryIdx].pt
            pt_kn = kp_kn[m.trainIdx].pt
            # Pastikan disparity positif wajar untuk pasangan stereo sejajar
            if pt_k[0] - pt_kn[0] >= 0.0:
                bagus.append(m)

    bagus = sorted(bagus, key=lambda x: x.distance)
    tampil_matches = bagus[:80]
    vis = cv2.drawMatches(
        rect_kiri,
        kp_k,
        rect_kanan,
        kp_kn,
        tampil_matches,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    Path(path_gambar).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(path_gambar, cv2.resize(vis, (1600, 450)))

    if not bagus:
        return {"jumlah_kecocokan": 0, "median_dy_px": None, "persen_sejajar": 0.0}

    dy = np.array([abs(kp_k[m.queryIdx].pt[1] - kp_kn[m.trainIdx].pt[1]) for m in bagus], dtype=np.float64)
    persen = float(np.mean(dy <= dy_tol_px) * 100.0)
    return {
        "jumlah_kecocokan": len(bagus),
        "median_dy_px": float(np.median(dy)),
        "mean_dy_px": float(np.mean(dy)),
        "persen_sejajar": persen,
    }


def _gambar_garis_epipolar(
    img_kiri: np.ndarray,
    img_kanan: np.ndarray,
    spacing_px: int,
    warna: tuple[int, int, int],
    label: str,
) -> np.ndarray:
    """Menggabungkan dua gambar berdampingan dengan garis horizontal tiap spacing_px."""
    gab = cv2.hconcat([img_kiri.copy(), img_kanan.copy()])
    h, w = gab.shape[:2]
    for y in range(spacing_px, h, spacing_px):
        cv2.line(gab, (0, y), (w, y), warna, 1)
    cv2.rectangle(gab, (10, 10), (470, 48), (20, 20, 20), -1)
    cv2.putText(gab, label, (20, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.8, warna, 2)
    return gab


def jalankan_rektifikasi_dan_bukti(cfg: dict[str, Any]) -> dict[str, Any]:
    """
    Menjalankan Tahap 2 penuh: menyiapkan rektifikasi dari hasil kalibrasi,
    membuat gambar bukti before_after.png, orb_matches.png, serta laporan teks.
    """
    siapkan_direktori_output(cfg)
    params_dir = Path(cfg["paths"]["params_dir"])
    rect_out = Path(cfg["paths"]["output_dir"]) / "rectification"

    calib = muat_parameter_kalibrasi(params_dir / "stereo_calib.npz")
    rect = siapkan_rektifikasi(calib, cfg)

    rect_cfg = cfg["rectification"]
    sample_idx = int(rect_cfg["sample_frame"])
    spacing = int(rect_cfg["line_spacing_px"])
    ratio = float(rect_cfg["orb_ratio"])
    dy_tol = float(rect_cfg["orb_dy_tol_px"])

    sampel = list(baca_pasangan_frame(cfg, start_frame=sample_idx, end_frame=sample_idx + 1, step=1))
    if not sampel:
        sampel = list(baca_pasangan_frame(cfg, start_frame=0, end_frame=1, step=1))
    if not sampel:
        raise RuntimeError("Tidak ada frame video yang dapat dibaca untuk bukti rektifikasi.")

    idx_vid, fk, fkn = sampel[0]
    if (fk.shape[1], fk.shape[0]) != rect["ukuran_gambar"]:
        raise ValueError(
            f"Resolusi video {(fk.shape[1], fk.shape[0])} tidak sesuai kalibrasi {rect['ukuran_gambar']}."
        )

    rk, rkn = rektifikasi_pasangan(fk, fkn, rect)

    atas = _gambar_garis_epipolar(fk, fkn, spacing, (0, 0, 255), f"SEBELUM REKTIFIKASI (Frame {idx_vid})")
    bawah = _gambar_garis_epipolar(rk, rkn, spacing, (0, 220, 0), f"SESUDAH REKTIFIKASI (Frame {idx_vid})")
    before_after = cv2.resize(cv2.vconcat([atas, bawah]), (1600, 900))
    path_ba = rect_out / "before_after.png"
    cv2.imwrite(str(path_ba), before_after)

    path_orb = rect_out / "orb_matches.png"
    hasil_cb = evaluasi_epipolar_chessboard(rect, cfg)
    hasil_orb = evaluasi_epipolar_orb(rk, rkn, str(path_orb), ratio=ratio, dy_tol_px=dy_tol)

    status = "LULUS" if hasil_cb["mean_dy_px"] < 1.0 else "PERLU_TINJAUAN"
    lines = [
        "=== LAPORAN STEREO RECTIFICATION (TAHAP 2) ===",
        f"Status Kriteria (mean |dy| < 1.0 px): {status}",
        f"Intrinsik Baru -> f={rect['f']:.2f} px, cx={rect['cx']:.2f}, cy={rect['cy']:.2f}, B={rect['B']:.4f} cm",
        "",
        "1. Evaluasi Kuantitatif pada Sudut Chessboard Ter-rektifikasi:",
        f"   Jumlah pasangan / titik : {hasil_cb['jumlah_pasangan']} pasang / {hasil_cb['jumlah_titik']} titik",
        f"   Mean |yL - yR|          : {hasil_cb['mean_dy_px']:.4f} px",
        f"   Median |yL - yR|        : {hasil_cb['median_dy_px']:.4f} px",
        f"   P95 |yL - yR|           : {hasil_cb['p95_dy_px']:.4f} px",
        f"   Max |yL - yR|           : {hasil_cb['max_dy_px']:.4f} px",
        "",
        f"2. Evaluasi Korespondensi Fitur ORB pada Frame Video #{idx_vid}:",
        f"   Jumlah kecocokan valid  : {hasil_orb['jumlah_kecocokan']}",
        f"   Median |dy|             : {hasil_orb['median_dy_px']}",
        f"   Persentase |dy| <= {dy_tol}px: {hasil_orb['persen_sejajar']:.2f}%",
        "",
        f"Artefak Visual: {path_ba.name}, {path_orb.name}",
    ]
    path_rep = rect_out / "rectification_report.txt"
    path_rep.write_text("\n".join(lines), encoding="utf-8")

    return {
        "status": status,
        "chessboard": hasil_cb,
        "orb": hasil_orb,
        "f": rect["f"],
        "B": rect["B"],
        "before_after": str(path_ba),
        "orb_matches": str(path_orb),
        "report": str(path_rep),
    }
