"""
Modul Tahap 1: Kalibrasi kamera monokular dan stereo menggunakan papan chessboard.
Seluruh satuan fisik (objp, T, baseline_cm) dinyatakan dalam sentimeter (cm).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.config import siapkan_direktori_output

EKSTENSI_GAMBAR = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
KRITERIA_SUBPIX = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
KRITERIA_STEREO = (cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 100, 1e-5)


def muat_daftar_pasangan_kalibrasi(dir_kiri: str, dir_kanan: str) -> list[tuple[str, str, str]]:
    """
    Mencocokkan file gambar kalibrasi berdasarkan nama file yang sama pada
    folder kiri dan kanan, diurutkan secara alfabetis.
    Mengembalikan daftar tuple (nama_file, path_kiri, path_kanan).
    """
    p_kiri = Path(dir_kiri)
    p_kanan = Path(dir_kanan)
    if not p_kiri.exists() or not p_kanan.exists():
        raise FileNotFoundError(f"Folder kalibrasi tidak ditemukan: {p_kiri} / {p_kanan}")

    file_kiri = {
        f.name: f for f in p_kiri.iterdir() if f.is_file() and f.suffix.lower() in EKSTENSI_GAMBAR
    }
    file_kanan = {
        f.name: f for f in p_kanan.iterdir() if f.is_file() and f.suffix.lower() in EKSTENSI_GAMBAR
    }

    nama_bersama = sorted(set(file_kiri.keys()) & set(file_kanan.keys()))
    return [(nama, str(file_kiri[nama]), str(file_kanan[nama])) for nama in nama_bersama]


def deteksi_sudut_chessboard(
    img: np.ndarray,
    pola: tuple[int, int],
    subpix_win: int,
    use_sb: bool = False,
) -> np.ndarray | None:
    """
    Mendeteksi sudut dalam chessboard pada citra dan menyempurnakan posisinya
    hingga akurasi sub-piksel. Mengembalikan array (N, 1, 2) float32 atau None.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    if use_sb and hasattr(cv2, "findChessboardCornersSB"):
        ret, corners = cv2.findChessboardCornersSB(
            gray, pola, flags=cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE
        )
        if not ret or corners is None:
            return None
        return corners.reshape(-1, 1, 2).astype(np.float32)

    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    ret, corners = cv2.findChessboardCorners(gray, pola, flags=flags)
    if not ret or corners is None:
        return None

    win = max(3, int(subpix_win))
    corners_halus = cv2.cornerSubPix(gray, corners, (win, win), (-1, -1), KRITERIA_SUBPIX)
    return corners_halus.reshape(-1, 1, 2).astype(np.float32)


def pastikan_urutan_konsisten(corners_kiri: np.ndarray, corners_kanan: np.ndarray) -> np.ndarray:
    """
    Memastikan urutan sudut chessboard kiri dan kanan searah (tidak terbalik 180 derajat).
    """
    v_kiri = corners_kiri[-1, 0] - corners_kiri[0, 0]
    v_kanan = corners_kanan[-1, 0] - corners_kanan[0, 0]
    if float(np.dot(v_kiri, v_kanan)) < 0.0:
        return corners_kanan[::-1].copy()
    return corners_kanan


def _hitung_error_per_view(
    obj_points: list[np.ndarray],
    img_points: list[np.ndarray],
    rvecs: tuple[np.ndarray, ...] | list[np.ndarray],
    tvecs: tuple[np.ndarray, ...] | list[np.ndarray],
    K: np.ndarray,
    D: np.ndarray,
) -> list[float]:
    """Menghitung RMS error reproyeksi (piksel) untuk setiap pasangan view."""
    errors: list[float] = []
    for objp, imgp, rv, tv in zip(obj_points, img_points, rvecs, tvecs):
        proyeksi, _ = cv2.projectPoints(objp, rv, tv, K, D)
        diff = imgp.reshape(-1, 2).astype(np.float64) - proyeksi.reshape(-1, 2).astype(np.float64)
        err = float(np.sqrt(np.mean(np.sum(diff ** 2, axis=1))))
        errors.append(err)
    return errors


def kalibrasi_monokular_adaptif(
    obj_points: list[np.ndarray],
    img_points: list[np.ndarray],
    ukuran_gambar: tuple[int, int],
    max_view_error_px: float,
    min_valid_pairs: int = 15,
) -> tuple[np.ndarray, np.ndarray, float, list[int]]:
    """
    Menjalankan kalibrasi monokular dengan penyaringan adaptif terhadap view
    yang memiliki error reproyeksi melebihi ambang (maksimal 2 iterasi).
    Mengembalikan (K, D, rms, indeks_valid).
    """
    indeks_aktif = list(range(len(obj_points)))
    K = np.eye(3, dtype=np.float64)
    D = np.zeros((1, 5), dtype=np.float64)
    rms = float("inf")

    for iterasi in range(3):
        obj_sub = [obj_points[i] for i in indeks_aktif]
        img_sub = [img_points[i] for i in indeks_aktif]
        rms, K, D, rvecs, tvecs = cv2.calibrateCamera(obj_sub, img_sub, ukuran_gambar, None, None)
        if iterasi == 2 or len(indeks_aktif) <= min_valid_pairs:
            break

        errors = _hitung_error_per_view(obj_sub, img_sub, rvecs, tvecs, K, D)
        med_err = float(np.median(errors))
        batas = max(float(max_view_error_px), 2.0 * med_err)
        indeks_lolos = [idx for idx, err in zip(indeks_aktif, errors) if err <= batas]

        if len(indeks_lolos) == len(indeks_aktif) or len(indeks_lolos) < min_valid_pairs:
            break
        indeks_aktif = indeks_lolos

    return K, D, float(rms), indeks_aktif


def _buat_grid_objek(pola: tuple[int, int], square_size_cm: float) -> np.ndarray:
    """Membuat koordinat 3D sudut chessboard dalam satuan cm."""
    cols, rows = pola
    objp = np.zeros((rows * cols, 3), dtype=np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * float(square_size_cm)
    return objp


def _simpan_bukti_sudut(
    img_kiri: np.ndarray,
    img_kanan: np.ndarray,
    corners_kiri: np.ndarray,
    corners_kanan: np.ndarray,
    pola: tuple[int, int],
    path_keluaran: Path,
) -> None:
    """Menggambar sudut chessboard kiri/kanan berdampingan dan menyimpan ke disk."""
    vis_k = img_kiri.copy()
    vis_kn = img_kanan.copy()
    cv2.drawChessboardCorners(vis_k, pola, corners_kiri, True)
    cv2.drawChessboardCorners(vis_kn, pola, corners_kanan, True)
    gabungan = cv2.resize(cv2.hconcat([vis_k, vis_kn]), (1280, 360))
    cv2.imwrite(str(path_keluaran), gabungan)


def _simpan_yaml(path_yaml: Path, data: dict[str, Any]) -> None:
    """Menyimpan matriks kalibrasi stereo ke format YAML OpenCV."""
    fs = cv2.FileStorage(str(path_yaml), cv2.FILE_STORAGE_WRITE)
    try:
        fs.write("K1", data["K1"])
        fs.write("D1", data["D1"])
        fs.write("K2", data["K2"])
        fs.write("D2", data["D2"])
        fs.write("R", data["R"])
        fs.write("T", data["T"])
        fs.write("E", data["E"])
        fs.write("F", data["F"])
        fs.write("image_size", data["image_size"])
        fs.write("baseline_cm", float(data["baseline_cm"]))
        fs.write("square_size_cm", float(data["square_size_cm"]))
        fs.write("rms_kiri", float(data["rms_kiri"]))
        fs.write("rms_kanan", float(data["rms_kanan"]))
        fs.write("rms_stereo", float(data["rms_stereo"]))
        fs.write("jumlah_pasangan", int(data["jumlah_pasangan"]))
    finally:
        fs.release()


def _tulis_laporan_kalibrasi(path_laporan: Path, hasil: dict[str, Any]) -> None:
    """Menulis ringkasan hasil kalibrasi mono dan stereo ke file teks."""
    lulus_mono = hasil["rms_kiri"] < 0.5 and hasil["rms_kanan"] < 0.5
    lulus_stereo = hasil["rms_stereo"] < 1.0
    lulus_jumlah = hasil["jumlah_pasangan"] >= hasil["min_valid_pairs"]
    status = "LULUS" if (lulus_mono and lulus_stereo and lulus_jumlah) else "PERLU_TINJAUAN"

    lines = [
        "=== LAPORAN KALIBRASI STEREO CAMERA (TAHAP 1) ===",
        f"Status Kriteria   : {status}",
        f"Ukuran Gambar     : {int(hasil['image_size'][0])} x {int(hasil['image_size'][1])} px",
        f"Pola Chessboard   : {hasil['pola'][0]} x {hasil['pola'][1]} sudut dalam",
        f"Square Size       : {hasil['square_size_cm']:.4f} cm",
        f"Pasangan Terdeteksi: {hasil['total_terdeteksi']} pasang",
        f"Pasangan Valid    : {hasil['jumlah_pasangan']} pasang (minimal {hasil['min_valid_pairs']})",
        f"RMS Mono Kiri     : {hasil['rms_kiri']:.4f} px (target < 0.5 px)",
        f"RMS Mono Kanan    : {hasil['rms_kanan']:.4f} px (target < 0.5 px)",
        f"RMS Stereo        : {hasil['rms_stereo']:.4f} px (target < 1.0 px)",
        f"Baseline          : {hasil['baseline_cm']:.4f} cm",
        "",
        "Matriks Intrinsik K1 (Kiri):",
        np.array2string(hasil["K1"], precision=4, suppress_small=True),
        "",
        "Matriks Intrinsik K2 (Kanan):",
        np.array2string(hasil["K2"], precision=4, suppress_small=True),
        "",
        "Vektor Translasi T (cm):",
        np.array2string(hasil["T"].ravel(), precision=4, suppress_small=True),
    ]
    path_laporan.write_text("\n".join(lines), encoding="utf-8")


def kalibrasi_stereo(cfg: dict[str, Any]) -> dict[str, Any]:
    """
    Menjalankan pipeline penuh Tahap 1: deteksi sudut chessboard, kalibrasi
    monokular adaptif kiri & kanan, kalibrasi stereo, serta ekspor .npz/.yaml/laporan.
    """
    cb = cfg["chessboard"]
    sq = cb.get("square_size_cm")
    if sq is None or float(sq) <= 0.0:
        raise ValueError(
            "chessboard.square_size_cm harus bernilai > 0 sebelum kalibrasi stereo dijalankan."
        )
    square_size_cm = float(sq)
    pola = (int(cb["cols"]), int(cb["rows"]))

    cal_cfg = cfg["calibration"]
    subpix_win = int(cal_cfg["subpix_win"])
    max_view_err = float(cal_cfg["max_view_error_px"])
    min_valid_pairs = int(cal_cfg["min_valid_pairs"])
    use_sb = bool(cal_cfg.get("use_sb_detector", False))

    siapkan_direktori_output(cfg)
    params_dir = Path(cfg["paths"]["params_dir"])
    calib_out_dir = Path(cfg["paths"]["output_dir"]) / "calibration"

    pasangan = muat_daftar_pasangan_kalibrasi(cfg["paths"]["calib_left"], cfg["paths"]["calib_right"])
    if not pasangan:
        raise RuntimeError("Tidak ada pasangan gambar kalibrasi yang cocok ditemukan.")

    objp = _buat_grid_objek(pola, square_size_cm)
    obj_points: list[np.ndarray] = []
    img_points_kiri: list[np.ndarray] = []
    img_points_kanan: list[np.ndarray] = []
    nama_terdeteksi: list[str] = []
    ukuran_gambar: tuple[int, int] | None = None

    for nama, path_k, path_kn in pasangan:
        img_k = cv2.imread(path_k)
        img_kn = cv2.imread(path_kn)
        if img_k is None or img_kn is None:
            continue
        if img_k.shape[:2] != img_kn.shape[:2]:
            continue

        h, w = img_k.shape[:2]
        if ukuran_gambar is None:
            ukuran_gambar = (w, h)
        elif ukuran_gambar != (w, h):
            raise ValueError(f"Ukuran gambar kalibrasi tidak seragam pada {nama}: {(w, h)} vs {ukuran_gambar}")

        c_k = deteksi_sudut_chessboard(img_k, pola, subpix_win, use_sb=use_sb)
        c_kn = deteksi_sudut_chessboard(img_kn, pola, subpix_win, use_sb=use_sb)
        if c_k is None or c_kn is None:
            continue

        c_kn = pastikan_urutan_konsisten(c_k, c_kn)
        obj_points.append(objp)
        img_points_kiri.append(c_k)
        img_points_kanan.append(c_kn)
        nama_terdeteksi.append(nama)

        stem = Path(nama).stem
        _simpan_bukti_sudut(img_k, img_kn, c_k, c_kn, pola, calib_out_dir / f"corners_{stem}.png")

    if ukuran_gambar is None or len(obj_points) < min_valid_pairs:
        raise RuntimeError(
            f"Pasangan chessboard terdeteksi hanya {len(obj_points)}, kurang dari minimal {min_valid_pairs}."
        )

    K1, D1, rms_kiri, valid_k = kalibrasi_monokular_adaptif(
        obj_points, img_points_kiri, ukuran_gambar, max_view_err, min_valid_pairs
    )
    K2, D2, rms_kanan, valid_kn = kalibrasi_monokular_adaptif(
        obj_points, img_points_kanan, ukuran_gambar, max_view_err, min_valid_pairs
    )

    indeks_bersama = sorted(set(valid_k) & set(valid_kn))
    if len(indeks_bersama) < min_valid_pairs:
        raise RuntimeError(
            f"Irisan pasangan valid kiri & kanan hanya {len(indeks_bersama)}, kurang dari {min_valid_pairs}."
        )

    obj_stereo = [obj_points[i] for i in indeks_bersama]
    pts_kiri_stereo = [img_points_kiri[i] for i in indeks_bersama]
    pts_kanan_stereo = [img_points_kanan[i] for i in indeks_bersama]

    rms_stereo, K1, D1, K2, D2, R, T, E, F = cv2.stereoCalibrate(
        obj_stereo,
        pts_kiri_stereo,
        pts_kanan_stereo,
        K1,
        D1,
        K2,
        D2,
        ukuran_gambar,
        criteria=KRITERIA_STEREO,
        flags=cv2.CALIB_FIX_INTRINSIC,
    )

    baseline_cm = float(np.linalg.norm(T))
    image_size_arr = np.array([ukuran_gambar[0], ukuran_gambar[1]], dtype=np.int32)

    data_simpan: dict[str, Any] = {
        "K1": K1,
        "D1": D1,
        "K2": K2,
        "D2": D2,
        "R": R,
        "T": T,
        "E": E,
        "F": F,
        "image_size": image_size_arr,
        "baseline_cm": np.float64(baseline_cm),
        "rms_kiri": np.float64(rms_kiri),
        "rms_kanan": np.float64(rms_kanan),
        "rms_stereo": np.float64(rms_stereo),
        "jumlah_pasangan": np.int32(len(indeks_bersama)),
        "square_size_cm": np.float64(square_size_cm),
        "nama_pasangan_valid": np.array([nama_terdeteksi[i] for i in indeks_bersama]),
    }

    path_npz = params_dir / "stereo_calib.npz"
    if path_npz.is_dir():
        raise IsADirectoryError(
            f"Path target '{path_npz}' masih berupa direktori. Pindahkan folder lama tersebut terlebih dahulu."
        )
    np.savez(str(path_npz), **data_simpan)
    _simpan_yaml(params_dir / "stereo_calib.yaml", data_simpan)

    hasil_ringkasan = {
        **data_simpan,
        "baseline_cm": baseline_cm,
        "rms_kiri": float(rms_kiri),
        "rms_kanan": float(rms_kanan),
        "rms_stereo": float(rms_stereo),
        "jumlah_pasangan": len(indeks_bersama),
        "total_terdeteksi": len(obj_points),
        "min_valid_pairs": min_valid_pairs,
        "square_size_cm": square_size_cm,
        "pola": pola,
        "nama_pasangan_valid": [nama_terdeteksi[i] for i in indeks_bersama],
        "path_npz": str(path_npz),
    }
    _tulis_laporan_kalibrasi(params_dir / "calibration_report.txt", hasil_ringkasan)
    return hasil_ringkasan
