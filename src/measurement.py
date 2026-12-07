"""
Modul Tahap 4: Pengukuran tinggi subjek & dimensi P/L/T objek dalam satuan cm,
orkestrasi loop pemrosesan video, serta agregasi robust berbasis MAD.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from src.config import siapkan_direktori_output
from src.disparity_depth import (
    buat_matcher_sgbm,
    disparity_ke_kedalaman,
    disparity_ke_titik_3d,
    hitung_disparity,
    hitung_resolusi_kedalaman,
)
from src.rectification import muat_parameter_kalibrasi, rektifikasi_pasangan, siapkan_rektifikasi
from src.segmentation import (
    PelacakGaris,
    buat_tracker_objek,
    estimasi_bidang_lantai,
    hapus_lantai_dari_mask,
    inisialisasi_roi,
    lacak_objek,
    segmentasi_objek,
    segmentasi_subjek,
)
from src.stereo_io import baca_pasangan_frame, buat_penulis_video, info_video_stereo
from src.visualization import gambar_anotasi, warna_disparity

KOLOM_CSV_FRAME = [
    "frame",
    "valid_subjek",
    "terpotong",
    "z_subjek_cm",
    "tinggi_metode_a_cm",
    "tinggi_metode_b_cm",
    "valid_objek",
    "z_objek_cm",
    "panjang_objek_cm",
    "lebar_objek_cm",
    "tinggi_objek_cm",
    "status_objek",
]


def proyeksi_balik_3d(u: float, v: float, z_cm: float, intr: dict[str, Any]) -> np.ndarray:
    """Memproyeksikan piksel (u, v) dan kedalaman Z (cm) ke koordinat 3D (X, Y, Z) cm."""
    f = float(intr["f"])
    cx = float(intr["cx"])
    cy = float(intr["cy"])
    z = float(z_cm)
    x = ((float(u) - cx) * z) / f
    y = ((float(v) - cy) * z) / f
    return np.array([x, y, z], dtype=np.float64)


def ukur_tinggi_subjek(
    mask_subjek: np.ndarray,
    z_ref: float | None,
    intr: dict[str, Any],
    plane: np.ndarray | None,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """
    Mengukur tinggi subjek dalam cm memakai proyeksi balik 3D kepala-kaki (Metode A)
    dan jarak titik kepala 3D ke bidang lantai RANSAC (Metode B).
    """
    if z_ref is None or z_ref <= 0.0 or not np.any(mask_subjek > 0):
        return {
            "valid_subjek": False,
            "terpotong": False,
            "z_subjek_cm": z_ref,
            "tinggi_metode_a_cm": None,
            "tinggi_metode_b_cm": None,
        }

    h = mask_subjek.shape[0]
    s_cfg = cfg["subject"]
    min_run = int(s_cfg["min_run_px"])
    margin = int(s_cfg["edge_margin_px"])

    row_counts = np.sum(mask_subjek > 0, axis=1)
    baris_valid = np.where(row_counts >= min_run)[0]
    if len(baris_valid) < 2:
        return {
            "valid_subjek": False,
            "terpotong": False,
            "z_subjek_cm": float(z_ref),
            "tinggi_metode_a_cm": None,
            "tinggi_metode_b_cm": None,
        }

    y_top = int(baris_valid[0])
    y_bot = int(baris_valid[-1])
    x_top = float(np.median(np.where(mask_subjek[y_top] > 0)[0]))
    x_bot = float(np.median(np.where(mask_subjek[y_bot] > 0)[0]))
    terpotong = bool((y_top <= margin) or (y_bot >= h - margin))

    p_top = proyeksi_balik_3d(x_top, float(y_top), float(z_ref), intr)
    p_bot = proyeksi_balik_3d(x_bot, float(y_bot), float(z_ref), intr)
    tinggi_a = float(np.linalg.norm(p_bot - p_top))

    tinggi_b: float | None = None
    if plane is not None:
        denom = float(np.linalg.norm(plane[:3]))
        if denom > 1e-9:
            tinggi_b = float(abs(np.dot(p_top, plane[:3]) + plane[3]) / denom)

    return {
        "valid_subjek": True,
        "terpotong": terpotong,
        "z_subjek_cm": float(z_ref),
        "tinggi_metode_a_cm": tinggi_a,
        "tinggi_metode_b_cm": tinggi_b,
        "y_top": y_top,
        "y_bot": y_bot,
    }


def ukur_dimensi_objek(
    mask_objek: np.ndarray,
    depth_cm: np.ndarray,
    points3d: np.ndarray,
    z_obj: float | None,
    intr: dict[str, Any],
) -> dict[str, Any]:
    """
    Mengukur dimensi Panjang & Lebar objek dari minAreaRect pada mask serta
    ketebalan/Tinggi (dan pembanding 3D) via PCA (SVD) point cloud 3D dalam mask.
    """
    kosong = {
        "valid_objek": False,
        "z_objek_cm": z_obj,
        "panjang_objek_cm": None,
        "lebar_objek_cm": None,
        "tinggi_objek_cm": None,
        "pca_dimensi_cm": None,
        "di_bawah_resolusi_kedalaman": False,
    }
    if z_obj is None or z_obj <= 0.0 or not np.any(mask_objek > 0):
        return kosong

    kontur, _ = cv2.findContours(mask_objek, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not kontur:
        return kosong

    terbesar = max(kontur, key=cv2.contourArea)
    if cv2.contourArea(terbesar) <= 0.0:
        return kosong

    _, (w_px, h_px), _ = cv2.minAreaRect(terbesar)
    f = float(intr["f"])
    panjang_cm = float(max(w_px, h_px) * float(z_obj) / f)
    lebar_cm = float(min(w_px, h_px) * float(z_obj) / f)

    valid_3d = (mask_objek > 0) & np.all(np.isfinite(points3d), axis=2) & (points3d[:, :, 2] > 0.0)
    pts = points3d[valid_3d]

    tinggi_cm: float | None = None
    pca_dim: list[float] | None = None
    if len(pts) >= 15:
        pts_c = pts.astype(np.float64) - np.mean(pts.astype(np.float64), axis=0)
        _, _, vt = np.linalg.svd(pts_c, full_matrices=False)
        proj = pts_c @ vt.T
        rentang = np.percentile(proj, 98, axis=0) - np.percentile(proj, 2, axis=0)
        urutan = sorted([float(v) for v in rentang], reverse=True)
        pca_dim = urutan
        tinggi_cm = urutan[2]

    di_bawah_res = False
    if tinggi_cm is not None and "B" in intr and float(intr["B"]) > 0.0:
        delta_z = hitung_resolusi_kedalaman(float(z_obj), f, float(intr["B"]), 1.0)
        di_bawah_res = bool(tinggi_cm < delta_z)

    return {
        "valid_objek": True,
        "z_objek_cm": float(z_obj),
        "panjang_objek_cm": panjang_cm,
        "lebar_objek_cm": lebar_cm,
        "tinggi_objek_cm": tinggi_cm,
        "pca_dimensi_cm": pca_dim,
        "di_bawah_resolusi_kedalaman": di_bawah_res,
    }


def _agregasi_satu_metrik(
    nilai: list[float],
    mad_k: float,
    min_valid_frames: int,
    n_total: int,
) -> dict[str, Any]:
    """Menyaring outlier memakai MAD lalu menghitung median, std, dan IQR."""
    if not nilai:
        return {
            "median": None,
            "std": None,
            "iqr": None,
            "n_valid": 0,
            "n_total": n_total,
            "cukup": False,
        }

    arr = np.array(nilai, dtype=np.float64)
    med0 = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med0)))
    if mad > 0.0:
        batas = float(mad_k) * 1.4826 * mad
        bersih = arr[np.abs(arr - med0) <= batas]
        if len(bersih) == 0:
            bersih = arr
    else:
        bersih = arr

    n_valid = int(len(bersih))
    q25, q75 = np.percentile(bersih, [25, 75])
    return {
        "median": float(np.median(bersih)),
        "std": float(np.std(bersih, ddof=0)),
        "iqr": float(q75 - q25),
        "n_valid": n_valid,
        "n_total": n_total,
        "cukup": bool(n_valid >= min_valid_frames),
    }


def agregasi_hasil(
    rows: list[dict[str, Any]],
    cfg: dict[str, Any],
    intr: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Mengagregasi hasil pengukuran seluruh frame dengan membuang frame tidak valid,
    frame terpotong (untuk subjek), serta outlier berbasis MAD.
    """
    agg_cfg = cfg["aggregation"]
    mad_k = float(agg_cfg["mad_k"])
    min_valid = int(agg_cfg["min_valid_frames"])
    n_total = len(rows)

    metrik_subjek = ("z_subjek_cm", "tinggi_metode_a_cm", "tinggi_metode_b_cm")
    metrik_objek = ("z_objek_cm", "panjang_objek_cm", "lebar_objek_cm", "tinggi_objek_cm")

    hasil_metrik: dict[str, Any] = {}
    for m in metrik_subjek:
        vals = [
            float(r[m])
            for r in rows
            if r.get("valid_subjek") and not r.get("terpotong") and r.get(m) is not None and np.isfinite(r[m])
        ]
        hasil_metrik[m] = _agregasi_satu_metrik(vals, mad_k, min_valid, n_total)

    for m in metrik_objek:
        vals = [
            float(r[m])
            for r in rows
            if r.get("valid_objek") and r.get(m) is not None and np.isfinite(r[m])
        ]
        hasil_metrik[m] = _agregasi_satu_metrik(vals, mad_k, min_valid, n_total)

    n_terpotong = int(sum(1 for r in rows if r.get("terpotong")))
    res_subjek = None
    res_objek = None
    if intr is not None and intr.get("f") and intr.get("B"):
        z_s_med = hasil_metrik["z_subjek_cm"]["median"]
        z_o_med = hasil_metrik["z_objek_cm"]["median"]
        if z_s_med is not None:
            res_subjek = hitung_resolusi_kedalaman(z_s_med, float(intr["f"]), float(intr["B"]))
        if z_o_med is not None:
            res_objek = hitung_resolusi_kedalaman(z_o_med, float(intr["f"]), float(intr["B"]))

    catatan: list[str] = []
    if n_total > 0 and n_terpotong > 0.5 * n_total:
        catatan.append(
            f"Sebanyak {n_terpotong}/{n_total} frame mengalami subjek terpotong batas frame."
        )
    t_obj_med = hasil_metrik["tinggi_objek_cm"]["median"]
    if t_obj_med is not None and res_objek is not None and t_obj_med < res_objek:
        catatan.append(
            f"Tinggi/tebal objek terukur ({t_obj_med:.2f} cm) berada di bawah resolusi kedalaman ({res_objek:.2f} cm/px)."
        )

    return {
        "n_total_frame": n_total,
        "n_frame_subjek_terpotong": n_terpotong,
        "resolusi_kedalaman_subjek_cm": res_subjek,
        "resolusi_kedalaman_objek_cm": res_objek,
        "catatan_keterbatasan": catatan,
        "metrik": hasil_metrik,
    }


def _simpan_peta_kedalaman_sampel(depth_cm: np.ndarray, path_keluaran: Path) -> None:
    """Menyimpan visualisasi peta kedalaman Z dalam format PNG colormap."""
    valid = np.isfinite(depth_cm) & (depth_cm > 0.0)
    out = np.zeros((*depth_cm.shape[:2], 3), dtype=np.uint8)
    if np.any(valid):
        vals = depth_cm[valid]
        zmin, zmax = float(np.percentile(vals, 2)), float(np.percentile(vals, 98))
        if zmax <= zmin:
            zmax = zmin + 1.0
        norm = np.clip((depth_cm - zmin) / (zmax - zmin), 0.0, 1.0)
        gray = np.where(valid, (1.0 - norm) * 255.0, 0.0).astype(np.uint8)
        colored = cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)
        out[valid] = colored[valid]
    cv2.imwrite(str(path_keluaran), out)


def _tulis_csv_frame(path_csv: Path, rows: list[dict[str, Any]]) -> None:
    """Menulis hasil pengukuran per frame ke file CSV."""
    with path_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(KOLOM_CSV_FRAME)
        for r in rows:
            writer.writerow([
                r["frame"],
                int(bool(r["valid_subjek"])),
                int(bool(r["terpotong"])),
                f"{r['z_subjek_cm']:.2f}" if r.get("z_subjek_cm") is not None else "",
                f"{r['tinggi_metode_a_cm']:.2f}" if r.get("tinggi_metode_a_cm") is not None else "",
                f"{r['tinggi_metode_b_cm']:.2f}" if r.get("tinggi_metode_b_cm") is not None else "",
                int(bool(r["valid_objek"])),
                f"{r['z_objek_cm']:.2f}" if r.get("z_objek_cm") is not None else "",
                f"{r['panjang_objek_cm']:.2f}" if r.get("panjang_objek_cm") is not None else "",
                f"{r['lebar_objek_cm']:.2f}" if r.get("lebar_objek_cm") is not None else "",
                f"{r['tinggi_objek_cm']:.2f}" if r.get("tinggi_objek_cm") is not None else "",
                r.get("status_objek", ""),
            ])


def _info_subjek_kosong() -> dict[str, Any]:
    """Mengembalikan struktur default info subjek saat kotak belum dipilih."""
    return {
        "valid_subjek": False,
        "terpotong": False,
        "z_subjek_cm": None,
        "tinggi_metode_a_cm": None,
        "tinggi_metode_b_cm": None,
        "bbox": None,
    }


def _info_objek_kosong(status: str = "belum_dipilih") -> dict[str, Any]:
    """Mengembalikan struktur default info objek saat belum dipilih atau hilang."""
    return {
        "valid_objek": False,
        "z_objek_cm": None,
        "panjang_objek_cm": None,
        "lebar_objek_cm": None,
        "tinggi_objek_cm": None,
        "bbox": None,
        "status": status,
    }


def _simpan_session_roi(
    out_dir: Path,
    frame_idx: int,
    bbox_subjek: tuple[int, int, int, int] | None,
    bbox_objek: tuple[int, int, int, int] | None,
    garis_subjek: tuple[tuple[float, float], tuple[float, float]] | None = None,
    garis_objek: tuple[tuple[float, float], tuple[float, float]] | None = None,
) -> None:
    """Menyimpan koordinat ROI atau garis subjek & objek terakhir ke output/session_roi.json."""
    data = {
        "init_frame": int(frame_idx),
        "subject_roi": [int(v) for v in bbox_subjek] if bbox_subjek is not None else None,
        "object_roi": [int(v) for v in bbox_objek] if bbox_objek is not None else None,
        "subject_line": [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in garis_subjek]
        if garis_subjek is not None
        else None,
        "object_line": [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in garis_objek]
        if garis_objek is not None
        else None,
    }
    path_roi = out_dir / "session_roi.json"
    path_roi.parent.mkdir(parents=True, exist_ok=True)
    path_roi.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _pilih_garis_manual(
    judul: str,
    frame: np.ndarray,
    warna: tuple[int, int, int] = (255, 190, 0),
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """
    Membuka jendela interaktif untuk menarik garis pengukuran manual (klik & seret
    dari titik awal ke titik akhir, misal kaki ke kepala), lalu konfirmasi Enter/Spasi.
    """
    h_asal, w_asal = frame.shape[:2]
    lebar_tampil = min(1120, w_asal)
    skala = lebar_tampil / float(w_asal)
    tinggi_tampil = int(round(h_asal * skala))
    dasar = cv2.resize(frame, (lebar_tampil, tinggi_tampil))

    state: dict[str, Any] = {"p1": None, "p2": None, "menarik": False}

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: Any) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            state["p1"] = (x, y)
            state["p2"] = (x, y)
            state["menarik"] = True
        elif event == cv2.EVENT_MOUSEMOVE and state["menarik"]:
            state["p2"] = (x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            state["p2"] = (x, y)
            state["menarik"] = False

    cv2.namedWindow(judul)
    cv2.setMouseCallback(judul, on_mouse)

    try:
        while True:
            tampil = dasar.copy()
            cv2.rectangle(tampil, (0, 0), (lebar_tampil, 38), (24, 24, 28), -1)
            cv2.putText(
                tampil,
                "Klik & seret garis (mis. kaki -> kepala) | [Enter/Spasi] Konfirmasi  [Esc] Batal",
                (12, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 225, 255),
                1,
            )
            if state["p1"] is not None and state["p2"] is not None:
                p1_d, p2_d = state["p1"], state["p2"]
                cv2.line(tampil, p1_d, p2_d, warna, 3, cv2.LINE_AA)
                cv2.circle(tampil, p1_d, 5, warna, -1, cv2.LINE_AA)
                cv2.circle(tampil, p2_d, 5, warna, -1, cv2.LINE_AA)
                pjg_px = float(np.hypot((p2_d[0] - p1_d[0]) / skala, (p2_d[1] - p1_d[1]) / skala))
                cv2.putText(
                    tampil,
                    f"Panjang garis: {pjg_px:.1f} px",
                    (min(p1_d[0], p2_d[0]) + 10, max(58, min(p1_d[1], p2_d[1]) - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    warna,
                    2,
                )

            cv2.imshow(judul, tampil)
            k = cv2.waitKey(20) & 0xFF
            if k in (13, 10, ord(" ")):
                if state["p1"] is not None and state["p2"] is not None:
                    p1_o = (state["p1"][0] / skala, state["p1"][1] / skala)
                    p2_o = (state["p2"][0] / skala, state["p2"][1] / skala)
                    if float(np.hypot(p2_o[0] - p1_o[0], p2_o[1] - p1_o[1])) >= 8.0:
                        return (p1_o, p2_o)
                return None
            if k in (27, ord("c"), ord("C")):
                return None
    finally:
        cv2.destroyWindow(judul)


def _ukur_garis_frame(
    p1: tuple[float, float],
    p2: tuple[float, float],
    depth_cm: np.ndarray,
    z_prev: float | None,
    intr: dict[str, Any],
    cfg: dict[str, Any],
    adalah_subjek: bool,
) -> tuple[dict[str, Any], float | None]:
    """
    Mengukur tinggi/panjang (cm) dan jarak Z (cm) dari garis dua titik (p1 -> p2)
    dengan mengambil median kedalaman di sepanjang bagian tengah garis + EMA halus.
    """
    h, w = depth_cm.shape[:2]
    band = float(cfg["subject"]["depth_band_cm"] if adalah_subjek else cfg["object"]["depth_band_cm"])
    r_patch = 8 if adalah_subjek else 5

    sampel_z: list[np.ndarray] = []
    for t in np.linspace(0.20, 0.80, 25):
        cx = int(round(p1[0] + t * (p2[0] - p1[0])))
        cy = int(round(p1[1] + t * (p2[1] - p1[1])))
        x1, x2 = max(0, cx - r_patch), min(w, cx + r_patch + 1)
        y1, y2 = max(0, cy - r_patch), min(h, cy + r_patch + 1)
        if x2 > x1 and y2 > y1:
            patch = depth_cm[y1:y2, x1:x2]
            v = patch[np.isfinite(patch) & (patch > 0.0)]
            if v.size > 0:
                sampel_z.append(v)

    z_ref: float | None = z_prev
    if sampel_z:
        semua_z = np.concatenate(sampel_z)
        if z_prev is not None:
            dekat = semua_z[np.abs(semua_z - float(z_prev)) <= band]
            z_now = float(np.median(dekat)) if dekat.size >= 10 else float(np.median(semua_z))
            z_ref = 0.35 * z_now + 0.65 * float(z_prev)
        else:
            z_ref = float(np.median(semua_z))

    if z_ref is None or z_ref <= 0.0:
        if adalah_subjek:
            info = _info_subjek_kosong()
            info["line"] = (p1, p2)
            return info, z_prev
        info = _info_objek_kosong("depth_kosong")
        info["line"] = (p1, p2)
        return info, z_prev

    p1_3d = proyeksi_balik_3d(p1[0], p1[1], z_ref, intr)
    p2_3d = proyeksi_balik_3d(p2[0], p2[1], z_ref, intr)
    tinggi_cm = float(np.linalg.norm(p2_3d - p1_3d))

    if adalah_subjek:
        margin = int(cfg["subject"]["edge_margin_px"])
        y_min, y_max = min(p1[1], p2[1]), max(p1[1], p2[1])
        terpotong = bool((y_min <= margin) or (y_max >= h - margin))
        return (
            {
                "valid_subjek": True,
                "terpotong": terpotong,
                "z_subjek_cm": z_ref,
                "tinggi_metode_a_cm": tinggi_cm,
                "tinggi_metode_b_cm": None,
                "bbox": None,
                "line": (p1, p2),
            },
            z_ref,
        )

    return (
        {
            "valid_objek": True,
            "z_objek_cm": z_ref,
            "panjang_objek_cm": tinggi_cm,
            "lebar_objek_cm": None,
            "tinggi_objek_cm": tinggi_cm,
            "bbox": None,
            "line": (p1, p2),
            "status": "ok",
        },
        z_ref,
    )


def _proses_subjek_frame(
    depth_cm: np.ndarray,
    pts3d: np.ndarray,
    bbox_subjek_aktif: tuple[int, int, int, int] | None,
    z_subjek_prev: float | None,
    intr: dict[str, Any],
    cfg: dict[str, Any],
    batasi_ke_roi: bool = False,
) -> tuple[dict[str, Any], tuple[int, int, int, int] | None, float | None]:
    """Menjalankan segmentasi, pembersihan lantai RANSAC, dan pengukuran tinggi subjek."""
    if bbox_subjek_aktif is None:
        return _info_subjek_kosong(), None, z_subjek_prev

    mask_subjek, bbox_s_baru, z_ref = segmentasi_subjek(
        depth_cm,
        bbox_subjek_aktif,
        cfg,
        z_prev=z_subjek_prev,
        batasi_ke_roi=batasi_ke_roi,
    )
    z_baru = z_ref if z_ref is not None else z_subjek_prev
    bbox_akhir = bbox_s_baru if bbox_s_baru is not None else bbox_subjek_aktif

    plane = estimasi_bidang_lantai(pts3d, bbox_akhir, cfg)
    tol_lantai = float(cfg["subject"]["floor_tol_cm"])
    if z_baru is not None and z_baru > 0.0 and intr.get("f") and intr.get("B"):
        delta_z = hitung_resolusi_kedalaman(float(z_baru), float(intr["f"]), float(intr["B"]))
        tol_lantai = max(tol_lantai, 0.5 * delta_z)

    mask_bersih = hapus_lantai_dari_mask(
        mask_subjek,
        pts3d,
        plane,
        tol_lantai,
        float(cfg["subject"]["floor_cut_frac"]),
    )
    info_s = ukur_tinggi_subjek(mask_bersih, z_ref, intr, plane, cfg)
    if info_s["valid_subjek"] and np.any(mask_bersih > 0):
        ys_m, xs_m = np.where(mask_bersih > 0)
        bbox_akhir = (
            int(xs_m.min()),
            int(ys_m.min()),
            int(xs_m.max() - xs_m.min() + 1),
            int(ys_m.max() - ys_m.min() + 1),
        )
    info_s["bbox"] = bbox_akhir
    return info_s, bbox_akhir, z_baru


def _proses_objek_frame(
    rk: np.ndarray,
    depth_cm: np.ndarray,
    pts3d: np.ndarray,
    bbox_objek: tuple[int, int, int, int] | None,
    intr: dict[str, Any],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Menjalankan segmentasi GrabCut dan pengukuran P/L/T pada ROI objek."""
    if bbox_objek is None:
        return _info_objek_kosong("belum_dipilih")
    mask_obj, z_obj = segmentasi_objek(rk, depth_cm, bbox_objek, cfg)
    info_o = ukur_dimensi_objek(mask_obj, depth_cm, pts3d, z_obj, intr)
    status_obj = "ok" if info_o["valid_objek"] else "mask_kosong"
    info_o["bbox"] = bbox_objek
    info_o["status"] = status_obj
    return info_o


def jalankan_pengukuran_video(
    cfg: dict[str, Any],
    subject_roi_cli: tuple[int, int, int, int] | None = None,
    object_roi_cli: tuple[int, int, int, int] | None = None,
    callback_anotasi: Callable[[int, np.ndarray, dict[str, Any], dict[str, Any]], np.ndarray] | None = None,
) -> dict[str, Any]:
    """
    Orkestrator utama Tahap 2-4 pada video stereo: rektifikasi, disparity,
    pemilihan kotak manual saat pause (mode GUI) atau dari CLI (--no-gui),
    tracking subjek & objek, penyimpanan video MP4 ber-HUD, CSV, dan summary.json.
    """
    siapkan_direktori_output(cfg)
    params_dir = Path(cfg["paths"]["params_dir"])
    out_dir = Path(cfg["paths"]["output_dir"])
    disp_out = out_dir / "disparity"
    meas_out = out_dir / "measurement"

    calib = muat_parameter_kalibrasi(params_dir / "stereo_calib.npz")
    rect = siapkan_rektifikasi(calib, cfg)
    info_vid = info_video_stereo(cfg)
    if tuple(info_vid["ukuran_frame"]) != tuple(rect["ukuran_gambar"]):
        raise ValueError(
            f"Resolusi video {info_vid['ukuran_frame']} tidak cocok dengan kalibrasi {rect['ukuran_gambar']}."
        )

    intr = {"f": rect["f"], "cx": rect["cx"], "cy": rect["cy"], "B": rect["B"]}
    matchers = buat_matcher_sgbm(cfg, rect["f"], rect["B"])

    proc = cfg["processing"]
    show_gui = bool(proc.get("show_gui", True))
    start_f = int(proc["start_frame"])
    end_f = proc["end_frame"]
    total_f = int(info_vid["jumlah_frame"])
    batas_akhir = total_f if end_f is None else min(total_f, int(end_f))
    init_cfg = int(cfg["subject"]["init_frame"])
    init_idx = max(start_f, init_cfg) if init_cfg < batas_akhir else start_f

    bbox_subjek_aktif: tuple[int, int, int, int] | None = None
    bbox_objek_awal: tuple[int, int, int, int] | None = None
    bbox_objek_aktif: tuple[int, int, int, int] | None = None
    tracker: cv2.Tracker | None = None
    template_obj: np.ndarray | None = None
    tracker_aktif = False
    pakai_roi_cli = (subject_roi_cli is not None) or (object_roi_cli is not None)

    if not show_gui or (subject_roi_cli is not None and object_roi_cli is not None):
        sampel_init = list(baca_pasangan_frame(cfg, start_frame=init_idx, end_frame=init_idx + 1, step=1))
        if not sampel_init:
            raise RuntimeError(f"Tidak dapat membaca frame inisialisasi #{init_idx} dari video.")
        _, fk_init, fkn_init = sampel_init[0]
        rk_init, _ = rektifikasi_pasangan(fk_init, fkn_init, rect)
        roi_info = inisialisasi_roi(rk_init, cfg, subject_roi_cli, object_roi_cli)
        bbox_subjek_aktif = tuple(roi_info["subject_roi"])
        bbox_objek_awal = tuple(roi_info["object_roi"])
        bbox_objek_aktif = bbox_objek_awal
        tracker, template_obj = buat_tracker_objek(rk_init, bbox_objek_awal, cfg["object"]["tracker"])
        tracker_aktif = True
    elif pakai_roi_cli:
        bbox_subjek_aktif = subject_roi_cli
        bbox_objek_awal = object_roi_cli
        bbox_objek_aktif = object_roi_cli

    z_subjek_prev: float | None = None
    z_objek_prev: float | None = None
    pelacak_garis_subjek: PelacakGaris | None = None
    pelacak_garis_objek: PelacakGaris | None = None
    garis_subjek_aktif: tuple[tuple[float, float], tuple[float, float]] | None = None
    garis_objek_aktif: tuple[tuple[float, float], tuple[float, float]] | None = None
    sampel_disp_disimpan = False
    sedang_rekam = True
    pause = False

    fps_out = float(info_vid["fps"]) / max(1, int(proc["step"]))
    writer = buat_penulis_video(str(meas_out / "annotated.mp4"), fps_out, rect["ukuran_gambar"])
    nama_jendela = "Pengukuran Stereo Video"
    rows: list[dict[str, Any]] = []

    if show_gui:
        print("Kontrol GUI: [Spasi] Pause/Lanjut | [S] Tarik Garis Subjek | [O] Tarik Garis Objek | [R] Toggle Rekam MP4 | [Q/Esc] Keluar")

    try:
        for idx, fk, fkn in baca_pasangan_frame(cfg):
            rk, rkn = rektifikasi_pasangan(fk, fkn, rect)
            gk = cv2.cvtColor(rk, cv2.COLOR_BGR2GRAY)
            gkn = cv2.cvtColor(rkn, cv2.COLOR_BGR2GRAY)

            disp = hitung_disparity(gk, gkn, matchers, cfg)
            depth_cm = disparity_ke_kedalaman(disp, rect["f"], rect["B"])
            pts3d = disparity_ke_titik_3d(disp, rect["Q"])

            if not sampel_disp_disimpan and np.any(np.isfinite(disp)):
                cv2.imwrite(str(disp_out / "disparity_color.png"), warna_disparity(disp))
                _simpan_peta_kedalaman_sampel(depth_cm, disp_out / "depth_map.png")
                sampel_disp_disimpan = True

            # Pengukuran Subjek (mode garis manual atau mode bbox CLI)
            if pelacak_garis_subjek is not None:
                ok_gs, p1_s, p2_s = pelacak_garis_subjek.perbarui(rk, depth_cm)
                garis_subjek_aktif = (p1_s, p2_s)
                if ok_gs:
                    info_s, z_subjek_prev = _ukur_garis_frame(
                        p1_s, p2_s, depth_cm, z_subjek_prev, intr, cfg, adalah_subjek=True
                    )
                else:
                    info_s = _info_subjek_kosong()
                    info_s["line"] = garis_subjek_aktif
            else:
                info_s, bbox_subjek_aktif, z_subjek_prev = _proses_subjek_frame(
                    depth_cm, pts3d, bbox_subjek_aktif, z_subjek_prev, intr, cfg
                )

            # Pengukuran Objek (mode garis manual atau mode bbox CLI)
            if pelacak_garis_objek is not None:
                ok_go, p1_o, p2_o = pelacak_garis_objek.perbarui(rk, depth_cm)
                garis_objek_aktif = (p1_o, p2_o)
                if ok_go:
                    info_o, z_objek_prev = _ukur_garis_frame(
                        p1_o, p2_o, depth_cm, z_objek_prev, intr, cfg, adalah_subjek=False
                    )
                else:
                    info_o = _info_objek_kosong("hilang")
                    info_o["line"] = garis_objek_aktif
            elif bbox_objek_aktif is None:
                info_o = _info_objek_kosong("belum_dipilih")
            elif tracker is None:
                tracker, template_obj = buat_tracker_objek(rk, bbox_objek_aktif, cfg["object"]["tracker"])
                tracker_aktif = True
                info_o = _proses_objek_frame(rk, depth_cm, pts3d, bbox_objek_aktif, intr, cfg)
            elif pakai_roi_cli and idx < init_idx:
                info_o = _info_objek_kosong("belum_mulai")
            else:
                if pakai_roi_cli and idx == init_idx and bbox_objek_awal is not None:
                    ok_track, bbox_track = True, bbox_objek_awal
                else:
                    ok_track, bbox_track = lacak_objek(tracker, rk, bbox_objek_aktif, template_obj, cfg)
                    if ok_track and bbox_track is not None and not tracker_aktif:
                        tracker, _ = buat_tracker_objek(rk, bbox_track, cfg["object"]["tracker"])
                        tracker_aktif = True

                if ok_track and bbox_track is not None:
                    bbox_objek_aktif = bbox_track
                    info_o = _proses_objek_frame(rk, depth_cm, pts3d, bbox_objek_aktif, intr, cfg)
                else:
                    tracker_aktif = False
                    info_o = _info_objek_kosong("hilang")

            # Interaksi GUI: Pause -> Tarik Garis Subjek/Objek -> Unpause
            if show_gui:
                frame_vis = (
                    callback_anotasi(idx, rk, info_s, info_o)
                    if callback_anotasi is not None
                    else gambar_anotasi(rk, disp, info_s, info_o, idx, sedang_pause=pause, sedang_rekam=sedang_rekam)
                )
                cv2.imshow(nama_jendela, cv2.resize(frame_vis, (1120, 630)))
                key = cv2.waitKey(1) & 0xFF
                aksi_awal: int | None = None

                if key == ord(" "):
                    pause = True
                elif key in (ord("s"), ord("S"), ord("o"), ord("O")):
                    pause = True
                    aksi_awal = key
                elif key in (ord("r"), ord("R")):
                    sedang_rekam = not sedang_rekam
                elif key in (ord("q"), ord("Q"), 27):
                    break

                while pause:
                    frame_pause = (
                        callback_anotasi(idx, rk, info_s, info_o)
                        if callback_anotasi is not None
                        else gambar_anotasi(rk, disp, info_s, info_o, idx, sedang_pause=True, sedang_rekam=sedang_rekam)
                    )
                    cv2.imshow(nama_jendela, cv2.resize(frame_pause, (1120, 630)))

                    if aksi_awal is not None:
                        k_pause = aksi_awal
                        aksi_awal = None
                    else:
                        k_pause = cv2.waitKey(30) & 0xFF

                    if k_pause == ord(" "):
                        pause = False
                    elif k_pause in (ord("s"), ord("S")):
                        garis_s = _pilih_garis_manual("Tarik Garis Subjek (Kaki -> Kepala)", rk, (255, 190, 0))
                        if garis_s is not None:
                            garis_subjek_aktif = garis_s
                            bbox_subjek_aktif = None
                            z_subjek_prev = None
                            info_s, z_subjek_prev = _ukur_garis_frame(
                                garis_s[0], garis_s[1], depth_cm, None, intr, cfg, adalah_subjek=True
                            )
                            pelacak_garis_subjek = PelacakGaris(
                                rk,
                                garis_s[0],
                                garis_s[1],
                                lebar_fraksi=0.26,
                                nama_tracker=cfg["object"]["tracker"],
                                depth_cm=depth_cm,
                                z_awal=z_subjek_prev,
                                depth_band_cm=float(cfg["subject"]["depth_band_cm"]),
                                adalah_subjek=True,
                            )
                            _simpan_session_roi(
                                out_dir, idx, bbox_subjek_aktif, bbox_objek_aktif, garis_subjek_aktif, garis_objek_aktif
                            )
                    elif k_pause in (ord("o"), ord("O")):
                        garis_o = _pilih_garis_manual("Tarik Garis Objek (Bawah -> Atas)", rk, (0, 240, 80))
                        if garis_o is not None:
                            garis_objek_aktif = garis_o
                            bbox_objek_aktif = None
                            z_objek_prev = None
                            info_o, z_objek_prev = _ukur_garis_frame(
                                garis_o[0], garis_o[1], depth_cm, None, intr, cfg, adalah_subjek=False
                            )
                            pelacak_garis_objek = PelacakGaris(
                                rk,
                                garis_o[0],
                                garis_o[1],
                                lebar_fraksi=0.60,
                                nama_tracker=cfg["object"]["tracker"],
                                depth_cm=depth_cm,
                                z_awal=z_objek_prev,
                                depth_band_cm=float(cfg["object"]["depth_band_cm"]),
                                adalah_subjek=False,
                            )
                            _simpan_session_roi(
                                out_dir, idx, bbox_subjek_aktif, bbox_objek_aktif, garis_subjek_aktif, garis_objek_aktif
                            )
                    elif k_pause in (ord("r"), ord("R")):
                        sedang_rekam = not sedang_rekam
                    elif k_pause in (ord("q"), ord("Q"), 27):
                        raise KeyboardInterrupt("Dihentikan oleh pengguna.")

            rows.append({
                "frame": idx,
                "valid_subjek": info_s["valid_subjek"],
                "terpotong": info_s["terpotong"],
                "z_subjek_cm": info_s["z_subjek_cm"],
                "tinggi_metode_a_cm": info_s["tinggi_metode_a_cm"],
                "tinggi_metode_b_cm": info_s["tinggi_metode_b_cm"],
                "valid_objek": info_o["valid_objek"],
                "z_objek_cm": info_o["z_objek_cm"],
                "panjang_objek_cm": info_o["panjang_objek_cm"],
                "lebar_objek_cm": info_o["lebar_objek_cm"],
                "tinggi_objek_cm": info_o["tinggi_objek_cm"],
                "status_objek": info_o.get("status", ""),
            })

            frame_anot = (
                callback_anotasi(idx, rk, info_s, info_o)
                if callback_anotasi is not None
                else gambar_anotasi(rk, disp, info_s, info_o, idx, sedang_pause=False, sedang_rekam=sedang_rekam)
            )
            if sedang_rekam:
                writer.write(frame_anot)
    except KeyboardInterrupt:
        pass
    finally:
        writer.release()
        if show_gui:
            cv2.destroyAllWindows()

    _tulis_csv_frame(meas_out / "per_frame.csv", rows)
    ringkasan = agregasi_hasil(rows, cfg, intr=intr)
    (meas_out / "summary.json").write_text(json.dumps(ringkasan, indent=2), encoding="utf-8")
    return ringkasan
