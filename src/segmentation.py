"""
Modul segmentasi dan pelacakan subjek serta objek yang dipegang:
- Inisialisasi ROI semi-otomatis (HOG people detector + selectROI / CLI)
- Segmentasi subjek berbasis pita kedalaman + morfologi + pengisian lubang
- Estimasi bidang lantai 3D menggunakan RANSAC murni NumPy
- Pelacakan objek (TrackerMIL/CSRT/KCF + fallback matchTemplate)
- Segmentasi objek berbasis prior kedalaman + GrabCut + filter kulit YCrCb
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def _klip_bbox(bbox: tuple[int, int, int, int], lebar_img: int, tinggi_img: int) -> tuple[int, int, int, int]:
    """Memastikan koordinat bounding box (x, y, w, h) berada di dalam ukuran gambar."""
    x, y, w, h = [int(round(v)) for v in bbox]
    x1 = max(0, min(x, lebar_img - 1))
    y1 = max(0, min(y, tinggi_img - 1))
    x2 = max(x1 + 1, min(x + w, lebar_img))
    y2 = max(y1 + 1, min(y + h, tinggi_img))
    return (x1, y1, x2 - x1, y2 - y1)


def _perluas_bbox(
    bbox: tuple[int, int, int, int],
    fraksi: float,
    lebar_img: int,
    tinggi_img: int,
) -> tuple[int, int, int, int]:
    """Memperluas bounding box ke segala sisi sebesar fraksi dari ukuran kotak."""
    x, y, w, h = bbox
    dx = int(round(w * fraksi))
    dy = int(round(h * fraksi))
    return _klip_bbox((x - dx, y - dy, w + 2 * dx, h + 2 * dy), lebar_img, tinggi_img)


def _deteksi_kandidat_hog(frame_kiri: np.ndarray) -> tuple[int, int, int, int] | None:
    """Menjalankan HOG people detector pada skala 0.5x lalu menskalakan kotak kembali."""
    h, w = frame_kiri.shape[:2]
    frame_kecil = cv2.resize(frame_kiri, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    rects, _ = hog.detectMultiScale(frame_kecil, winStride=(8, 8), padding=(8, 8), scale=1.05)
    if len(rects) == 0:
        return None

    # Pilih kandidat terbesar yang paling dekat dengan pusat horizontal
    kandidat = max(rects, key=lambda r: int(r[2]) * int(r[3]))
    rx, ry, rw, rh = [int(v) * 2 for v in kandidat]
    return _klip_bbox((rx, ry, rw, rh), w, h)


def inisialisasi_roi(
    frame_kiri: np.ndarray,
    cfg: dict[str, Any],
    subject_roi_cli: tuple[int, int, int, int] | None = None,
    object_roi_cli: tuple[int, int, int, int] | None = None,
) -> dict[str, Any]:
    """
    Menentukan ROI awal subjek dan objek dari argumen CLI atau antarmuka GUI
    (HOG people detector + konfirmasi / selectROI), lalu menyimpannya ke session_roi.json.
    """
    h, w = frame_kiri.shape[:2]
    show_gui = bool(cfg["processing"].get("show_gui", True))
    init_frame = int(cfg["subject"]["init_frame"])

    if subject_roi_cli is None or object_roi_cli is None:
        if not show_gui:
            raise ValueError(
                "Mode non-GUI aktif tetapi --subject-roi atau --object-roi belum diberikan. "
                "Berikan kedua argumen CLI tersebut agar pengukuran dapat berjalan tanpa GUI."
            )

    if subject_roi_cli is not None:
        subj_roi = _klip_bbox(subject_roi_cli, w, h)
    else:
        kandidat = _deteksi_kandidat_hog(frame_kiri)
        subj_roi = None
        if kandidat is not None:
            pratinjau = frame_kiri.copy()
            kx, ky, kw, kh = kandidat
            cv2.rectangle(pratinjau, (kx, ky), (kx + kw, ky + kh), (255, 180, 0), 2)
            cv2.putText(
                pratinjau,
                "Kandidat Subjek HOG: [Enter] Terima | [R] Pilih Ulang Manual",
                (16, 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
            )
            cv2.imshow("Konfirmasi ROI Subjek", pratinjau)
            tombol = cv2.waitKey(0) & 0xFF
            cv2.destroyWindow("Konfirmasi ROI Subjek")
            if tombol in (13, 10, ord(" ")):
                subj_roi = kandidat

        if subj_roi is None:
            roi_pilihan = cv2.selectROI("Pilih ROI Subjek (Tarik Kotak lalu Enter)", frame_kiri, fromCenter=False)
            cv2.destroyWindow("Pilih ROI Subjek (Tarik Kotak lalu Enter)")
            if roi_pilihan[2] <= 0 or roi_pilihan[3] <= 0:
                raise ValueError("ROI subjek tidak valid / dibatalkan pengguna.")
            subj_roi = _klip_bbox(roi_pilihan, w, h)

    if object_roi_cli is not None:
        obj_roi = _klip_bbox(object_roi_cli, w, h)
    else:
        roi_obj = cv2.selectROI("Pilih ROI Objek yang Dipegang (Enter)", frame_kiri, fromCenter=False)
        cv2.destroyWindow("Pilih ROI Objek (Enter)" if False else "Pilih ROI Objek yang Dipegang (Enter)")
        if roi_obj[2] <= 0 or roi_obj[3] <= 0:
            raise ValueError("ROI objek tidak valid / dibatalkan pengguna.")
        obj_roi = _klip_bbox(roi_obj, w, h)

    hasil = {
        "init_frame": init_frame,
        "subject_roi": [int(v) for v in subj_roi],
        "object_roi": [int(v) for v in obj_roi],
    }
    path_roi = Path(cfg["paths"]["output_dir"]) / "session_roi.json"
    path_roi.parent.mkdir(parents=True, exist_ok=True)
    path_roi.write_text(json.dumps(hasil, indent=2), encoding="utf-8")
    return hasil


def _isi_lubang_mask(mask_bin: np.ndarray) -> np.ndarray:
    """Mengisi lubang internal pada mask biner menggunakan floodFill dari tepi."""
    h, w = mask_bin.shape
    padded = np.zeros((h + 2, w + 2), dtype=np.uint8)
    padded[1 : h + 1, 1 : w + 1] = mask_bin
    ff = padded.copy()
    mask_ff = np.zeros((h + 4, w + 4), dtype=np.uint8)
    cv2.floodFill(ff, mask_ff, (0, 0), 255)
    lubang = cv2.bitwise_not(ff)[1 : h + 1, 1 : w + 1]
    return cv2.bitwise_or(mask_bin, lubang)


def segmentasi_subjek(
    depth_cm: np.ndarray,
    bbox_prev: tuple[int, int, int, int],
    cfg: dict[str, Any],
    z_prev: float | None = None,
    batasi_ke_roi: bool = False,
) -> tuple[np.ndarray, tuple[int, int, int, int] | None, float | None]:
    """
    Mensegmentasi subjek berdasarkan kedalaman referensi area torso, operasi
    morfologi, pengisian lubang, dan pemilihan komponen terhubung terbesar.
    Jika batasi_ke_roi=True, pencarian dibatasi ketat pada kotak yang digambar user.
    """
    h, w = depth_cm.shape[:2]
    s_cfg = cfg["subject"]
    bx, by, bw, bh = _klip_bbox(bbox_prev, w, h)
    band = float(s_cfg["depth_band_cm"])

    tx1 = bx + int(s_cfg["torso_x"][0] * bw)
    tx2 = bx + int(s_cfg["torso_x"][1] * bw)
    ty1 = by + int(s_cfg["torso_y"][0] * bh)
    ty2 = by + int(s_cfg["torso_y"][1] * bh)
    tx2 = max(tx1 + 1, tx2)
    ty2 = max(ty1 + 1, ty2)

    torso_d = depth_cm[ty1:ty2, tx1:tx2]
    valid_torso = torso_d[np.isfinite(torso_d) & (torso_d > 0.0)]
    if z_prev is not None:
        dekat_prev = valid_torso[np.abs(valid_torso - float(z_prev)) <= band]
        if dekat_prev.size >= 50:
            z_ref = float(np.median(dekat_prev))
        else:
            bbox_d = depth_cm[by : by + bh, bx : bx + bw]
            valid_bbox = bbox_d[np.isfinite(bbox_d) & (bbox_d > 0.0)]
            dekat_bbox = valid_bbox[np.abs(valid_bbox - float(z_prev)) <= band]
            z_ref = float(np.median(dekat_bbox)) if dekat_bbox.size >= 50 else float(z_prev)
    elif valid_torso.size >= 50:
        z_ref = float(np.median(valid_torso))
    else:
        bbox_d = depth_cm[by : by + bh, bx : bx + bw]
        valid_bbox = bbox_d[np.isfinite(bbox_d) & (bbox_d > 0.0)]
        if valid_bbox.size == 0:
            return np.zeros((h, w), dtype=np.uint8), None, None
        z_ref = float(np.median(valid_bbox))

    if batasi_ke_roi:
        sx, sy, sw, sh = bx, by, bw, bh
    else:
        # Perluas horizontal sesuai search_expand, namun batasi ekspansi vertikal agar tidak melebar ke lantai
        dx = int(round(bw * float(s_cfg["search_expand"])))
        dy_atas = int(round(bh * 0.05))
        dy_bawah = int(round(bh * 0.03))
        sx, sy, sw, sh = _klip_bbox((bx - dx, by - dy_atas, bw + 2 * dx, bh + dy_atas + dy_bawah), w, h)

    crop_d = depth_cm[sy : sy + sh, sx : sx + sw]
    mask_crop = np.where(
        np.isfinite(crop_d) & (np.abs(crop_d - z_ref) <= band),
        np.uint8(255),
        np.uint8(0),
    )

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(s_cfg["morph_open"]), int(s_cfg["morph_open"])))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(s_cfg["morph_close"]), int(s_cfg["morph_close"])))
    mask_crop = cv2.morphologyEx(mask_crop, cv2.MORPH_OPEN, k_open)
    mask_crop = cv2.morphologyEx(mask_crop, cv2.MORPH_CLOSE, k_close)
    mask_crop = _isi_lubang_mask(mask_crop)

    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(mask_crop, connectivity=8)
    mask_penuh = np.zeros((h, w), dtype=np.uint8)
    if n_lbl <= 1:
        return mask_penuh, None, z_ref

    # Koordinat torso relatif terhadap kotak pencarian
    r_tx1 = max(0, tx1 - sx)
    r_tx2 = min(sw, tx2 - sx)
    r_ty1 = max(0, ty1 - sy)
    r_ty2 = min(sh, ty2 - sy)
    label_torso = set(np.unique(labels[r_ty1:r_ty2, r_tx1:r_tx2]).tolist()) - {0}

    min_area = int(s_cfg["min_area_px"])
    kandidat_lbl = [
        lbl for lbl in range(1, n_lbl)
        if stats[lbl, cv2.CC_STAT_AREA] >= min_area and (not label_torso or lbl in label_torso)
    ]
    if not kandidat_lbl:
        return mask_penuh, None, z_ref

    terbaik = max(kandidat_lbl, key=lambda l: int(stats[l, cv2.CC_STAT_AREA]))
    mask_penuh[sy : sy + sh, sx : sx + sw][labels == terbaik] = 255
    bbox_baru = (
        sx + int(stats[terbaik, cv2.CC_STAT_LEFT]),
        sy + int(stats[terbaik, cv2.CC_STAT_TOP]),
        int(stats[terbaik, cv2.CC_STAT_WIDTH]),
        int(stats[terbaik, cv2.CC_STAT_HEIGHT]),
    )
    return mask_penuh, bbox_baru, z_ref


def estimasi_bidang_lantai(
    points3d: np.ndarray,
    bbox_subjek: tuple[int, int, int, int] | None,
    cfg: dict[str, Any],
) -> np.ndarray | None:
    """
    Mengestimasi persamaan bidang lantai ax + by + cz + d = 0 menggunakan RANSAC
    murni NumPy dari titik 3D di bagian bawah gambar di luar bbox subjek.
    """
    h, w = points3d.shape[:2]
    s_cfg = cfg["subject"]
    y_mulai = int(round((1.0 - float(s_cfg["floor_bottom_frac"])) * h))

    mask_lantai = np.zeros((h, w), dtype=bool)
    mask_lantai[y_mulai:, :] = True
    if bbox_subjek is not None:
        bx, by, bw, bh = _klip_bbox(bbox_subjek, w, h)
        mask_lantai[by : by + bh, bx : bx + bw] = False

    valid_3d = mask_lantai & np.all(np.isfinite(points3d), axis=2) & (points3d[:, :, 2] > 0.0)
    pts = points3d[valid_3d]
    if len(pts) < 200:
        return None

    # Subsample agar iterasi RANSAC cepat namun representatif
    rng = np.random.default_rng(12345)
    if len(pts) > 4000:
        pts = pts[rng.choice(len(pts), size=4000, replace=False)]

    n_iter = int(s_cfg["floor_ransac_iter"])
    tol = float(s_cfg["floor_tol_cm"])
    min_inliers = int(s_cfg["floor_min_inliers"])

    best_inliers = 0
    best_plane: np.ndarray | None = None
    n_pts = len(pts)

    for _ in range(n_iter):
        idx3 = rng.choice(n_pts, size=3, replace=False)
        p0, p1, p2 = pts[idx3[0]], pts[idx3[1]], pts[idx3[2]]
        normal = np.cross(p1 - p0, p2 - p0)
        norm_len = float(np.linalg.norm(normal))
        if norm_len < 1e-6:
            continue
        normal = normal / norm_len
        # Normal bidang lantai harus dominan searah sumbu vertikal kamera (Y)
        if abs(float(normal[1])) < 0.5:
            continue

        d = -float(np.dot(normal, p0))
        jarak = np.abs(pts @ normal + d)
        inliers = int(np.sum(jarak <= tol))
        if inliers > best_inliers:
            best_inliers = inliers
            best_plane = np.array([normal[0], normal[1], normal[2], d], dtype=np.float64)

    if best_plane is None or best_inliers < min_inliers:
        return None

    # Refit least-squares memakai SVD pada semua inlier terbaik
    jarak_akhir = np.abs(pts @ best_plane[:3] + best_plane[3])
    inlier_pts = pts[jarak_akhir <= tol]
    if len(inlier_pts) >= 3:
        pusat = np.mean(inlier_pts, axis=0)
        _, _, vt = np.linalg.svd(inlier_pts - pusat, full_matrices=False)
        n_halus = vt[-1]
        n_halus = n_halus / max(1e-9, float(np.linalg.norm(n_halus)))
        d_halus = -float(np.dot(n_halus, pusat))
        if abs(float(n_halus[1])) >= 0.5:
            best_plane = np.array([n_halus[0], n_halus[1], n_halus[2], d_halus], dtype=np.float64)

    return best_plane


def hapus_lantai_dari_mask(
    mask_subjek: np.ndarray,
    points3d: np.ndarray,
    plane: np.ndarray | None,
    floor_tol_cm: float,
    floor_cut_frac: float = 0.15,
) -> np.ndarray:
    """
    Menghapus piksel lantai pada fraksi terbawah bounding box mask subjek agar
    ujung kaki tidak menyatu dengan lantai.
    """
    if plane is None or not np.any(mask_subjek > 0):
        return mask_subjek

    ys = np.where(np.any(mask_subjek > 0, axis=1))[0]
    y_atas, y_bawah = int(ys[0]), int(ys[-1])
    tinggi_mask = y_bawah - y_atas + 1
    y_mulai_potong = max(y_atas, y_bawah - int(round(floor_cut_frac * tinggi_mask)))

    hasil = mask_subjek.copy()
    sub_mask = hasil[y_mulai_potong : y_bawah + 1, :] > 0
    sub_pts = points3d[y_mulai_potong : y_bawah + 1, :]
    valid_pts = sub_mask & np.all(np.isfinite(sub_pts), axis=2)

    if np.any(valid_pts):
        pts_uji = sub_pts[valid_pts]
        jarak = np.abs(pts_uji @ plane[:3] + plane[3])
        dekat_lantai = jarak <= float(floor_tol_cm)
        sub_out = hasil[y_mulai_potong : y_bawah + 1, :]
        vy, vx = np.where(valid_pts)
        sub_out[vy[dekat_lantai], vx[dekat_lantai]] = 0

    return hasil


def buat_tracker_objek(
    frame: np.ndarray,
    bbox_objek: tuple[int, int, int, int],
    nama_tracker: str,
) -> tuple[cv2.Tracker, np.ndarray]:
    """
    Menginisialisasi tracker objek (TrackerMIL default core, atau CSRT/KCF opsional
    dengan fallback ke MIL) serta menyimpan template awal untuk fallback matchTemplate.
    """
    h, w = frame.shape[:2]
    bx, by, bw, bh = _klip_bbox(bbox_objek, w, h)
    nama = str(nama_tracker).upper()

    tracker = None
    if nama == "CSRT" and hasattr(cv2, "TrackerCSRT_create"):
        tracker = cv2.TrackerCSRT_create()
    elif nama == "KCF" and hasattr(cv2, "TrackerKCF_create"):
        tracker = cv2.TrackerKCF_create()
    elif nama != "MIL":
        logger.warning("Tracker '%s' tidak tersedia, menggunakan TrackerMIL.", nama)

    if tracker is None:
        tracker = cv2.TrackerMIL_create()

    tracker.init(frame, (bx, by, bw, bh))
    template = frame[by : by + bh, bx : bx + bw].copy()
    return tracker, template


def lacak_objek(
    tracker: cv2.Tracker,
    frame: np.ndarray,
    bbox_prev: tuple[int, int, int, int] | None,
    template: np.ndarray | None,
    cfg: dict[str, Any] | None = None,
) -> tuple[bool, tuple[int, int, int, int] | None]:
    """
    Memperbarui posisi objek dengan tracker; jika gagal, mencoba fallback
    cv2.matchTemplate di area sekitar posisi terakhir.
    """
    h, w = frame.shape[:2]
    ok, bbox = tracker.update(frame)
    if ok:
        bx, by, bw, bh = [int(round(v)) for v in bbox]
        if bw > 4 and bh > 4 and 0 <= bx < w and 0 <= by < h:
            return True, _klip_bbox((bx, by, bw, bh), w, h)

    if bbox_prev is None or template is None or template.size == 0:
        return False, None

    margin = 50
    min_score = 0.65
    if cfg is not None and "object" in cfg:
        margin = int(cfg["object"].get("template_search_margin_px", 50))
        min_score = float(cfg["object"].get("template_min_score", 0.65))

    px, py, pw, ph = _klip_bbox(bbox_prev, w, h)
    sx1 = max(0, px - margin)
    sy1 = max(0, py - margin)
    sx2 = min(w, px + pw + margin)
    sy2 = min(h, py + ph + margin)
    area_cari = frame[sy1:sy2, sx1:sx2]
    th, tw = template.shape[:2]

    if area_cari.shape[0] < th or area_cari.shape[1] < tw:
        return False, None

    res = cv2.matchTemplate(area_cari, template, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    if float(max_val) >= min_score:
        nx, ny = sx1 + int(max_loc[0]), sy1 + int(max_loc[1])
        return True, _klip_bbox((nx, ny, tw, th), w, h)

    return False, None


def segmentasi_objek(
    frame: np.ndarray,
    depth_cm: np.ndarray,
    bbox_objek: tuple[int, int, int, int],
    cfg: dict[str, Any],
) -> tuple[np.ndarray, float | None]:
    """
    Mensegmentasi objek yang dipegang di dalam ROI menggunakan prior kedalaman,
    GrabCut berbasis mask, filter warna kulit YCrCb opsional, dan komponen terbesar.
    """
    h, w = frame.shape[:2]
    o_cfg = cfg["object"]
    mask_penuh = np.zeros((h, w), dtype=np.uint8)

    rx, ry, rw, rh = _perluas_bbox(bbox_objek, float(o_cfg["roi_expand"]), w, h)
    if rw < 6 or rh < 6:
        return mask_penuh, None

    roi_bgr = frame[ry : ry + rh, rx : rx + rw]
    roi_d = depth_cm[ry : ry + rh, rx : rx + rw]

    # Ambil kedalaman acuan di 50% area tengah ROI
    cy1, cy2 = max(0, int(0.25 * rh)), min(rh, int(0.75 * rh))
    cx1, cx2 = max(0, int(0.25 * rw)), min(rw, int(0.75 * rw))
    tengah_d = roi_d[cy1:cy2, cx1:cx2]
    valid_tengah = tengah_d[np.isfinite(tengah_d) & (tengah_d > 0.0)]
    if valid_tengah.size >= 15:
        z_obj = float(np.median(valid_tengah))
    else:
        valid_roi = roi_d[np.isfinite(roi_d) & (roi_d > 0.0)]
        if valid_roi.size == 0:
            return mask_penuh, None
        z_obj = float(np.median(valid_roi))

    band = float(o_cfg["depth_band_cm"])
    valid_d = np.isfinite(roi_d) & (roi_d > 0.0)
    dekat_obj = valid_d & (np.abs(roi_d - z_obj) <= band)
    jauh_obj = valid_d & (np.abs(roi_d - z_obj) > 2.0 * band)

    gc_mask = np.full((rh, rw), cv2.GC_PR_BGD, dtype=np.uint8)
    gc_mask[dekat_obj] = cv2.GC_PR_FGD
    gc_mask[jauh_obj] = cv2.GC_BGD
    gc_mask[0, :] = cv2.GC_BGD
    gc_mask[-1, :] = cv2.GC_BGD
    gc_mask[:, 0] = cv2.GC_BGD
    gc_mask[:, -1] = cv2.GC_BGD

    iy1, iy2 = int(0.40 * rh), max(int(0.40 * rh) + 1, int(0.60 * rh))
    ix1, ix2 = int(0.40 * rw), max(int(0.40 * rw) + 1, int(0.60 * rw))
    gc_mask[iy1:iy2, ix1:ix2][dekat_obj[iy1:iy2, ix1:ix2]] = cv2.GC_FGD

    ada_fg = np.any((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD))
    ada_bg = np.any((gc_mask == cv2.GC_BGD) | (gc_mask == cv2.GC_PR_BGD))

    if ada_fg and ada_bg:
        try:
            bgd_model = np.zeros((1, 65), dtype=np.float64)
            fgd_model = np.zeros((1, 65), dtype=np.float64)
            cv2.grabCut(
                roi_bgr,
                gc_mask,
                None,
                bgd_model,
                fgd_model,
                int(o_cfg["grabcut_iter"]),
                cv2.GC_INIT_WITH_MASK,
            )
            mask_crop = np.where(
                (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD),
                np.uint8(255),
                np.uint8(0),
            )
        except cv2.error:
            mask_crop = np.where(dekat_obj, np.uint8(255), np.uint8(0))
    else:
        mask_crop = np.where(dekat_obj, np.uint8(255), np.uint8(0))

    if bool(o_cfg.get("exclude_skin", True)):
        ycrcb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2YCrCb)
        cr_min, cr_max = [int(v) for v in o_cfg["skin_cr"]]
        cb_min, cb_max = [int(v) for v in o_cfg["skin_cb"]]
        kulit = (
            (ycrcb[:, :, 1] >= cr_min)
            & (ycrcb[:, :, 1] <= cr_max)
            & (ycrcb[:, :, 2] >= cb_min)
            & (ycrcb[:, :, 2] <= cb_max)
        )
        mask_crop[kulit] = 0

    k_bersih = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    mask_crop = cv2.morphologyEx(mask_crop, cv2.MORPH_OPEN, k_bersih)
    mask_crop = cv2.morphologyEx(mask_crop, cv2.MORPH_CLOSE, k_bersih)

    min_area = int(o_cfg["min_area_px"])
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(mask_crop, connectivity=8)
    if n_lbl > 1:
        terbaik = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
        if int(stats[terbaik, cv2.CC_STAT_AREA]) >= min_area:
            mask_penuh[ry : ry + rh, rx : rx + rw][labels == terbaik] = 255
            return mask_penuh, z_obj

    # Fallback 1: GrabCut berbasis kotak (warna) jika prior kedalaman terlalu jarang
    try:
        bx, by, bw, bh = _klip_bbox(bbox_objek, w, h)
        rect_rel = (
            max(1, bx - rx),
            max(1, by - ry),
            max(4, min(rw - 2, bw)),
            max(4, min(rh - 2, bh)),
        )
        if rect_rel[0] + rect_rel[2] < rw and rect_rel[1] + rect_rel[3] < rh:
            gc_rect_mask = np.zeros((rh, rw), dtype=np.uint8)
            bgd_m = np.zeros((1, 65), dtype=np.float64)
            fgd_m = np.zeros((1, 65), dtype=np.float64)
            cv2.grabCut(roi_bgr, gc_rect_mask, rect_rel, bgd_m, fgd_m, int(o_cfg["grabcut_iter"]), cv2.GC_INIT_WITH_RECT)
            mask_fb = np.where((gc_rect_mask == cv2.GC_FGD) | (gc_rect_mask == cv2.GC_PR_FGD), np.uint8(255), np.uint8(0))
            if bool(o_cfg.get("exclude_skin", True)):
                mask_fb[kulit] = 0
            mask_fb = cv2.morphologyEx(mask_fb, cv2.MORPH_OPEN, k_bersih)
            n_fb, lbl_fb, st_fb, _ = cv2.connectedComponentsWithStats(mask_fb, connectivity=8)
            if n_fb > 1:
                idx_fb = int(np.argmax(st_fb[1:, cv2.CC_STAT_AREA])) + 1
                if int(st_fb[idx_fb, cv2.CC_STAT_AREA]) >= min_area:
                    mask_penuh[ry : ry + rh, rx : rx + rw][lbl_fb == idx_fb] = 255
                    return mask_penuh, z_obj
    except cv2.error:
        pass

    # Fallback 2: gunakan isi kotak ROI pengguna (dikurangi piksel kulit) bila luas memadai
    bx, by, bw, bh = _klip_bbox(bbox_objek, w, h)
    mask_roi_langsung = np.zeros((rh, rw), dtype=np.uint8)
    mask_roi_langsung[max(0, by - ry) : min(rh, by - ry + bh), max(0, bx - rx) : min(rw, bx - rx + bw)] = 255
    if bool(o_cfg.get("exclude_skin", True)):
        mask_roi_langsung[kulit] = 0
    if int(np.sum(mask_roi_langsung > 0)) >= min_area:
        mask_penuh[ry : ry + rh, rx : rx + rw] = mask_roi_langsung
    return mask_penuh, z_obj


class PelacakGaris:
    """
    Pelacak garis pengukuran (dua titik ujung p1-p2) yang menggabungkan:
    1. TrackerCSRT (adaptif skala saat mendekat/menjauh, fallback TrackerMIL),
    2. Forward-Backward Lucas-Kanade Optical Flow yang disaring dengan kedalaman
       foreground (membuang fitur latar belakang statis), dan
    3. Penyempurnaan batas atas-bawah berbasis koridor kedalaman (khusus subjek)
       agar ujung garis tetap mengunci kepala & kaki saat subjek bergerak mendekat.
    """

    def __init__(
        self,
        frame_bgr: np.ndarray,
        p1: tuple[float, float],
        p2: tuple[float, float],
        lebar_fraksi: float = 0.35,
        nama_tracker: str = "CSRT",
        depth_cm: np.ndarray | None = None,
        z_awal: float | None = None,
        depth_band_cm: float = 40.0,
        adalah_subjek: bool = True,
    ) -> None:
        # Pastikan p1 adalah ujung atas (y lebih kecil) dan p2 ujung bawah (y lebih besar)
        if p1[1] <= p2[1]:
            self.p1 = np.array([float(p1[0]), float(p1[1])], dtype=np.float64)
            self.p2 = np.array([float(p2[0]), float(p2[1])], dtype=np.float64)
        else:
            self.p1 = np.array([float(p2[0]), float(p2[1])], dtype=np.float64)
            self.p2 = np.array([float(p1[0]), float(p1[1])], dtype=np.float64)

        self.lebar_fraksi = float(lebar_fraksi)
        self.adalah_subjek = bool(adalah_subjek)
        self.depth_band_cm = float(depth_band_cm)
        self.z_ref: float | None = float(z_awal) if z_awal is not None else None
        self.nama_tracker = "CSRT" if hasattr(cv2, "TrackerCSRT_create") else nama_tracker

        self.gray_prev = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        self.h_img, self.w_img = self.gray_prev.shape[:2]
        self.pts: np.ndarray | None = None
        self.tracker_utama: cv2.Tracker | None = None
        self.bbox_awal_tracker: tuple[int, int, int, int] = self._hitung_bbox_tracker()
        self.bbox_prev_tracker: tuple[int, int, int, int] = self.bbox_awal_tracker

        # Simpan rasio relatif ujung garis terhadap kotak tracker (untuk subjek)
        bx, by, bw, bh = self.bbox_awal_tracker
        self.offset_atas_rel = (self.p1[1] - by) / max(1.0, float(bh))
        self.offset_bawah_rel = (self.p2[1] - (by + bh)) / max(1.0, float(bh))

        self._inisialisasi_tracker_dan_fitur(frame_bgr, depth_cm)

    def _hitung_bbox_tracker(self) -> tuple[int, int, int, int]:
        """
        Menghitung kotak jangkar tracker:
        - Subjek: area torso (20%–62% panjang garis) agar bebas dari lantai & latar.
        - Objek : tepat membungkus tinggi penuh garis objek agar skala CSRT mengikuti objek.
        """
        panjang = max(20.0, float(np.linalg.norm(self.p2 - self.p1)))
        cx = 0.5 * (self.p1[0] + self.p2[0])
        if self.adalah_subjek:
            y_atas = self.p1[1] + 0.18 * (self.p2[1] - self.p1[1])
            y_bawah = self.p1[1] + 0.62 * (self.p2[1] - self.p1[1])
            lebar = max(36, int(round(panjang * 0.26)))
            tinggi = max(36, int(round(y_bawah - y_atas)))
            x = int(round(cx - lebar / 2.0))
            y = int(round(y_atas))
        else:
            lebar = max(24, int(round(panjang * max(0.55, self.lebar_fraksi))))
            tinggi = max(24, int(round(self.p2[1] - self.p1[1])))
            x = int(round(cx - lebar / 2.0))
            y = int(round(self.p1[1]))
        return _klip_bbox((x, y, lebar, tinggi), self.w_img, self.h_img)

    def _inisialisasi_tracker_dan_fitur(
        self,
        frame_bgr: np.ndarray,
        depth_cm: np.ndarray | None = None,
    ) -> None:
        """Menginisialisasi TrackerCSRT (adaptif skala) dan fitur LK khusus foreground."""
        bx, by, bw, bh = self._hitung_bbox_tracker()
        self.bbox_prev_tracker = (bx, by, bw, bh)

        try:
            self.tracker_utama, _ = buat_tracker_objek(frame_bgr, (bx, by, bw, bh), self.nama_tracker)
        except cv2.error:
            self.tracker_utama = None

        self._segarkan_fitur_lk(depth_cm, (bx, by, bw, bh))

    def _segarkan_fitur_lk(
        self,
        depth_cm: np.ndarray | None,
        bbox: tuple[int, int, int, int],
    ) -> None:
        """Mendeteksi fitur corner hanya pada piksel foreground (tersaring kedalaman)."""
        bx, by, bw, bh = _klip_bbox(bbox, self.w_img, self.h_img)
        mask = np.zeros((self.h_img, self.w_img), dtype=np.uint8)
        if depth_cm is not None and self.z_ref is not None:
            crop_d = depth_cm[by : by + bh, bx : bx + bw]
            fg = np.isfinite(crop_d) & (np.abs(crop_d - self.z_ref) <= self.depth_band_cm * 1.5)
            if int(np.sum(fg)) >= 30:
                mask[by : by + bh, bx : bx + bw][fg] = 255
            else:
                mask[by : by + bh, bx : bx + bw] = 255
        else:
            mask[by : by + bh, bx : bx + bw] = 255

        fitur = cv2.goodFeaturesToTrack(
            self.gray_prev,
            maxCorners=60,
            qualityLevel=0.02,
            minDistance=4,
            mask=mask,
            blockSize=5,
        )
        self.pts = fitur.astype(np.float32) if fitur is not None and len(fitur) >= 4 else None

    def _haluskan_ujung_subjek_kedalaman(
        self,
        depth_cm: np.ndarray,
        bbox_torso: tuple[int, int, int, int],
        y_top_pred: float,
        y_bot_pred: float,
    ) -> tuple[float, float]:
        """
        Menyempurnakan posisi y kepala & kaki subjek memakai komponen foreground
        kedalaman di dalam koridor vertikal sempit di sekitar garis torso.
        """
        tx, ty, tw, th = _klip_bbox(bbox_torso, self.w_img, self.h_img)
        if self.z_ref is None or self.z_ref <= 0.0:
            return y_top_pred, y_bot_pred

        # Lebar koridor sempit agar tidak mengenai orang lain di samping
        x1 = max(0, tx)
        x2 = min(self.w_img, tx + tw)
        y1 = max(0, int(round(y_top_pred - 0.15 * th)))
        y2 = min(self.h_img, int(round(y_bot_pred + 0.10 * th)))
        if x2 <= x1 + 4 or y2 <= y1 + 10:
            return y_top_pred, y_bot_pred

        band = max(self.depth_band_cm, 0.08 * self.z_ref)
        crop_d = depth_cm[y1:y2, x1:x2]
        mask = np.where(np.isfinite(crop_d) & (np.abs(crop_d - self.z_ref) <= band), np.uint8(255), np.uint8(0))
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 11))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)

        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if n_lbl <= 1:
            return y_top_pred, y_bot_pred

        # Pilih komponen terbesar yang beririsan dengan region torso
        r_ty1 = max(0, ty - y1)
        r_ty2 = min(y2 - y1, ty + th - y1)
        lbl_torso = set(np.unique(labels[r_ty1:r_ty2, :]).tolist()) - {0}
        if not lbl_torso:
            return y_top_pred, y_bot_pred

        terbaik = max(lbl_torso, key=lambda l: int(stats[l, cv2.CC_STAT_AREA]))
        comp = labels == terbaik
        baris_ada = np.where(np.sum(comp, axis=1) >= max(4, int(0.12 * (x2 - x1))))[0]
        if len(baris_ada) < 10:
            return y_top_pred, y_bot_pred

        y_top_d = float(y1 + int(baris_ada[0]))
        y_bot_d = float(y1 + int(baris_ada[-1]))

        # Batasi pergeseran maksimum per frame agar halus dan tidak melompat ke lantai
        maks_geser = max(12.0, 0.08 * th)
        y_top_target = float(np.clip(y_top_d, y_top_pred - maks_geser, y_top_pred + maks_geser))
        y_bot_target = float(np.clip(y_bot_d, y_bot_pred - maks_geser, y_bot_pred + maks_geser))
        y_top_out = 0.35 * y_top_target + 0.65 * y_top_pred
        y_bot_out = 0.35 * y_bot_target + 0.65 * y_bot_pred
        return y_top_out, y_bot_out

    def perbarui(
        self,
        frame_bgr: np.ndarray,
        depth_cm: np.ndarray | None = None,
    ) -> tuple[bool, tuple[float, float], tuple[float, float]]:
        """
        Memperbarui posisi dan skala garis p1-p2 pada frame baru memakai
        TrackerCSRT (adaptif skala) + Forward-Backward Optical Flow foreground +
        koridor kedalaman.
        """
        gray_baru = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        berhasil = False
        bbox_baru: tuple[int, int, int, int] | None = None

        # 1. Lacak dengan TrackerCSRT (mengikuti translasi & skala saat mendekat/menjauh)
        if self.tracker_utama is not None:
            ok_t, raw_bbox = self.tracker_utama.update(frame_bgr)
            if ok_t:
                bx, by, bw, bh = [int(round(v)) for v in raw_bbox]
                if bw >= 10 and bh >= 10 and bx < self.w_img and by < self.h_img:
                    bbox_baru = _klip_bbox((bx, by, bw, bh), self.w_img, self.h_img)
                    berhasil = True

        # 2. Fallback: Forward-Backward LK Optical Flow khusus piksel foreground
        if not berhasil and self.pts is not None and len(self.pts) >= 4:
            lk_params = dict(
                winSize=(21, 21),
                maxLevel=3,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
            )
            pts_f, st_f, _ = cv2.calcOpticalFlowPyrLK(self.gray_prev, gray_baru, self.pts, None, **lk_params)
            if pts_f is not None and st_f is not None:
                pts_b, st_b, _ = cv2.calcOpticalFlowPyrLK(gray_baru, self.gray_prev, pts_f, None, **lk_params)
                if pts_b is not None and st_b is not None:
                    fb_err = np.linalg.norm(
                        self.pts.reshape(-1, 2) - pts_b.reshape(-1, 2), axis=1
                    )
                    ok = (st_f.ravel() == 1) & (st_b.ravel() == 1) & (fb_err <= 1.5)
                    lama_ok = self.pts[ok].reshape(-1, 2)
                    baru_ok = pts_f[ok].reshape(-1, 2)
                    if len(lama_ok) >= 4:
                        dx = float(np.median(baru_ok[:, 0] - lama_ok[:, 0]))
                        dy = float(np.median(baru_ok[:, 1] - lama_ok[:, 1]))
                        px, py, pw, ph = self.bbox_prev_tracker
                        bbox_baru = _klip_bbox((int(round(px + dx)), int(round(py + dy)), pw, ph), self.w_img, self.h_img)
                        self.pts = baru_ok.reshape(-1, 1, 2).astype(np.float32)
                        berhasil = True

        if berhasil and bbox_baru is not None:
            bx, by, bw, bh = bbox_baru
            self.bbox_prev_tracker = bbox_baru
            cx_baru = bx + bw / 2.0

            # Perbarui kedalaman acuan z_ref dari bagian tengah kotak tracker
            if depth_cm is not None:
                c_d = depth_cm[
                    by + int(0.2 * bh) : max(by + int(0.2 * bh) + 1, by + int(0.8 * bh)),
                    bx + int(0.2 * bw) : max(bx + int(0.2 * bw) + 1, bx + int(0.8 * bw)),
                ]
                val_d = c_d[np.isfinite(c_d) & (c_d > 0.0)]
                if val_d.size >= 10:
                    if self.z_ref is not None:
                        band_z = max(self.depth_band_cm * 1.5, 0.12 * self.z_ref)
                        dekat = val_d[np.abs(val_d - self.z_ref) <= band_z]
                        z_now = float(np.median(dekat)) if dekat.size >= 10 else float(np.median(val_d))
                        self.z_ref = 0.35 * z_now + 0.65 * self.z_ref
                    else:
                        self.z_ref = float(np.median(val_d))

            if self.adalah_subjek:
                # Prediksi ujung atas & bawah mengikuti skala kotak torso CSRT
                y_top_pred = float(np.clip(by + self.offset_atas_rel * bh, 0.0, self.h_img - 1.0))
                y_bot_pred = float(np.clip(by + bh + self.offset_bawah_rel * bh, 0.0, self.h_img - 1.0))
                if depth_cm is not None:
                    y_top_baru, y_bot_baru = self._haluskan_ujung_subjek_kedalaman(
                        depth_cm, bbox_baru, y_top_pred, y_bot_pred
                    )
                else:
                    y_top_baru, y_bot_baru = y_top_pred, y_bot_pred
            else:
                # Untuk objek: ujung garis mengikuti batas atas & bawah kotak CSRT yang adaptif skala
                y_top_baru = float(np.clip(by, 0.0, self.h_img - 1.0))
                y_bot_baru = float(np.clip(by + bh, 0.0, self.h_img - 1.0))

            # Haluskan pergerakan garis (EMA) agar bebas jitter
            cx_halus = 0.55 * cx_baru + 0.45 * (0.5 * (self.p1[0] + self.p2[0]))
            y1_halus = 0.55 * y_top_baru + 0.45 * self.p1[1]
            y2_halus = 0.55 * y_bot_baru + 0.45 * self.p2[1]
            self.p1 = np.array([cx_halus, y1_halus], dtype=np.float64)
            self.p2 = np.array([cx_halus, y2_halus], dtype=np.float64)

        self.gray_prev = gray_baru
        if self.pts is None or len(self.pts) < 12:
            self._segarkan_fitur_lk(depth_cm, self.bbox_prev_tracker)

        return berhasil, (float(self.p1[0]), float(self.p1[1])), (float(self.p2[0]), float(self.p2[1]))
