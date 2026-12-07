"""
Modul visualisasi OpenCV murni (tanpa matplotlib): colormap disparity,
anotasi frame pengukuran video, dan grafik perbandingan tinggi per frame.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np


def warna_disparity(disp: np.ndarray) -> np.ndarray:
    """
    Mengonversi disparity map float32 (yang mengandung NaN untuk piksel invalid)
    menjadi citra BGR berwarna (COLORMAP_JET) dengan piksel invalid berwarna hitam.
    """
    h, w = disp.shape[:2]
    valid = np.isfinite(disp) & (disp > 0.0)
    out = np.zeros((h, w, 3), dtype=np.uint8)
    if not np.any(valid):
        return out

    vals = disp[valid]
    vmin = float(np.percentile(vals, 2))
    vmax = float(np.percentile(vals, 98))
    if vmax <= vmin:
        vmax = vmin + 1.0

    norm = np.clip((disp - vmin) / (vmax - vmin), 0.0, 1.0)
    gray = np.where(valid, (norm * 255.0), 0.0).astype(np.uint8)
    colored = cv2.applyColorMap(gray, cv2.COLORMAP_JET)
    out[valid] = colored[valid]
    return out


def _gambar_garis_ukur(
    kanvas: np.ndarray,
    p1: tuple[float, float],
    p2: tuple[float, float],
    warna: tuple[int, int, int],
    label: str,
) -> None:
    """Menggambar garis pengukuran dengan penanda ujung (tick & titik) serta label."""
    x1, y1 = int(round(p1[0])), int(round(p1[1]))
    x2, y2 = int(round(p2[0])), int(round(p2[1]))
    cv2.line(kanvas, (x1, y1), (x2, y2), warna, 3, cv2.LINE_AA)
    cv2.circle(kanvas, (x1, y1), 6, warna, -1, cv2.LINE_AA)
    cv2.circle(kanvas, (x2, y2), 6, warna, -1, cv2.LINE_AA)
    cv2.circle(kanvas, (x1, y1), 6, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.circle(kanvas, (x2, y2), 6, (255, 255, 255), 1, cv2.LINE_AA)

    # Garis ujung tegak lurus kecil agar batas atas/bawah jelas terbaca
    vx, vy = float(x2 - x1), float(y2 - y1)
    panjang = float(np.hypot(vx, vy))
    if panjang > 1.0:
        nx, ny = -vy / panjang * 10.0, vx / panjang * 10.0
        for px, py in ((x1, y1), (x2, y2)):
            cv2.line(
                kanvas,
                (int(round(px - nx)), int(round(py - ny))),
                (int(round(px + nx)), int(round(py + ny))),
                warna,
                2,
                cv2.LINE_AA,
            )

    y_atas = min(y1, y2)
    x_label = max(8, min(kanvas.shape[1] - 320, min(x1, x2) - 20))
    y_label = max(64, y_atas - 12)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
    cv2.rectangle(kanvas, (x_label - 4, y_label - th - 6), (x_label + tw + 6, y_label + 6), (20, 20, 24), -1)
    cv2.putText(kanvas, label, (x_label, y_label), cv2.FONT_HERSHEY_SIMPLEX, 0.62, warna, 2, cv2.LINE_AA)


def gambar_anotasi(
    frame_kiri: np.ndarray,
    disp: np.ndarray,
    info_subjek: dict[str, Any],
    info_objek: dict[str, Any],
    idx_frame: int,
    sedang_pause: bool = False,
    sedang_rekam: bool = True,
) -> np.ndarray:
    """
    Menggambar garis pengukuran atau bounding box subjek & objek, label jarak/tinggi
    dalam cm, bar status atas (termasuk PAUSE & REC), serta inset colormap disparity.
    """
    tampil = frame_kiri.copy()
    h, w = tampil.shape[:2]

    garis_s = info_subjek.get("line")
    bbox_s = info_subjek.get("bbox")
    if garis_s is not None:
        tinggi_a = info_subjek.get("tinggi_metode_a_cm")
        z_s = info_subjek.get("z_subjek_cm")
        if tinggi_a is not None and z_s is not None:
            teks_s = f"Subjek: T={tinggi_a:.1f} cm | Z={z_s:.1f} cm"
        elif z_s is not None:
            teks_s = f"Subjek: Z={z_s:.1f} cm"
        else:
            teks_s = "Subjek"
        _gambar_garis_ukur(tampil, garis_s[0], garis_s[1], (255, 190, 0), teks_s)
    elif bbox_s is not None:
        sx, sy, sw, sh = [int(v) for v in bbox_s]
        terpotong = bool(info_subjek.get("terpotong", False))
        warna_s = (0, 140, 255) if terpotong else (255, 180, 0)
        cv2.rectangle(tampil, (sx, sy), (sx + sw, sy + sh), warna_s, 2)

        tinggi_a = info_subjek.get("tinggi_metode_a_cm")
        z_s = info_subjek.get("z_subjek_cm")
        if tinggi_a is not None and z_s is not None:
            teks_s = f"Subjek: {tinggi_a:.1f} cm | Z={z_s:.1f} cm"
        elif z_s is not None:
            teks_s = f"Subjek: Z={z_s:.1f} cm"
        else:
            teks_s = "Subjek"
        if terpotong:
            teks_s += " [TERPOTONG]"
        y_teks = max(62, sy - 8)
        cv2.putText(tampil, teks_s, (max(8, sx), y_teks), cv2.FONT_HERSHEY_SIMPLEX, 0.65, warna_s, 2)

    garis_o = info_objek.get("line")
    bbox_o = info_objek.get("bbox")
    if garis_o is not None:
        t_cm = info_objek.get("tinggi_objek_cm")
        z_o = info_objek.get("z_objek_cm")
        if t_cm is not None and z_o is not None:
            teks_o = f"Objek: T={t_cm:.1f} cm | Z={z_o:.1f} cm"
        elif z_o is not None:
            teks_o = f"Objek: Z={z_o:.1f} cm"
        else:
            teks_o = f"Objek [{info_objek.get('status', 'n/a')}]"
        _gambar_garis_ukur(tampil, garis_o[0], garis_o[1], (0, 240, 80), teks_o)
    elif bbox_o is not None:
        ox, oy, ow, oh = [int(v) for v in bbox_o]
        warna_o = (0, 230, 0) if info_objek.get("status") == "ok" else (0, 210, 210)
        cv2.rectangle(tampil, (ox, oy), (ox + ow, oy + oh), warna_o, 2)
        p_cm = info_objek.get("panjang_objek_cm")
        l_cm = info_objek.get("lebar_objek_cm")
        t_cm = info_objek.get("tinggi_objek_cm")
        z_o = info_objek.get("z_objek_cm")
        if p_cm is not None and l_cm is not None:
            t_str = f"{t_cm:.1f}" if t_cm is not None else "N/A"
            z_str = f" | Z={z_o:.1f}cm" if z_o is not None else ""
            teks_o = f"Objek: {p_cm:.1f}x{l_cm:.1f}x{t_str} cm{z_str}"
        else:
            teks_o = f"Objek [{info_objek.get('status', 'n/a')}]"
        cv2.putText(
            tampil,
            teks_o,
            (max(8, ox - 40), max(62, oy - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            warna_o,
            2,
        )

    # Bar status atas
    cv2.rectangle(tampil, (0, 0), (w, 42), (24, 24, 28), -1)
    if sedang_pause:
        teks_bar = f"PAUSE | Frame #{idx_frame} | [S] Tarik Garis Subjek  [O] Tarik Garis Objek  [Spasi] Lanjut  [R] Rekam  [Q] Keluar"
        warna_bar = (0, 220, 255)
    else:
        teks_bar = f"Frame #{idx_frame} | [Spasi] Pause & Tarik Garis  [S] Subjek  [O] Objek  [R] Rekam  [Q] Keluar"
        warna_bar = (235, 235, 240)
    cv2.putText(
        tampil,
        teks_bar,
        (14, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        warna_bar,
        1,
    )

    # Indikator rekam MP4 di pojok kanan atas bar
    badge_txt = "REC ON" if sedang_rekam else "REC OFF"
    badge_col = (0, 0, 210) if sedang_rekam else (90, 90, 95)
    cv2.rectangle(tampil, (w - 115, 7), (w - 10, 35), badge_col, -1)
    cv2.putText(tampil, badge_txt, (w - 103, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    # Inset colormap disparity di pojok kanan atas
    inset_w, inset_h = 240, 135
    if w >= inset_w + 20 and h >= inset_h + 60:
        disp_vis = cv2.resize(warna_disparity(disp), (inset_w, inset_h), interpolation=cv2.INTER_NEAREST)
        x1, y1 = w - inset_w - 12, 50
        tampil[y1 : y1 + inset_h, x1 : x1 + inset_w] = disp_vis
        cv2.rectangle(tampil, (x1, y1), (x1 + inset_w, y1 + inset_h), (220, 220, 220), 1)
        cv2.putText(tampil, "Disparity", (x1 + 6, y1 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

    return tampil


def _gambar_garis_putus(
    kanvas: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    warna: tuple[int, int, int],
    tebal: int = 2,
    panjang_segmen: int = 12,
) -> None:
    """Menggambar garis putus-putus horizontal/sembarang dengan OpenCV."""
    panjang = float(np.hypot(x2 - x1, y2 - y1))
    if panjang < 1.0:
        return
    langkah = max(1, int(panjang / (panjang_segmen * 2)))
    for i in range(langkah + 1):
        t0 = (i * 2 * panjang_segmen) / panjang
        t1 = min(1.0, ((i * 2 + 1) * panjang_segmen) / panjang)
        if t0 >= 1.0:
            break
        px0, py0 = int(round(x1 + t0 * (x2 - x1))), int(round(y1 + t0 * (y2 - y1)))
        px1, py1 = int(round(x1 + t1 * (x2 - x1))), int(round(y1 + t1 * (y2 - y1)))
        cv2.line(kanvas, (px0, py0), (px1, py1), warna, tebal)


def gambar_grafik_tinggi(
    frames: list[int],
    tinggi_a: list[float | None],
    gt_tinggi_cm: float,
    path_keluaran: str,
) -> None:
    """
    Menggambar grafik tren tinggi subjek per frame dibandingkan garis Ground Truth
    murni menggunakan fungsi menggambar OpenCV (tanpa matplotlib).
    """
    w_img, h_img = 1000, 550
    kanvas = np.full((h_img, w_img, 3), 255, dtype=np.uint8)
    m_kiri, m_kanan, m_atas, m_bawah = 85, 40, 60, 75
    plot_w = w_img - m_kiri - m_kanan
    plot_h = h_img - m_atas - m_bawah

    # Judul & sumbu
    cv2.putText(
        kanvas,
        "Perbandingan Tinggi Subjek Per Frame vs Ground Truth",
        (m_kiri, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (30, 30, 30),
        2,
    )
    cv2.rectangle(kanvas, (m_kiri, m_atas), (m_kiri + plot_w, m_atas + plot_h), (80, 80, 80), 1)

    pts_valid = [(f, float(t)) for f, t in zip(frames, tinggi_a) if t is not None and np.isfinite(t)]
    semua_y = [t for _, t in pts_valid] + [float(gt_tinggi_cm)]
    y_min = min(semua_y) - 10.0 if semua_y else 0.0
    y_max = max(semua_y) + 10.0 if semua_y else 200.0
    if y_max <= y_min:
        y_max = y_min + 20.0

    f_min = min(frames) if frames else 0
    f_max = max(frames) if frames else 1
    if f_max <= f_min:
        f_max = f_min + 1

    # Grid horizontal & label sumbu Y
    for i in range(6):
        frac = i / 5.0
        y_val = y_min + frac * (y_max - y_min)
        yp = int(round(m_atas + plot_h - frac * plot_h))
        cv2.line(kanvas, (m_kiri, yp), (m_kiri + plot_w, yp), (230, 230, 230), 1)
        cv2.putText(kanvas, f"{y_val:.1f}", (18, yp + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 60, 60), 1)

    # Grid vertikal & label sumbu X
    for i in range(6):
        frac = i / 5.0
        f_val = int(round(f_min + frac * (f_max - f_min)))
        xp = int(round(m_kiri + frac * plot_w))
        cv2.line(kanvas, (xp, m_atas), (xp, m_atas + plot_h), (230, 230, 230), 1)
        cv2.putText(kanvas, str(f_val), (xp - 15, m_atas + plot_h + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 60, 60), 1)

    cv2.putText(kanvas, "Frame", (m_kiri + plot_w // 2 - 25, h_img - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 40, 40), 1)
    cv2.putText(kanvas, "cm", (18, m_atas - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 40, 40), 1)

    def ke_piksel(f_val: int, y_val: float) -> tuple[int, int]:
        xp = int(round(m_kiri + ((f_val - f_min) / (f_max - f_min)) * plot_w))
        yp = int(round(m_atas + plot_h - ((y_val - y_min) / (y_max - y_min)) * plot_h))
        return xp, yp

    # Kurva pengukuran per frame
    titik_px = [ke_piksel(f_val, t_val) for f_val, t_val in pts_valid]
    for i in range(1, len(titik_px)):
        cv2.line(kanvas, titik_px[i - 1], titik_px[i], (210, 110, 20), 2)
    for pt in titik_px:
        cv2.circle(kanvas, pt, 3, (180, 80, 10), -1)

    # Garis horizontal putus-putus Ground Truth
    _, y_gt_px = ke_piksel(f_min, float(gt_tinggi_cm))
    _gambar_garis_putus(kanvas, m_kiri, y_gt_px, m_kiri + plot_w, y_gt_px, (0, 0, 220), tebal=2)

    # Legenda
    lx, ly = m_kiri + plot_w - 285, m_atas + 14
    cv2.rectangle(kanvas, (lx, ly), (lx + 272, ly + 56), (248, 248, 248), -1)
    cv2.rectangle(kanvas, (lx, ly), (lx + 272, ly + 56), (180, 180, 180), 1)
    cv2.line(kanvas, (lx + 10, ly + 20), (lx + 38, ly + 20), (210, 110, 20), 2)
    cv2.putText(kanvas, "Tinggi Program (Metode A)", (lx + 46, ly + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (30, 30, 30), 1)
    _gambar_garis_putus(kanvas, lx + 10, ly + 42, lx + 38, ly + 42, (0, 0, 220), tebal=2, panjang_segmen=6)
    cv2.putText(kanvas, f"Ground Truth ({gt_tinggi_cm:.1f} cm)", (lx + 46, ly + 46), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 180), 1)

    p_out = Path(path_keluaran)
    p_out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(p_out), kanvas)
