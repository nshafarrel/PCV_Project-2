"""
Skrip terpadu (Langkah 2-4): Rectification, Disparity & Jarak, serta Pengukuran
Tinggi Subjek dan Dimensi Objek (P x L x T) pada video stereo secara live.
Memuat parameter kalibrasi dari params/stereo_params.npz, menampilkan UI
persegi (bounding box) dinamis per frame, dan menyimpan video + CSV keluaran.
"""

import csv
import os
import cv2
import numpy as np


# --- PENGATURAN KAMERA, PATH, DAN PARAMETER ---
INDEKS_KIRI = 1
INDEKS_KANAN = 2
LEBAR_SISI = 1280
TINGGI_SISI = 720
FPS_TARGET = 20.0

FILE_KALIBRASI = "params/stereo_params.npz"
FILE_BUKTI_RECT = "output/rectification_proof.png"
FILE_VIDEO_OUT = "output/hasil_pengukuran.mp4"
FILE_CSV_OUT = "output/hasil_pengukuran.csv"

# Parameter segmentasi subjek dan objek (mudah disesuaikan)
JARAK_MIN_CM = 250.0
JARAK_MAKS_CM = 550.0
ROI_X_MIN = 620
ROI_X_MAX = 860
ROI_Y_MAX = 685
LUAS_MIN_SUBJEK = 15000
HSV_BAWAH = np.array([0, 0, 0])
HSV_ATAS = np.array([180, 120, 120])


def siapkan_rectification(path_kalibrasi):
    """
    Memuat parameter kalibrasi dan menghitung peta rectification (R1, R2, P1, P2, Q)
    beserta lookup map untuk cv2.remap.
    """
    data = np.load(path_kalibrasi)
    K1, D1 = data["K1"], data["D1"]
    K2, D2 = data["K2"], data["D2"]
    R, T = data["R"], data["T"]
    ukuran = tuple(data["ukuran_gambar"])
    baseline_cm = float(data["baseline_cm"])

    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
        K1, D1, K2, D2, ukuran, R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0
    )
    m1k, m2k = cv2.initUndistortRectifyMap(K1, D1, R1, P1, ukuran, cv2.CV_16SC2)
    m1kn, m2kn = cv2.initUndistortRectifyMap(K2, D2, R2, P2, ukuran, cv2.CV_16SC2)
    return P1, Q, baseline_cm, (m1k, m2k, m1kn, m2kn)


def simpan_bukti_rectification(fk, fkn, maps, path_bukti):
    """
    Menyimpan gambar bukti rectification berdampingan dengan garis epipolar horizontal.
    """
    m1k, m2k, m1kn, m2kn = maps
    rk = cv2.remap(fk, m1k, m2k, cv2.INTER_LINEAR)
    rkn = cv2.remap(fkn, m1kn, m2kn, cv2.INTER_LINEAR)
    gabungan = cv2.hconcat([rk, rkn])
    tinggi, lebar = gabungan.shape[:2]
    for y in range(40, tinggi, 40):
        cv2.line(gabungan, (0, y), (lebar, y), (0, 200, 0), 1)
    os.makedirs(os.path.dirname(path_bukti), exist_ok=True)
    cv2.imwrite(path_bukti, gabungan)


def buat_sgbm():
    """Membuat matcher StereoSGBM pada resolusi setengah (640x360) agar live lebih mulus."""
    bs = 5
    return cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=128,
        blockSize=bs,
        P1=8 * 3 * bs ** 2,
        P2=32 * 3 * bs ** 2,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=60,
        speckleRange=2,
        preFilterCap=63,
        mode=cv2.STEREO_SGBM_MODE_SGBM,
    )


def hitung_kedalaman(rk, rkn, matcher, P1, baseline_cm):
    """Menghitung disparity pada skala 0.5x lalu mengonversinya ke kedalaman Z (cm)."""
    rk_kecil = cv2.resize(rk, (640, 360), interpolation=cv2.INTER_AREA)
    rkn_kecil = cv2.resize(rkn, (640, 360), interpolation=cv2.INTER_AREA)

    # Disparity di skala 0.5x dikali 2.0 agar sesuai dengan panjang fokus P1 skala penuh
    disp = (matcher.compute(rk_kecil, rkn_kecil).astype(np.float32) / 16.0) * 2.0
    depth_kecil = np.zeros_like(disp, dtype=np.float32)
    valid = disp > 0.0
    depth_kecil[valid] = (float(P1[0, 0]) * baseline_cm) / disp[valid]
    return cv2.resize(depth_kecil, (rk.shape[1], rk.shape[0]), interpolation=cv2.INTER_NEAREST)


def segmentasi_subjek(depth_cm):
    """Memisahkan subjek berdasarkan rentang kedalaman, morfologi, dan komponen terbesar."""
    mask = ((depth_cm >= JARAK_MIN_CM) & (depth_cm <= JARAK_MAKS_CM)).astype(np.uint8) * 255
    mask_roi = np.zeros_like(mask)
    mask_roi[:ROI_Y_MAX, ROI_X_MIN:ROI_X_MAX] = 255
    mask = cv2.bitwise_and(mask, mask_roi)

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)

    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    mask_subjek = np.zeros_like(mask)
    bbox = None
    if n_lbl > 1:
        idx = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
        if stats[idx, cv2.CC_STAT_AREA] >= LUAS_MIN_SUBJEK:
            mask_subjek[labels == idx] = 255
            bbox = (
                int(stats[idx, cv2.CC_STAT_LEFT]),
                int(stats[idx, cv2.CC_STAT_TOP]),
                int(stats[idx, cv2.CC_STAT_WIDTH]),
                int(stats[idx, cv2.CC_STAT_HEIGHT]),
            )
    return mask_subjek, bbox


def ukur_subjek(mask_subjek, depth_cm, P1):
    """Menghitung tinggi subjek dalam cm memakai jarak Euclidean 3D (persentil 3 dan 97)."""
    ys, xs = np.where((mask_subjek > 0) & (depth_cm > 0))
    if len(ys) < 200:
        return None, None, False

    y_atas = float(np.percentile(ys, 3))
    y_bawah = float(np.percentile(ys, 97))
    terpotong = (y_atas <= 5.0) or (y_bawah >= mask_subjek.shape[0] - 5.0)

    # Ambil kedalaman dari area tengah torso agar tidak tercampur piksel latar di tepi
    mask_torso = (
        (ys >= np.percentile(ys, 30)) & (ys <= np.percentile(ys, 60))
        & (xs >= np.percentile(xs, 35)) & (xs <= np.percentile(xs, 65))
    )
    z_med = float(np.median(depth_cm[ys[mask_torso], xs[mask_torso]])) if np.sum(mask_torso) >= 50 else float(np.median(depth_cm[ys, xs]))
    x_atas = float(np.median(xs[ys <= np.percentile(ys, 10)]))
    x_bawah = float(np.median(xs[ys >= np.percentile(ys, 90)]))

    fx, fy = float(P1[0, 0]), float(P1[1, 1])
    cx, cy = float(P1[0, 2]), float(P1[1, 2])
    p1_3d = np.array([(x_atas - cx) * z_med / fx, (y_atas - cy) * z_med / fy, z_med])
    p2_3d = np.array([(x_bawah - cx) * z_med / fx, (y_bawah - cy) * z_med / fy, z_med])
    return float(np.linalg.norm(p2_3d - p1_3d)), z_med, terpotong


def ukur_objek(rk, depth_cm, bbox_subjek, z_subjek, P1):
    """Mendeteksi handphone di area tangan dan mengukur P x L dalam cm."""
    if bbox_subjek is None or z_subjek is None:
        return None, None, None, None

    x, y, _, h = bbox_subjek
    x1, x2 = max(0, x - 130), max(0, x - 2)
    y1, y2 = max(0, y + int(0.22 * h)), min(rk.shape[0], y + int(0.42 * h))
    if x2 <= x1 or y2 <= y1:
        return None, None, None, None

    hsv = cv2.cvtColor(rk[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, HSV_BAWAH, HSV_ATAS)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)

    kontur, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    kandidat = [c for c in kontur if 250 <= cv2.contourArea(c) <= 2800]
    if not kandidat:
        return None, None, None, None

    terbaik = max(kandidat, key=cv2.contourArea)
    _, (w_px, h_px), _ = cv2.minAreaRect(terbaik)
    ox, oy, ow, oh = cv2.boundingRect(terbaik)

    d_roi = depth_cm[y1 + oy : y1 + oy + oh, x1 + ox : x1 + ox + ow]
    valid_d = d_roi[d_roi > 0]
    z_obj = float(np.median(valid_d)) if len(valid_d) >= 15 else z_subjek

    f = float(P1[0, 0])
    return max(w_px, h_px) * z_obj / f, min(w_px, h_px) * z_obj / f, z_obj, (x1 + ox, y1 + oy, ow, oh)


def gambar_ui_pengukuran(frame, idx, total, bbox_s, tinggi_cm, z_s, terpotong, bbox_o, p_obj, l_obj):
    """Menggambar UI kotak persegi dinamis dan panel informasi pengukuran."""
    tampil = frame.copy()
    if bbox_s is not None and tinggi_cm is not None:
        sx, sy, sw, sh = bbox_s
        warna = (0, 165, 255) if terpotong else (255, 180, 0)
        cv2.rectangle(tampil, (sx, sy), (sx + sw, sy + sh), warna, 2)
        teks_s = f"Subjek: {tinggi_cm:.1f} cm | Z={z_s:.1f} cm"
        if terpotong:
            teks_s += " [TERPOTONG]"
        cv2.putText(tampil, teks_s, (sx, max(28, sy - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, warna, 2)

    if bbox_o is not None and p_obj is not None:
        ox, oy, ow, oh = bbox_o
        cv2.rectangle(tampil, (ox, oy), (ox + ow, oy + oh), (0, 255, 0), 2)
        cv2.putText(
            tampil,
            f"HP: {p_obj:.1f} x {l_obj:.1f} x T(N/A) cm",
            (max(10, ox - 60), max(28, oy - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )

    cv2.rectangle(tampil, (0, 0), (tampil.shape[1], 40), (25, 25, 30), -1)
    cv2.putText(
        tampil,
        f"PENGUKURAN STEREO LIVE | Frame {idx} | [Spasi] Pause  [Q/Esc] Keluar",
        (16, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (230, 230, 235),
        1,
    )
    return tampil


def buka_kamera(indeks, lebar, tinggi):
    """Membuka satu lensa stereo camera memakai DirectShow (Windows)."""
    cap = cv2.VideoCapture(indeks, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(indeks)
    if not cap.isOpened():
        raise RuntimeError(f"Tidak bisa membuka stereo camera indeks {indeks}.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, lebar)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, tinggi)
    return cap


def main():
    """Menjalankan Langkah 2-4 secara live langsung dari stereo camera."""
    P1, Q, baseline_cm, maps = siapkan_rectification(FILE_KALIBRASI)
    m1k, m2k, m1kn, m2kn = maps
    matcher = buat_sgbm()

    cap_k = buka_kamera(INDEKS_KIRI, LEBAR_SISI, TINGGI_SISI)
    cap_kn = buka_kamera(INDEKS_KANAN, LEBAR_SISI, TINGGI_SISI)

    os.makedirs(os.path.dirname(FILE_VIDEO_OUT), exist_ok=True)
    writer = cv2.VideoWriter(
        FILE_VIDEO_OUT, cv2.VideoWriter_fourcc(*"mp4v"), FPS_TARGET, (LEBAR_SISI, TINGGI_SISI)
    )

    baris_csv = []
    bukti_disimpan = False
    pause = False
    idx = 0

    try:
        while True:
            while pause:
                tombol = cv2.waitKey(30) & 0xFF
                if tombol == ord(" "):
                    pause = False
                elif tombol in [ord("q"), 27]:
                    return

            ret1, fk = cap_k.read()
            ret2, fkn = cap_kn.read()
            if not ret1 or not ret2:
                print("Gagal membaca frame dari stereo camera.")
                break

            if not bukti_disimpan and idx == 15:
                simpan_bukti_rectification(fk, fkn, maps, FILE_BUKTI_RECT)
                bukti_disimpan = True

            rk = cv2.remap(fk, m1k, m2k, cv2.INTER_LINEAR)
            rkn = cv2.remap(fkn, m1kn, m2kn, cv2.INTER_LINEAR)

            depth_cm = hitung_kedalaman(rk, rkn, matcher, P1, baseline_cm)
            mask_subjek, bbox_s = segmentasi_subjek(depth_cm)
            tinggi_cm, z_s, terpotong = ukur_subjek(mask_subjek, depth_cm, P1)
            p_obj, l_obj, z_obj, bbox_o = ukur_objek(rk, depth_cm, bbox_s, z_s, P1)

            tampil = gambar_ui_pengukuran(
                rk, idx, 0, bbox_s, tinggi_cm, z_s, terpotong, bbox_o, p_obj, l_obj
            )
            writer.write(tampil)
            cv2.imshow("Pengukuran Stereo Live", cv2.resize(tampil, (1120, 630)))

            baris_csv.append([
                idx,
                f"{z_s:.2f}" if z_s else "",
                f"{tinggi_cm:.2f}" if tinggi_cm else "",
                int(terpotong),
                f"{z_obj:.2f}" if z_obj else "",
                f"{p_obj:.2f}" if p_obj else "",
                f"{l_obj:.2f}" if l_obj else "",
            ])
            idx += 1

            tombol = cv2.waitKey(1) & 0xFF
            if tombol == ord(" "):
                pause = True
            elif tombol in [ord("q"), 27]:
                break
    finally:
        cap_k.release()
        cap_kn.release()
        writer.release()
        cv2.destroyAllWindows()

    with open(FILE_CSV_OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "frame", "jarak_subjek_cm", "tinggi_subjek_cm", "terpotong",
            "jarak_objek_cm", "panjang_objek_cm", "lebar_objek_cm"
        ])
        w.writerows(baris_csv)
    print(f"Selesai. Video disimpan ke {FILE_VIDEO_OUT} dan CSV ke {FILE_CSV_OUT}.")


if __name__ == "__main__":
    main()
