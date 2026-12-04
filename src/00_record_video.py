"""
Skrip perekam video stereo untuk subjek dan objek (2 indeks kamera: 1 dan 2).
Menampilkan kedua lensa berdampingan dengan UI rapi dan menyimpan dua file video
terpisah (videos/rekaman_left.mp4 dan videos/rekaman_right.mp4).
"""

import os
import time
import cv2
import numpy as np


# --- PENGATURAN STEREO CAMERA ---
INDEKS_KIRI = 1
INDEKS_KANAN = 2
LEBAR_SISI = 1280
TINGGI_SISI = 720
FPS_TARGET = 30.0

FOLDER_VIDEO = "videos"
NAMA_DASAR = "rekaman"


def buka_kamera(indeks, lebar, tinggi):
    """
    Membuka satu lensa stereo camera memakai backend DirectShow (Windows)
    agar inisialisasi cepat dan resolusi sesuai permintaan.
    """
    cap = cv2.VideoCapture(indeks, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(indeks)
    if not cap.isOpened():
        raise RuntimeError(f"Tidak bisa membuka stereo camera pada indeks {indeks}.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, lebar)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, tinggi)
    return cap


def gambar_ui(kiri, kanan, sedang_rekam, jumlah_frame, waktu_mulai, ditukar):
    """
    Menggabungkan tampilan kiri dan kanan secara berdampingan lalu menambahkan
    header status rekaman, label sisi kamera, garis pemisah, dan panduan tombol.
    """
    gabungan = cv2.hconcat([kiri, kanan])
    tinggi_g, lebar_g = gabungan.shape[:2]

    lebar_tampil = 1280
    skala = lebar_tampil / lebar_g
    tinggi_tampil = int(tinggi_g * skala)
    kanvas = cv2.resize(gabungan, (lebar_tampil, tinggi_tampil))

    tengah_x = lebar_tampil // 2
    cv2.line(kanvas, (tengah_x, 0), (tengah_x, tinggi_tampil), (70, 70, 70), 2)

    tinggi_bar = 44
    tampilan = np.zeros((tinggi_tampil + 2 * tinggi_bar, lebar_tampil, 3), dtype=np.uint8)
    tampilan[:] = (28, 28, 32)
    tampilan[tinggi_bar : tinggi_bar + tinggi_tampil, :] = kanvas

    # Header atas
    cv2.putText(
        tampilan,
        "REKAM VIDEO STEREO CAMERA",
        (16, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (240, 240, 240),
        2,
    )

    if sedang_rekam:
        durasi = int(time.time() - waktu_mulai)
        menit, detik = divmod(durasi, 60)
        cv2.circle(tampilan, (lebar_tampil - 275, 22), 7, (0, 0, 255), -1)
        teks_status = f"REC {menit:02d}:{detik:02d} ({jumlah_frame} frame)"
        warna_status = (110, 110, 255)
    else:
        teks_status = "SIAP MEREKAM"
        warna_status = (100, 230, 140)

    cv2.putText(
        tampilan,
        teks_status,
        (lebar_tampil - 255, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        warna_status,
        2,
    )

    # Label kamera kiri dan kanan
    idx_kiri_aktif = INDEKS_KANAN if ditukar else INDEKS_KIRI
    idx_kanan_aktif = INDEKS_KIRI if ditukar else INDEKS_KANAN
    cv2.rectangle(tampilan, (12, tinggi_bar + 10), (225, tinggi_bar + 38), (20, 20, 24), -1)
    cv2.putText(
        tampilan,
        f"KIRI (Idx {idx_kiri_aktif})",
        (20, tinggi_bar + 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (120, 210, 255),
        1,
    )
    cv2.rectangle(tampilan, (tengah_x + 12, tinggi_bar + 10), (tengah_x + 240, tinggi_bar + 38), (20, 20, 24), -1)
    cv2.putText(
        tampilan,
        f"KANAN (Idx {idx_kanan_aktif})",
        (tengah_x + 20, tinggi_bar + 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (120, 210, 255),
        1,
    )

    # Footer panduan tombol
    y_footer = tinggi_bar + tinggi_tampil + 28
    cv2.putText(
        tampilan,
        "[R / Spasi] Mulai atau Stop Rekam    [W] Tukar Kiri-Kanan    [Q / Esc] Keluar",
        (16, y_footer),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (200, 200, 210),
        1,
    )
    return tampilan


def main():
    """
    Membuka kedua indeks stereo camera (1 dan 2), menampilkan pratinjau
    berdampingan, serta merekam video kiri dan kanan secara bersamaan.
    """
    os.makedirs(FOLDER_VIDEO, exist_ok=True)

    cap_kiri = buka_kamera(INDEKS_KIRI, LEBAR_SISI, TINGGI_SISI)
    cap_kanan = buka_kamera(INDEKS_KANAN, LEBAR_SISI, TINGGI_SISI)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer_kiri = None
    writer_kanan = None
    sedang_rekam = False
    ditukar = False
    jumlah_frame = 0
    waktu_mulai = 0.0

    print("Stereo camera aktif (indeks 1 dan 2).")
    print("Tekan 'R' atau SPASI untuk rekam/stop, 'W' untuk tukar kiri-kanan, 'Q' untuk keluar.")

    try:
        while True:
            ret1, frame1 = cap_kiri.read()
            ret2, frame2 = cap_kanan.read()
            if not ret1 or not ret2:
                print("Gagal membaca frame dari salah satu lensa stereo camera.")
                break

            kiri, kanan = (frame2, frame1) if ditukar else (frame1, frame2)

            if sedang_rekam:
                writer_kiri.write(kiri)
                writer_kanan.write(kanan)
                jumlah_frame += 1

            tampilan = gambar_ui(kiri, kanan, sedang_rekam, jumlah_frame, waktu_mulai, ditukar)
            cv2.imshow("Rekam Video Stereo Camera", tampilan)

            tombol = cv2.waitKey(1) & 0xFF
            if tombol in [ord("r"), ord(" ")]:
                if not sedang_rekam:
                    tinggi_k, lebar_k = kiri.shape[:2]
                    path_kiri = os.path.join(FOLDER_VIDEO, f"{NAMA_DASAR}_left.mp4")
                    path_kanan = os.path.join(FOLDER_VIDEO, f"{NAMA_DASAR}_right.mp4")
                    writer_kiri = cv2.VideoWriter(path_kiri, fourcc, FPS_TARGET, (lebar_k, tinggi_k))
                    writer_kanan = cv2.VideoWriter(path_kanan, fourcc, FPS_TARGET, (lebar_k, tinggi_k))
                    sedang_rekam = True
                    jumlah_frame = 0
                    waktu_mulai = time.time()
                    print("Mulai merekam...")
                else:
                    sedang_rekam = False
                    writer_kiri.release()
                    writer_kanan.release()
                    print(f"Rekaman selesai. Total {jumlah_frame} frame disimpan ke {FOLDER_VIDEO}/.")
            elif tombol == ord("w") and not sedang_rekam:
                ditukar = not ditukar
                print("Posisi kiri dan kanan ditukar.")
            elif tombol in [ord("q"), 27]:
                break
    finally:
        if sedang_rekam:
            writer_kiri.release()
            writer_kanan.release()
        cap_kiri.release()
        cap_kanan.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
