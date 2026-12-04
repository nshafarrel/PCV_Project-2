"""
Skrip perekam pasangan gambar chessboard untuk stereo camera (2 indeks kamera: 1 dan 2).
Membaca kamera kiri dan kanan secara bersamaan, menampilkannya berdampingan dengan UI rapi,
lalu menyimpan pasangan gambar ke calib_images/left/ dan calib_images/right/.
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

FOLDER_KIRI = "calib_images/left"
FOLDER_KANAN = "calib_images/right"
INTERVAL_AUTO_DETIK = 3.0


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


def gambar_ui(kiri, kanan, hitungan, ditukar, waktu_simpan_terakhir, auto_aktif, sisa_detik):
    """
    Menggabungkan tampilan kiri dan kanan secara berdampingan lalu menambahkan
    header status, label sisi kamera, hitung mundur autophoto, dan panduan tombol.
    """
    gabungan = cv2.hconcat([kiri, kanan])
    tinggi_g, lebar_g = gabungan.shape[:2]

    # Perkecil pratinjau agar muat nyaman di layar laptop
    lebar_tampil = 1280
    skala = lebar_tampil / lebar_g
    tinggi_tampil = int(tinggi_g * skala)
    kanvas = cv2.resize(gabungan, (lebar_tampil, tinggi_tampil))

    # Pastikan tinggi kedua frame sama dan gambar garis pemisah di tengah
    tengah_x = lebar_tampil // 2
    cv2.line(kanvas, (tengah_x, 0), (tengah_x, tinggi_tampil), (70, 70, 70), 2)

    # Tambahkan bar gelap di atas dan bawah agar teks mudah dibaca
    tinggi_bar = 44
    tampilan = np.zeros((tinggi_tampil + 2 * tinggi_bar, lebar_tampil, 3), dtype=np.uint8)
    tampilan[:] = (28, 28, 32)
    tampilan[tinggi_bar : tinggi_bar + tinggi_tampil, :] = kanvas

    # Header atas
    idx_kiri_aktif = INDEKS_KANAN if ditukar else INDEKS_KIRI
    idx_kanan_aktif = INDEKS_KIRI if ditukar else INDEKS_KANAN
    cv2.putText(
        tampilan,
        "KALIBRASI STEREO CAMERA",
        (16, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (240, 240, 240),
        2,
    )
    teks_jumlah = f"Tersimpan: {hitungan} pasang"
    cv2.putText(
        tampilan,
        teks_jumlah,
        (lebar_tampil - 250, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (100, 230, 140),
        2,
    )

    # Label kamera kiri dan kanan di sudut tiap frame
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

    # Notifikasi singkat saat gambar baru saja disimpan atau hitung mundur autophoto
    if time.time() - waktu_simpan_terakhir < 0.7:
        cv2.rectangle(tampilan, (tengah_x - 110, tinggi_bar + 12), (tengah_x + 110, tinggi_bar + 46), (30, 150, 60), -1)
        cv2.putText(
            tampilan,
            "TERSIMPAN!",
            (tengah_x - 68, tinggi_bar + 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )
    elif auto_aktif:
        detik_tampil = max(1, int(np.ceil(sisa_detik)))
        cv2.rectangle(tampilan, (tengah_x - 135, tinggi_bar + 12), (tengah_x + 135, tinggi_bar + 46), (30, 110, 200), -1)
        cv2.putText(
            tampilan,
            f"AUTO FOTO: {detik_tampil}s",
            (tengah_x - 88, tinggi_bar + 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )

    # Footer panduan tombol
    y_footer = tinggi_bar + tinggi_tampil + 28
    status_auto = "Matikan Auto" if auto_aktif else "Auto 3s"
    cv2.putText(
        tampilan,
        f"[S/Spasi] Simpan  [A] {status_auto}  [W] Tukar Kiri-Kanan  [Q/Esc] Keluar",
        (16, y_footer),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (200, 200, 210),
        1,
    )
    return tampilan


def simpan_pasangan(kiri, kanan, hitungan):
    """
    Menyimpan satu pasangan gambar kiri dan kanan ke folder kalibrasi.
    """
    nama = f"calib_{hitungan:02d}.png"
    cv2.imwrite(os.path.join(FOLDER_KIRI, nama), kiri)
    cv2.imwrite(os.path.join(FOLDER_KANAN, nama), kanan)
    print(f"Tersimpan pasangan ke-{hitungan + 1}: {nama}")
    return hitungan + 1


def main():
    """
    Membuka kedua indeks stereo camera (1 dan 2), menampilkan pratinjau
    berdampingan, serta mendukung simpan manual dan mode autophoto tiap 3 detik.
    """
    os.makedirs(FOLDER_KIRI, exist_ok=True)
    os.makedirs(FOLDER_KANAN, exist_ok=True)

    cap_kiri = buka_kamera(INDEKS_KIRI, LEBAR_SISI, TINGGI_SISI)
    cap_kanan = buka_kamera(INDEKS_KANAN, LEBAR_SISI, TINGGI_SISI)

    hitungan = 0
    ditukar = False
    auto_aktif = False
    waktu_simpan_terakhir = 0.0
    waktu_auto_mulai = 0.0

    print("Stereo camera aktif (indeks 1 dan 2).")
    print("Tekan 'S'/SPASI untuk simpan manual, 'A' untuk Auto 3 detik, 'W' tukar kiri-kanan, 'Q' keluar.")

    try:
        while True:
            ret1, frame1 = cap_kiri.read()
            ret2, frame2 = cap_kanan.read()
            if not ret1 or not ret2:
                print("Gagal membaca frame dari salah satu lensa stereo camera.")
                break

            kiri, kanan = (frame2, frame1) if ditukar else (frame1, frame2)

            sekarang = time.time()
            sisa_detik = 0.0
            if auto_aktif:
                sisa_detik = INTERVAL_AUTO_DETIK - (sekarang - waktu_auto_mulai)
                if sisa_detik <= 0.0:
                    hitungan = simpan_pasangan(kiri, kanan, hitungan)
                    waktu_simpan_terakhir = sekarang
                    waktu_auto_mulai = sekarang
                    sisa_detik = INTERVAL_AUTO_DETIK

            tampilan = gambar_ui(
                kiri, kanan, hitungan, ditukar, waktu_simpan_terakhir, auto_aktif, sisa_detik
            )
            cv2.imshow("Kalibrasi Stereo Camera", tampilan)

            tombol = cv2.waitKey(1) & 0xFF
            if tombol in [ord("s"), ord(" ")]:
                hitungan = simpan_pasangan(kiri, kanan, hitungan)
                waktu_simpan_terakhir = time.time()
                if auto_aktif:
                    waktu_auto_mulai = waktu_simpan_terakhir
            elif tombol == ord("a"):
                auto_aktif = not auto_aktif
                waktu_auto_mulai = time.time()
                print(f"Mode autophoto 3 detik: {'AKTIF' if auto_aktif else 'NONAKTIF'}.")
            elif tombol == ord("w"):
                ditukar = not ditukar
                print("Posisi kiri dan kanan ditukar.")
            elif tombol in [ord("q"), 27]:
                break
    finally:
        cap_kiri.release()
        cap_kanan.release()
        cv2.destroyAllWindows()
        print(f"Selesai. Total pasangan tersimpan: {hitungan}")


if __name__ == "__main__":
    main()
