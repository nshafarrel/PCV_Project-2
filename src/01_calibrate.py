"""
Fase 1: Kalibrasi kamera tunggal (kiri dan kanan) serta kalibrasi stereo.
Menggunakan pasangan gambar chessboard 7x10 sudut dalam dengan ukuran kotak 5.0 cm.
Hasil kalibrasi disimpan ke params/stereo_params.npz agar tidak perlu diulang.
"""

import glob
import os
import cv2
import numpy as np


# --- PENGATURAN CHESSBOARD DAN PATH ---
UKURAN_CHESSBOARD = (9, 6)    # (jumlah sudut dalam kolom, baris) untuk papan 10x7 kotak
UKURAN_KOTAK_CM = 5.0         # Panjang sisi satu kotak dalam sentimeter
FOLDER_KIRI = "calib_images/left"
FOLDER_KANAN = "calib_images/right"
FILE_OUTPUT = "params/stereo_params.npz"

# Batas error reproyeksi per gambar (piksel) untuk menyaring pasangan gambar yang buruk
BATAS_ERROR_PER_GAMBAR = 0.8


def buat_titik_objek(ukuran_board, ukuran_kotak_cm):
    """
    Membuat koordinat 3D titik sudut chessboard pada bidang Z = 0 dalam satuan cm.
    Alasan: memakai satuan cm di titik objek membuat vektor translasi T hasil
    kalibrasi stereo otomatis bersatuan cm sehingga baseline mudah dihitung.
    """
    kolom, baris = ukuran_board
    objp = np.zeros((kolom * baris, 3), np.float32)
    grid = np.mgrid[0:kolom, 0:baris].T.reshape(-1, 2)
    objp[:, :2] = grid * ukuran_kotak_cm
    return objp


def deteksi_pasangan_sudut(daftar_kiri, daftar_kanan, ukuran_board):
    """
    Mendeteksi sudut chessboard pada setiap pasangan gambar kiri dan kanan,
    lalu memperhalus posisinya hingga tingkat sub-piksel memakai cornerSubPix.
    Pasangan yang gagal terdeteksi di salah satu sisi langsung dibuang.
    """
    kriteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    objp = buat_titik_objek(ukuran_board, UKURAN_KOTAK_CM)

    obj_points = []
    img_points_kiri = []
    img_points_kanan = []
    nama_valid = []
    ukuran_gambar = None

    for path_kiri, path_kanan in zip(daftar_kiri, daftar_kanan):
        img_kiri = cv2.imread(path_kiri)
        img_kanan = cv2.imread(path_kanan)
        if img_kiri is None or img_kanan is None:
            continue

        gray_kiri = cv2.cvtColor(img_kiri, cv2.COLOR_BGR2GRAY)
        gray_kanan = cv2.cvtColor(img_kanan, cv2.COLOR_BGR2GRAY)
        ukuran_gambar = (gray_kiri.shape[1], gray_kiri.shape[0])

        flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
        ok_kiri, sudut_kiri = cv2.findChessboardCorners(gray_kiri, ukuran_board, flags)
        ok_kanan, sudut_kanan = cv2.findChessboardCorners(gray_kanan, ukuran_board, flags)

        if ok_kiri and ok_kanan:
            # Perhalus posisi sudut agar estimasi matriks kamera lebih presisi
            sudut_kiri = cv2.cornerSubPix(gray_kiri, sudut_kiri, (11, 11), (-1, -1), kriteria)
            sudut_kanan = cv2.cornerSubPix(gray_kanan, sudut_kanan, (11, 11), (-1, -1), kriteria)

            obj_points.append(objp)
            img_points_kiri.append(sudut_kiri)
            img_points_kanan.append(sudut_kanan)
            nama_valid.append(os.path.basename(path_kiri))
        else:
            print(f"[Dibuang - gagal deteksi] {os.path.basename(path_kiri)} "
                  f"(kiri={ok_kiri}, kanan={ok_kanan})")

    return obj_points, img_points_kiri, img_points_kanan, nama_valid, ukuran_gambar


def hitung_error_per_gambar(obj_points, img_points, rvecs, tvecs, K, D):
    """
    Menghitung error reproyeksi RMS untuk masing-masing gambar.
    Alasan: satu atau dua foto yang agak blur atau miring ekstrem bisa merusak
    hasil kalibrasi keseluruhan sehingga perlu diidentifikasi dan dibuang.
    """
    daftar_error = []
    for objp, imgp, rvec, tvec in zip(obj_points, img_points, rvecs, tvecs):
        proyeksi, _ = cv2.projectPoints(objp, rvec, tvec, K, D)
        selisih = imgp.reshape(-1, 2) - proyeksi.reshape(-1, 2)
        error = float(np.sqrt(np.mean(np.sum(selisih ** 2, axis=1))))
        daftar_error.append(error)
    return daftar_error


def jalankan_kalibrasi(obj_points, img_points_kiri, img_points_kanan, ukuran_gambar):
    """
    Menjalankan kalibrasi tunggal untuk kamera kiri dan kanan, lalu
    kalibrasi stereo dengan CALIB_FIX_INTRINSIC untuk memperoleh R, T, E, F.
    """
    rms_kiri, K1, D1, rvecs1, tvecs1 = cv2.calibrateCamera(
        obj_points, img_points_kiri, ukuran_gambar, None, None
    )
    rms_kanan, K2, D2, rvecs2, tvecs2 = cv2.calibrateCamera(
        obj_points, img_points_kanan, ukuran_gambar, None, None
    )

    err_kiri = hitung_error_per_gambar(obj_points, img_points_kiri, rvecs1, tvecs1, K1, D1)
    err_kanan = hitung_error_per_gambar(obj_points, img_points_kanan, rvecs2, tvecs2, K2, D2)

    kriteria_stereo = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-5)
    rms_stereo, K1, D1, K2, D2, R, T, E, F = cv2.stereoCalibrate(
        obj_points,
        img_points_kiri,
        img_points_kanan,
        K1,
        D1,
        K2,
        D2,
        ukuran_gambar,
        criteria=kriteria_stereo,
        flags=cv2.CALIB_FIX_INTRINSIC,
    )

    return {
        "rms_kiri": rms_kiri,
        "rms_kanan": rms_kanan,
        "rms_stereo": rms_stereo,
        "K1": K1,
        "D1": D1,
        "K2": K2,
        "D2": D2,
        "R": R,
        "T": T,
        "E": E,
        "F": F,
        "err_kiri": err_kiri,
        "err_kanan": err_kanan,
    }


def main():
    """
    Alur utama Fase 1: muat gambar, deteksi sudut, kalibrasi awal, saring gambar
    dengan error reproyeksi tinggi, kalibrasi ulang, lalu simpan ke file .npz.
    """
    daftar_kiri = sorted(glob.glob(os.path.join(FOLDER_KIRI, "*.png")))
    daftar_kanan = sorted(glob.glob(os.path.join(FOLDER_KANAN, "*.png")))

    if len(daftar_kiri) == 0 or len(daftar_kiri) != len(daftar_kanan):
        raise RuntimeError(
            f"Jumlah gambar kiri ({len(daftar_kiri)}) dan kanan ({len(daftar_kanan)}) "
            "harus sama dan tidak boleh kosong."
        )

    print(f"Memproses {len(daftar_kiri)} pasang gambar chessboard...")
    obj_pts, img_kiri, img_kanan, nama_valid, ukuran = deteksi_pasangan_sudut(
        daftar_kiri, daftar_kanan, UKURAN_CHESSBOARD
    )
    print(f"Pasangan terdeteksi utuh di kedua kamera: {len(nama_valid)} dari {len(daftar_kiri)}")

    if len(nama_valid) < 10:
        raise RuntimeError("Pasangan gambar yang terdeteksi terlalu sedikit (< 10).")

    # Kalibrasi tahap awal
    hasil = jalankan_kalibrasi(obj_pts, img_kiri, img_kanan, ukuran)
    print("\n--- HASIL KALIBRASI AWAL ---")
    print(f"RMS Kamera Kiri   : {hasil['rms_kiri']:.4f} piksel")
    print(f"RMS Kamera Kanan  : {hasil['rms_kanan']:.4f} piksel")
    print(f"RMS Stereo        : {hasil['rms_stereo']:.4f} piksel")

    # Saring gambar dengan error tinggi (di atas BATAS_ERROR_PER_GAMBAR)
    indeks_bagus = []
    print("\nError per gambar (piksel):")
    for i, nama in enumerate(nama_valid):
        e_max = max(hasil["err_kiri"][i], hasil["err_kanan"][i])
        status = "OK" if e_max <= BATAS_ERROR_PER_GAMBAR else "BUANG"
        print(f"  {nama:15s} | kiri={hasil['err_kiri'][i]:.4f} | kanan={hasil['err_kanan'][i]:.4f} [{status}]")
        if e_max <= BATAS_ERROR_PER_GAMBAR:
            indeks_bagus.append(i)

    # Ulangi kalibrasi jika ada gambar yang dibuang dan sisa gambar masih cukup (>= 12)
    if 12 <= len(indeks_bagus) < len(nama_valid):
        obj_pts = [obj_pts[i] for i in indeks_bagus]
        img_kiri = [img_kiri[i] for i in indeks_bagus]
        img_kanan = [img_kanan[i] for i in indeks_bagus]
        nama_valid = [nama_valid[i] for i in indeks_bagus]

        hasil = jalankan_kalibrasi(obj_pts, img_kiri, img_kanan, ukuran)
        print(f"\n--- HASIL KALIBRASI SETELAH PENYARINGAN ({len(nama_valid)} pasang) ---")
        print(f"RMS Kamera Kiri   : {hasil['rms_kiri']:.4f} piksel")
        print(f"RMS Kamera Kanan  : {hasil['rms_kanan']:.4f} piksel")
        print(f"RMS Stereo        : {hasil['rms_stereo']:.4f} piksel")

    baseline_cm = float(np.linalg.norm(hasil["T"]))
    print(f"\nBaseline stereo   : {baseline_cm:.3f} cm")
    print(f"Vektor translasi T: {hasil['T'].ravel()} cm")

    os.makedirs(os.path.dirname(FILE_OUTPUT), exist_ok=True)
    np.savez(
        FILE_OUTPUT,
        K1=hasil["K1"],
        D1=hasil["D1"],
        K2=hasil["K2"],
        D2=hasil["D2"],
        R=hasil["R"],
        T=hasil["T"],
        E=hasil["E"],
        F=hasil["F"],
        baseline_cm=baseline_cm,
        ukuran_gambar=np.array(ukuran),
        rms_kiri=hasil["rms_kiri"],
        rms_kanan=hasil["rms_kanan"],
        rms_stereo=hasil["rms_stereo"],
        jumlah_pasangan=len(nama_valid),
    )
    print(f"\nParameter kalibrasi disimpan ke: {FILE_OUTPUT}")


if __name__ == "__main__":
    main()
