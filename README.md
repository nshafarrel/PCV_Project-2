# PROYEK 2 - PENGUKURAN SUBJEK DAN OBJEK DENGAN STEREO CAMERA

Library yang Digunakan: Python, OpenCV, NumPy 

---

Proyek ini bertujuan membuat program komputer yang dapat mengukur tinggi badan subjek dan objek dalam satuan sentimeter (cm) hanya dari rekaman video menggunakan stereo camera.

---

## Timeline Pengerjaan
- **04 Desember 2026:** Mencoba stereo camera dan berhasil mendeteksi subjek dan objek (belum akurat)
- **05 Desember 2026:** Melakukan beberapa kali kalibrasi ulang namun kesulitan mendeteksi subjek dan objek yang sesuai, dan tidak juga mendapatkan hasil yang lebih baik
- **06 Desember 2026:** Melakukan kalibrasi ulang lagi dan mendapatkan hasil pengukuran subjek dan objek yang memuaskan
- **07 Desember 2026:** Merapihkan kode dan membuat dokumentasi

---

## Cuplikan Hasil & Video Rekaman Pengukuran

- Tinggi asli subjek: 175cm
- Tinggi asli objek: 23.5cm

Berikut cuplikan hasil pengukuran langsung pada video rekaman (garis biru untuk tinggi subjek, garis hijau untuk tinggi objek, dan pojok kanan atas menampilkan peta kedalaman warna):

![Cuplikan Hasil Pengukuran Stereo Camera](output/measurement/preview_pengukuran.png)

- **Video Rekaman Hasil Pengukuran (MP4):** [output/measurement/annotated.mp4](output/measurement/annotated.mp4)
- **Data Pengukuran Tiap Frame (CSV):** [output/measurement/per_frame.csv](output/measurement/per_frame.csv)
- **Ringkasan Nilai Akhir (JSON):** [output/measurement/summary.json](output/measurement/summary.json)

---

## Ringkasan 5 Tahapan Pengerjaan

### 1. Kalibrasi Kamera (Menggunakan Papan Catur)
Sebelum bisa mengukur benda secara akurat, kamera kiri dan kanan harus "dikenalkan" dengan ukuran dunia nyata menggunakan papan catur (*chessboard*) yang ukuran kotaknya diketahui. Program mendeteksi 54 titik sudut bagian dalam papan catur ($9 \times 6$) dari berbagai posisi dan kemiringan untuk mengetahui kelengkungan lensa serta jarak fisik antar kedua lensa (*baseline*).

- **Hasil kalibrasi tersimpan di:** [`params/stereo_calib.npz`](params/stereo_calib.npz), [`params/stereo_calib.yaml`](params/stereo_calib.yaml), dan [`params/calibration_report.txt`](params/calibration_report.txt).
- **Jarak antar lensa (*baseline*):** `10.73 cm`.

![Contoh Deteksi Sudut Papan Catur](output/calibration/corners_calib_10.png)

---

### 2. Penyejajaran Gambar (*Rectification*)

- **Bukti hasil pengujian ([`output/rectification/rectification_report.txt`](output/rectification/rectification_report.txt)):**
  - Rata-rata selisih ketinggian baris pada 540 titik sudut papan catur hanya **`0.38 piksel`** (sangat sejajar, target `< 1.0 piksel`).
  - Pada pencocokan titik fitur otomatis di frame video, hampir **80%** titik sejajar dalam batas `1.5 piksel` (median selisih `0.92 piksel`).

![Perbandingan Sebelum dan Sesudah Penyejajaran](output/rectification/before_after.png)

![Bukti Titik Sama Sejajar Secara Horizontal pada Video](output/rectification/orb_matches.png)

---

### 3. Menghitung Pergeseran (*Disparity*) dan Jarak
Setelah kedua gambar sejajar, program membandingkan gambar kiri dan kanan untuk mencari seberapa jauh setiap bagian gambar bergeser (*disparity*). Semakin terang/merah warnanya, semakin dekat benda tersebut ke kamera; semakin gelap/biru, semakin jauh.

Dari nilai pergeseran tersebut, jarak benda dari kamera ($Z$) dihitung dengan rumus sederhana:

$$\text{Jarak } (Z) = \frac{\text{Panjang Fokus Kamera } (f) \times \text{Jarak Antar Lensa } (B)}{\text{Pergeseran Piksel } (d)}$$

| Peta Pergeseran (*Disparity Map*) | Peta Jarak (*Depth Map*) |
| :---: | :---: |
| ![Disparity Map](output/disparity/disparity_color.png) | ![Depth Map](output/disparity/depth_map.png) |

---

### 4. Pengukuran Tinggi Subjek & Objek dalam Video
Pada program utama (`src/main.py measure`), pengguna memutar video rekaman lalu menekan **`Spasi`** untuk menjeda (*pause*) video pada saat seluruh tubuh dan benda terlihat jelas:
1. Pengguna menekan **`S`** lalu menarik garis manual dari **ujung kaki sampai ujung kepala** subjek.
2. Pengguna menekan **`O`** lalu menarik garis manual dari **bawah sampai atas** objek (kaleng biskuit).
3. Saat tombol **`Spasi`** ditekan lagi (*unpause*), program secara otomatis melacak posisi kedua garis tersebut mengikuti gerakan orang dan benda di sepanjang video (termasuk saat berjalan mendekat ke kamera), mengukur tinggi serta jaraknya pada tiap frame, dan langsung merekam video beserta tampilannya ke `output/measurement/annotated.mp4`.
4. Untuk mendapatkan satu angka akhir yang stabil, program mengambil nilai tengah (**median**) dari seluruh frame yang valid dan membuang angka lonjakan yang tidak wajar.

---

### 5. Evaluasi: Hasil Program vs Ukuran Asli Manual
Hasil akhir dari program dibandingkan dengan ukuran asli yang diukur langsung menggunakan meteran dan penggaris (`ground_truth.json`):

| Yang Diukur | Ukuran Asli (Manual) | Hasil Program (Median ± Sebaran) | Selisih (Error Absolut) | Persentase Error |
| :--- | :---: | :---: | :---: | :---: |
| **Tinggi Subjek (Orang)** | **175.00 cm** | **175.40 ± 1.39 cm** *(112 frame valid)* | 0.40 cm | **0.23%** |
| **Tinggi Objek (Kaleng Khong Guan)** | **23.50 cm** | **24.10 ± 0.30 cm** *(100 frame valid)* | 0.60 cm | **2.55%** |

![Grafik Perbandingan Tinggi Subjek Per Frame vs Ukuran Asli](output/evaluation/height_over_frames.png)

- Laporan evaluasi lengkap tersimpan di: [`output/evaluation/evaluation_report.md`](output/evaluation/evaluation_report.md) dan [`output/evaluation/evaluation.csv`](output/evaluation/evaluation.csv).

**Mengapa masih ada sedikit selisih (`~0.2%` – `2.6%`)?**
1. **Jarak yang cukup jauh:** Semakin jauh posisi berdiri dari kamera, pergeseran 1 piksel saja di layar sudah mewakili perubahan jarak beberapa sentimeter di dunia nyata.
2. **Gerakan saat berjalan:** Ketika orang melangkah maju, postur tubuh sedikit naik-turun dan pakaian/rambut yang bergerak memengaruhi batas ujung garis beberapa piksel.
3. **Kemiringan benda:** Saat kaleng sedikit miring atau sebagian tertutup jari tangan, panjang yang tampak di kamera sedikit berubah.

---

## Struktur Folder Proyek

```text
PCV_Project-2/
├── config.json                      # Pusat pengaturan kamera, video, dan parameter program
├── ground_truth.json                # Catatan ukuran asli hasil meteran/penggaris
├── README.md                        # Laporan proyek & panduan penggunaan (dokumen ini)
├── calib_images/                    # Foto-foto papan catur dari kamera kiri & kanan
├── videos/                          # Video rekaman mentah kamera kiri & kanan
├── params/                          # Hasil kalibrasi kamera (stereo_calib.npz, .yaml, laporan)
├── output/
│   ├── calibration/                 # Bukti deteksi sudut papan catur
│   ├── rectification/               # Bukti penyejajaran gambar (before_after, orb_matches, laporan)
│   ├── disparity/                   # Gambar peta pergeseran & peta jarak
│   ├── measurement/                 # Video hasil (annotated.mp4), cuplikan gambar, CSV, summary.json
│   └── evaluation/                  # Grafik perbandingan & laporan evaluasi error
├── src/
│   ├── main.py                      # Pintu masuk utama program (CLI)
│   ├── config.py                    # Pembaca & pemeriksa file pengaturan
│   ├── stereo_io.py                 # Pembaca video kiri-kanan & penulis video hasil
│   ├── calibration.py               # Kode Tahap 1: Kalibrasi kamera
│   ├── rectification.py             # Kode Tahap 2: Penyejajaran gambar & pembuktian
│   ├── disparity_depth.py           # Kode Tahap 3: Hitung pergeseran & jarak
│   ├── segmentation.py              # Pelacak garis otomatis & pemisahan subjek/objek
│   ├── measurement.py               # Kode Tahap 4: Pengukuran tiap frame & nilai akhir
│   ├── evaluation.py                # Kode Tahap 5: Pembandingan dengan ukuran asli
│   ├── visualization.py             # Penggambar garis, label, peta warna, dan grafik
│   └── tools/                       # Alat bantu rekam foto kalibrasi & video stereo
└── tests/                           # Pengujian otomatis & pemeriksa kepatuhan pustaka
```

---

## Cara Menjalankan Program

Pastikan **Python 3.10+**, **OpenCV** (`opencv-contrib-python`), dan **NumPy** sudah terpasang. Semua perintah dijalankan dari folder utama proyek:

1. **(Opsional) Rekam video baru atau foto kalibrasi:**
   ```bash
   python src/tools/record_stereo_video.py
   python src/tools/capture_calib_pairs.py
   ```
2. **Jalankan Kalibrasi & Pembuktian Penyejajaran:**
   ```bash
   python src/main.py calibrate
   python src/main.py rectify
   ```
3. **Jalankan Pengukuran pada Video & Rekam Hasilnya:**
   ```bash
   python src/main.py measure
   ```
   - Tekan **`Spasi`** untuk *pause/lanjut*.
   - Tekan **`S`** untuk menarik garis dari kaki ke kepala **Subjek** (`Enter` untuk konfirmasi).
   - Tekan **`O`** untuk menarik garis dari bawah ke atas **Objek** (`Enter` untuk konfirmasi).
   - Tekan **`R`** untuk menyalakan/mematikan perekaman (`REC ON` aktif otomatis sejak awal).
   - Tekan **`Q`** untuk keluar dan menyimpan `output/measurement/annotated.mp4`.
4. **Jalankan Evaluasi terhadap Ukuran Asli:**
   ```bash
   python src/main.py evaluate
   ```
5. **Jalankan Pengujian Otomatis (memastikan semua fungsi bekerja & hanya memakai OpenCV/NumPy):**
   ```bash
   python tests/run_all.py
   ```
