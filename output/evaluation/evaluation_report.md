# Laporan Evaluasi Pengukuran Stereo Camera (Tahap 5)

**Objek yang Diukur:** Kaleng Biskuit Khong Guan
**Total Frame Diproses:** 128 (Frame Subjek Terpotong: 0)

## 1. Perbandingan Hasil Program vs Ground Truth Manual

| Besaran | Ground Truth (cm) | Hasil Program Median ± Std (cm) | n_valid | Error Absolut (cm) | Error Relatif (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Tinggi Subjek (Metode A) | 175.00 | 175.40 ± 1.39 | 112 | 0.40 | 0.23% |
| Tinggi Objek | 23.50 | 24.10 ± 0.30 | 100 | 0.60 | 2.55% |

## 2. Catatan Resolusi Kedalaman & Keterbatasan

- Resolusi kedalaman pada jarak subjek: **51.90 cm/px**
- Resolusi kedalaman pada jarak objek: **44.32 cm/px**
- Tinggi/tebal objek terukur (24.10 cm) berada di bawah resolusi kedalaman (44.32 cm/px).

## 3. Analisis Sumber Error

1. **Kalibrasi & Skala Chessboard:** Ketepatan ukuran sisi kotak (`square_size_cm`) memengaruhi seluruh skala translasi $T$, baseline $B$, jarak $Z$, serta ukuran cm secara linear.
2. **Kuantisasi Disparity ($\Delta Z$):** Karena $\Delta Z \approx Z^2 / (f \cdot B)$, benda tipis (misal ketebalan HP $< 1\text{ cm}$) pada jarak $2\text{–}3\text{ m}$ berada di bawah resolusi kedalaman per 1 piksel disparity.
3. **Segmentasi Tepi, Rambut, & Alas Kaki:** Bayangan di lantai atau tepi rambut dapat menggeser batas vertikal $y_{\text{top}}/y_{\text{bot}}$ beberapa piksel; hal ini dimitigasi dengan bidang lantai RANSAC dan agregasi MAD.
4. **Pose & Oklusi Objek:** Dimensi yang terlihat kamera bergantung pada orientasi objek terhadap bidang citra serta bagian yang tertutup jari/tangan pemegang.
5. **Sinkronisasi Frame:** Pergerakan cepat dapat menimbulkan sedikit ketidakcocokan posisi antar lensa jika kamera tidak memiliki *hardware genlock*.

Grafik tren per frame tersimpan di: `height_over_frames.png`