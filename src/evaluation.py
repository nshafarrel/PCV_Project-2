"""
Modul Tahap 5: Evaluasi kuantitatif hasil pengukuran stereo terhadap ukuran manual
pada ground_truth.json serta pembuatan laporan Markdown, CSV, dan grafik OpenCV.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from src.config import muat_ground_truth, siapkan_direktori_output
from src.visualization import gambar_grafik_tinggi


def hitung_metrik_error(ukur: float | None, gt: float | None) -> dict[str, float | None]:
    """
    Menghitung error absolut (cm) dan error relatif (%) antara nilai terukur
    dan nilai ground truth manual.
    """
    if ukur is None or gt is None or float(gt) <= 0.0:
        return {
            "nilai_ukur_cm": None if ukur is None else float(ukur),
            "ground_truth_cm": None if gt is None else float(gt),
            "error_absolut_cm": None,
            "error_relatif_persen": None,
        }
    err_abs = abs(float(ukur) - float(gt))
    err_rel = (err_abs / float(gt)) * 100.0
    return {
        "nilai_ukur_cm": float(ukur),
        "ground_truth_cm": float(gt),
        "error_absolut_cm": err_abs,
        "error_relatif_persen": err_rel,
    }


def _baca_seri_tinggi_csv(path_csv: Path) -> tuple[list[int], list[float | None]]:
    """Membaca daftar nomor frame dan tinggi Metode A dari per_frame.csv."""
    frames: list[int] = []
    tinggi_a: list[float | None] = []
    with path_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            frames.append(int(row["frame"]))
            val = row.get("tinggi_metode_a_cm", "").strip()
            valid = row.get("valid_subjek") == "1" and row.get("terpotong") == "0"
            tinggi_a.append(float(val) if (val and valid) else None)
    return frames, tinggi_a


def evaluasi(cfg: dict[str, Any], path_gt: str = "ground_truth.json") -> dict[str, Any]:
    """
    Membandingkan summary.json terhadap ground_truth.json, menyimpan grafik
    height_over_frames.png, evaluation.csv, dan evaluation_report.md.
    """
    siapkan_direktori_output(cfg)
    out_dir = Path(cfg["paths"]["output_dir"])
    meas_dir = out_dir / "measurement"
    eval_dir = out_dir / "evaluation"

    path_summary = meas_dir / "summary.json"
    path_csv = meas_dir / "per_frame.csv"
    if not path_summary.exists() or not path_csv.exists():
        raise FileNotFoundError(
            "File hasil pengukuran (summary.json / per_frame.csv) tidak ditemukan. "
            "Jalankan perintah 'measure' terlebih dahulu."
        )

    summary = json.loads(path_summary.read_text(encoding="utf-8"))
    gt = muat_ground_truth(path_gt)
    metrik = summary["metrik"]

    daftar_uji = [
        ("Tinggi Subjek (Metode A)", "tinggi_metode_a_cm", float(gt["subject_height_cm"])),
    ]
    if metrik.get("tinggi_metode_b_cm", {}).get("median") is not None:
        daftar_uji.append(("Tinggi Subjek (Metode B)", "tinggi_metode_b_cm", float(gt["subject_height_cm"])))
    if gt["object"].get("panjang_cm") is not None:
        daftar_uji.append(("Panjang Objek", "panjang_objek_cm", float(gt["object"]["panjang_cm"])))
    if gt["object"].get("lebar_cm") is not None:
        daftar_uji.append(("Lebar Objek", "lebar_objek_cm", float(gt["object"]["lebar_cm"])))
    daftar_uji.append(("Tinggi Objek", "tinggi_objek_cm", float(gt["object"]["tinggi_cm"])))
    if gt.get("subject_distance_cm") is not None:
        daftar_uji.append(("Jarak Subjek", "z_subjek_cm", float(gt["subject_distance_cm"])))

    baris_eval: list[dict[str, Any]] = []
    for label, kunci, gt_val in daftar_uji:
        stat = metrik.get(kunci, {})
        ukur = stat.get("median")
        err = hitung_metrik_error(ukur, gt_val)
        baris_eval.append({
            "besaran": label,
            "kunci": kunci,
            "ground_truth_cm": gt_val,
            "nilai_ukur_cm": ukur,
            "std_cm": stat.get("std"),
            "iqr_cm": stat.get("iqr"),
            "n_valid": stat.get("n_valid", 0),
            "error_absolut_cm": err["error_absolut_cm"],
            "error_relatif_persen": err["error_relatif_persen"],
        })

    # Simpan grafik tinggi per frame vs Ground Truth
    frames, seri_tinggi = _baca_seri_tinggi_csv(path_csv)
    path_grafik = eval_dir / "height_over_frames.png"
    gambar_grafik_tinggi(frames, seri_tinggi, float(gt["subject_height_cm"]), str(path_grafik))

    # Simpan evaluation.csv
    path_eval_csv = eval_dir / "evaluation.csv"
    with path_eval_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "besaran",
            "ground_truth_cm",
            "hasil_program_median_cm",
            "std_cm",
            "iqr_cm",
            "n_valid",
            "error_absolut_cm",
            "error_relatif_persen",
        ])
        for b in baris_eval:
            w.writerow([
                b["besaran"],
                f"{b['ground_truth_cm']:.2f}",
                f"{b['nilai_ukur_cm']:.2f}" if b["nilai_ukur_cm"] is not None else "",
                f"{b['std_cm']:.2f}" if b["std_cm"] is not None else "",
                f"{b['iqr_cm']:.2f}" if b["iqr_cm"] is not None else "",
                b["n_valid"],
                f"{b['error_absolut_cm']:.2f}" if b["error_absolut_cm"] is not None else "",
                f"{b['error_relatif_persen']:.2f}" if b["error_relatif_persen"] is not None else "",
            ])

    # Susun evaluation_report.md
    md: list[str] = [
        "# Laporan Evaluasi Pengukuran Stereo Camera (Tahap 5)",
        "",
        f"**Objek yang Diukur:** {gt['object'].get('name', '-')}",
        f"**Total Frame Diproses:** {summary['n_total_frame']} (Frame Subjek Terpotong: {summary['n_frame_subjek_terpotong']})",
        "",
        "## 1. Perbandingan Hasil Program vs Ground Truth Manual",
        "",
        "| Besaran | Ground Truth (cm) | Hasil Program Median ± Std (cm) | n_valid | Error Absolut (cm) | Error Relatif (%) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for b in baris_eval:
        ukur_str = (
            f"{b['nilai_ukur_cm']:.2f} ± {b['std_cm']:.2f}"
            if b["nilai_ukur_cm"] is not None and b["std_cm"] is not None
            else "N/A"
        )
        ea_str = f"{b['error_absolut_cm']:.2f}" if b["error_absolut_cm"] is not None else "N/A"
        er_str = f"{b['error_relatif_persen']:.2f}%" if b["error_relatif_persen"] is not None else "N/A"
        md.append(
            f"| {b['besaran']} | {b['ground_truth_cm']:.2f} | {ukur_str} | {b['n_valid']} | {ea_str} | {er_str} |"
        )

    res_s = summary.get("resolusi_kedalaman_subjek_cm")
    res_o = summary.get("resolusi_kedalaman_objek_cm")
    md.extend([
        "",
        "## 2. Catatan Resolusi Kedalaman & Keterbatasan",
        "",
        f"- Resolusi kedalaman pada jarak subjek: **{f'{res_s:.2f} cm/px' if res_s else 'N/A'}**",
        f"- Resolusi kedalaman pada jarak objek: **{f'{res_o:.2f} cm/px' if res_o else 'N/A'}**",
    ])
    for cat in summary.get("catatan_keterbatasan", []):
        md.append(f"- {cat}")

    md.extend([
        "",
        "## 3. Analisis Sumber Error",
        "",
        "1. **Kalibrasi & Skala Chessboard:** Ketepatan ukuran sisi kotak (`square_size_cm`) memengaruhi seluruh skala translasi $T$, baseline $B$, jarak $Z$, serta ukuran cm secara linear.",
        r"2. **Kuantisasi Disparity ($\Delta Z$):** Karena $\Delta Z \approx Z^2 / (f \cdot B)$, benda tipis (misal ketebalan HP $< 1\text{ cm}$) pada jarak $2\text{–}3\text{ m}$ berada di bawah resolusi kedalaman per 1 piksel disparity.",
        r"3. **Segmentasi Tepi, Rambut, & Alas Kaki:** Bayangan di lantai atau tepi rambut dapat menggeser batas vertikal $y_{\text{top}}/y_{\text{bot}}$ beberapa piksel; hal ini dimitigasi dengan bidang lantai RANSAC dan agregasi MAD.",
        "4. **Pose & Oklusi Objek:** Dimensi yang terlihat kamera bergantung pada orientasi objek terhadap bidang citra serta bagian yang tertutup jari/tangan pemegang.",
        "5. **Sinkronisasi Frame:** Pergerakan cepat dapat menimbulkan sedikit ketidakcocokan posisi antar lensa jika kamera tidak memiliki *hardware genlock*.",
        "",
        f"Grafik tren per frame tersimpan di: `{path_grafik.name}`",
    ])

    path_md = eval_dir / "evaluation_report.md"
    path_md.write_text("\n".join(md), encoding="utf-8")

    return {
        "evaluasi": baris_eval,
        "report_md": str(path_md),
        "report_csv": str(path_eval_csv),
        "grafik": str(path_grafik),
    }
