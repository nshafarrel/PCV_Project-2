"""
Titik masuk Command Line Interface (CLI) terpadu untuk seluruh tahapan
Proyek 2 Stereo Camera: calibrate, rectify, measure, evaluate, dan all.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

ROOT_PROYEK = Path(__file__).resolve().parents[1]
if str(ROOT_PROYEK) not in sys.path:
    sys.path.insert(0, str(ROOT_PROYEK))

from src.calibration import kalibrasi_stereo
from src.config import muat_config, siapkan_direktori_output
from src.evaluation import evaluasi
from src.measurement import jalankan_pengukuran_video
from src.rectification import jalankan_rektifikasi_dan_bukti


def _parse_roi(teks: str | None) -> tuple[int, int, int, int] | None:
    """Mengurai string ROI format 'x,y,w,h' menjadi tuple 4 integer."""
    if teks is None:
        return None
    bagian = [p.strip() for p in teks.split(",")]
    if len(bagian) != 4:
        raise ValueError(f"Format ROI harus 'x,y,w,h', nilai diterima: '{teks}'")
    x, y, w, h = [int(v) for v in bagian]
    if w <= 0 or h <= 0:
        raise ValueError(f"Lebar dan tinggi ROI harus > 0, diterima: '{teks}'")
    return (x, y, w, h)


def _terapkan_override_measure(cfg: dict[str, Any], args: argparse.Namespace) -> None:
    """Menerapkan override argumen CLI khusus subcommand measure ke dictionary config."""
    if args.left:
        cfg["paths"]["video_left"] = str(Path(args.left).resolve()) if not Path(args.left).is_absolute() else args.left
        cfg["paths"]["video_sbs"] = None
    if args.right:
        cfg["paths"]["video_right"] = str(Path(args.right).resolve()) if not Path(args.right).is_absolute() else args.right
        cfg["paths"]["video_sbs"] = None
    if args.sbs:
        cfg["paths"]["video_sbs"] = str(Path(args.sbs).resolve()) if not Path(args.sbs).is_absolute() else args.sbs
    if args.start is not None:
        cfg["processing"]["start_frame"] = int(args.start)
    if args.end is not None:
        cfg["processing"]["end_frame"] = int(args.end)
    if args.step is not None:
        cfg["processing"]["step"] = int(args.step)
    if args.no_gui:
        cfg["processing"]["show_gui"] = False


def bangun_parser() -> argparse.ArgumentParser:
    """Membangun parser argumen CLI beserta seluruh subcommand tahapan."""
    parser = argparse.ArgumentParser(
        prog="stereo-measure",
        description="Proyek 2 PCV: Pengukuran Subjek dan Objek dengan Stereo Camera",
    )
    sub = parser.add_subparsers(dest="perintah", required=True)

    p_cal = sub.add_parser("calibrate", help="Tahap 1: Kalibrasi monokular & stereo chessboard")
    p_cal.add_argument("--config", default="config.json", help="Path file config.json")

    p_rect = sub.add_parser("rectify", help="Tahap 2: Stereo rectification dan bukti epipolar")
    p_rect.add_argument("--config", default="config.json", help="Path file config.json")

    p_meas = sub.add_parser("measure", help="Tahap 3-4: Disparity, jarak, dan pengukuran P/L/T video")
    p_meas.add_argument("--config", default="config.json", help="Path file config.json")
    p_meas.add_argument("--left", default=None, help="Override path video kiri")
    p_meas.add_argument("--right", default=None, help="Override path video kanan")
    p_meas.add_argument("--sbs", default=None, help="Override path video side-by-side")
    p_meas.add_argument("--subject-roi", default=None, help="ROI subjek awal 'x,y,w,h'")
    p_meas.add_argument("--object-roi", default=None, help="ROI objek awal 'x,y,w,h'")
    p_meas.add_argument("--start", type=int, default=None, help="Frame awal pemrosesan")
    p_meas.add_argument("--end", type=int, default=None, help="Frame akhir pemrosesan (eksklusif)")
    p_meas.add_argument("--step", type=int, default=None, help="Langkah antar frame")
    p_meas.add_argument("--no-gui", action="store_true", help="Jalankan tanpa menampilkan jendela GUI")

    p_eval = sub.add_parser("evaluate", help="Tahap 5: Evaluasi hasil terhadap ground_truth.json")
    p_eval.add_argument("--config", default="config.json", help="Path file config.json")
    p_eval.add_argument("--ground-truth", default="ground_truth.json", help="Path file ground_truth.json")

    p_all = sub.add_parser("all", help="Jalankan seluruh pipeline: calibrate -> rectify -> measure -> evaluate")
    p_all.add_argument("--config", default="config.json", help="Path file config.json")
    p_all.add_argument("--ground-truth", default="ground_truth.json", help="Path file ground_truth.json")
    p_all.add_argument("--subject-roi", default=None, help="ROI subjek awal 'x,y,w,h'")
    p_all.add_argument("--object-roi", default=None, help="ROI objek awal 'x,y,w,h'")
    p_all.add_argument("--no-gui", action="store_true", help="Jalankan tanpa menampilkan jendela GUI")

    return parser


def main(argv: list[str] | None = None) -> int:
    """Fungsi utama CLI yang menjalankan subcommand terpilih dan mengembalikan exit code."""
    parser = bangun_parser()
    args = parser.parse_args(argv)

    try:
        if args.perintah == "calibrate":
            cfg = muat_config(args.config, butuh_square_size=True)
            siapkan_direktori_output(cfg)
            res = kalibrasi_stereo(cfg)
            print(
                f"Kalibrasi selesai: {res['jumlah_pasangan']} pasangan valid | "
                f"RMS L/R/Stereo = {res['rms_kiri']:.4f}/{res['rms_kanan']:.4f}/{res['rms_stereo']:.4f} px | "
                f"Baseline = {res['baseline_cm']:.2f} cm"
            )

        elif args.perintah == "rectify":
            cfg = muat_config(args.config)
            res = jalankan_rektifikasi_dan_bukti(cfg)
            print(
                f"Rectification selesai ({res['status']}): mean |dy| chessboard = "
                f"{res['chessboard']['mean_dy_px']:.4f} px | laporan: {res['report']}"
            )

        elif args.perintah == "measure":
            cfg = muat_config(args.config)
            _terapkan_override_measure(cfg, args)
            s_roi = _parse_roi(args.subject_roi)
            o_roi = _parse_roi(args.object_roi)
            res = jalankan_pengukuran_video(cfg, subject_roi_cli=s_roi, object_roi_cli=o_roi)
            m = res["metrik"]
            print(
                f"Pengukuran selesai ({res['n_total_frame']} frame, terpotong={res['n_frame_subjek_terpotong']}): "
                f"Tinggi(A)={m['tinggi_metode_a_cm']['median']} cm | "
                f"P={m['panjang_objek_cm']['median']} cm, L={m['lebar_objek_cm']['median']} cm, "
                f"T={m['tinggi_objek_cm']['median']} cm"
            )

        elif args.perintah == "evaluate":
            cfg = muat_config(args.config)
            res = evaluasi(cfg, path_gt=args.ground_truth)
            print(f"Evaluasi selesai. Laporan: {res['report_md']} | Grafik: {res['grafik']}")

        elif args.perintah == "all":
            cfg = muat_config(args.config, butuh_square_size=True)
            if args.no_gui:
                cfg["processing"]["show_gui"] = False
            siapkan_direktori_output(cfg)
            kalibrasi_stereo(cfg)
            jalankan_rektifikasi_dan_bukti(cfg)
            s_roi = _parse_roi(args.subject_roi)
            o_roi = _parse_roi(args.object_roi)
            jalankan_pengukuran_video(cfg, subject_roi_cli=s_roi, object_roi_cli=o_roi)
            res_ev = evaluasi(cfg, path_gt=args.ground_truth)
            print(f"Seluruh pipeline selesai. Laporan akhir: {res_ev['report_md']}")

        return 0

    except (ValueError, FileNotFoundError, IsADirectoryError, RuntimeError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
