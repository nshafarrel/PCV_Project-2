"""
Modul pemuatan dan validasi konfigurasi proyek pengukuran stereo camera.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT_PROYEK = Path(__file__).resolve().parents[1]

KUNCI_WAJIB_CONFIG = (
    "chessboard",
    "paths",
    "calibration",
    "rectification",
    "disparity",
    "subject",
    "object",
    "processing",
    "aggregation",
)

TRACKER_DIDUKUNG = {"MIL", "CSRT", "KCF"}
MODE_SGBM_DIDUKUNG = {"SGBM_3WAY", "SGBM", "HH"}
SUBFOLDER_OUTPUT = ("calibration", "rectification", "disparity", "measurement", "evaluation")


def _resolve_path_proyek(nilai_path: str | None, root: Path) -> str | None:
    """Mengubah path relatif menjadi absolut terhadap root proyek."""
    if nilai_path is None:
        return None
    p = Path(nilai_path)
    if p.is_absolute():
        return str(p)
    return str((root / p).resolve())


def muat_config(path: str = "config.json", butuh_square_size: bool = False) -> dict[str, Any]:
    """
    Membaca file konfigurasi JSON, memvalidasi parameter wajib, dan me-resolve
    seluruh path relatif terhadap root proyek.
    """
    p_cfg = Path(path)
    if not p_cfg.is_absolute():
        p_cfg = ROOT_PROYEK / p_cfg
    if not p_cfg.exists():
        raise FileNotFoundError(f"File konfigurasi tidak ditemukan: {p_cfg}")

    with p_cfg.open("r", encoding="utf-8") as f:
        cfg: dict[str, Any] = json.load(f)

    for kunci in KUNCI_WAJIB_CONFIG:
        if kunci not in cfg:
            raise ValueError(f"Kunci wajib '{kunci}' tidak ditemukan pada {p_cfg}.")

    cb = cfg["chessboard"]
    if int(cb.get("cols", 0)) < 2 or int(cb.get("rows", 0)) < 2:
        raise ValueError("Parameter chessboard cols dan rows harus >= 2.")

    sq = cb.get("square_size_cm")
    if butuh_square_size:
        if sq is None or not isinstance(sq, (int, float)) or float(sq) <= 0.0:
            raise ValueError(
                "chessboard.square_size_cm belum diisi atau <= 0. "
                "Ukur sisi satu kotak chessboard (cm) dengan penggaris/jangka sorong "
                "lalu isi nilainya pada config.json sebelum menjalankan kalibrasi."
            )
    elif sq is not None and (not isinstance(sq, (int, float)) or float(sq) <= 0.0):
        raise ValueError("chessboard.square_size_cm harus null atau angka positif (> 0).")

    disp = cfg["disparity"]
    scale = float(disp.get("scale", 0.0))
    if not (0.0 < scale <= 1.0):
        raise ValueError(f"disparity.scale harus berada pada rentang (0, 1.0], nilai saat ini: {scale}")

    bs = int(disp.get("block_size", 0))
    if bs < 3 or bs % 2 == 0:
        raise ValueError(f"disparity.block_size harus bilangan ganjil >= 3, nilai saat ini: {bs}")

    if float(disp.get("z_min_cm", 0.0)) <= 0.0:
        raise ValueError("disparity.z_min_cm harus > 0.")

    mode_sgbm = str(disp.get("mode", "")).upper()
    if mode_sgbm not in MODE_SGBM_DIDUKUNG:
        raise ValueError(f"disparity.mode '{mode_sgbm}' tidak didukung. Pilih dari {sorted(MODE_SGBM_DIDUKUNG)}.")

    tracker = str(cfg["object"].get("tracker", "")).upper()
    if tracker not in TRACKER_DIDUKUNG:
        raise ValueError(f"object.tracker '{tracker}' tidak didukung. Pilih dari {sorted(TRACKER_DIDUKUNG)}.")

    paths = cfg["paths"]
    for kunci_path in ("calib_left", "calib_right", "video_left", "video_right", "video_sbs", "params_dir", "output_dir"):
        if kunci_path in paths:
            paths[kunci_path] = _resolve_path_proyek(paths[kunci_path], ROOT_PROYEK)

    cfg["_root_dir"] = str(ROOT_PROYEK)
    return cfg


def muat_ground_truth(path: str = "ground_truth.json") -> dict[str, Any]:
    """
    Membaca file ground_truth.json dan memvalidasi kelengkapan ukuran manual
    subjek serta objek dalam satuan cm.
    """
    p_gt = Path(path)
    if not p_gt.is_absolute():
        p_gt = ROOT_PROYEK / p_gt
    if not p_gt.exists():
        raise FileNotFoundError(f"File ground truth tidak ditemukan: {p_gt}")

    with p_gt.open("r", encoding="utf-8") as f:
        gt: dict[str, Any] = json.load(f)

    tinggi_subjek = gt.get("subject_height_cm")
    if tinggi_subjek is None or float(tinggi_subjek) <= 0.0:
        raise ValueError(
            "ground_truth.json: 'subject_height_cm' belum diisi (> 0). "
            "Ukur tinggi badan subjek secara manual (cm) terlebih dahulu."
        )

    jarak_subjek = gt.get("subject_distance_cm")
    if jarak_subjek is not None and float(jarak_subjek) <= 0.0:
        raise ValueError("ground_truth.json: 'subject_distance_cm' harus null atau > 0.")

    obj = gt.get("object")
    if not isinstance(obj, dict):
        raise ValueError("ground_truth.json harus memiliki objek JSON 'object'.")

    tinggi_obj = obj.get("tinggi_cm")
    if tinggi_obj is None or float(tinggi_obj) <= 0.0:
        raise ValueError(
            "ground_truth.json: 'object.tinggi_cm' belum diisi (> 0). "
            "Ukur tinggi objek secara manual (cm) sebelum evaluasi."
        )
    for field in ("panjang_cm", "lebar_cm"):
        val = obj.get(field)
        if val is not None and float(val) <= 0.0:
            raise ValueError(f"ground_truth.json: 'object.{field}' harus null atau > 0.")

    return gt


def siapkan_direktori_output(cfg: dict[str, Any]) -> None:
    """Membuat direktori params dan seluruh sub-folder output yang diperlukan."""
    Path(cfg["paths"]["params_dir"]).mkdir(parents=True, exist_ok=True)
    out_root = Path(cfg["paths"]["output_dir"])
    out_root.mkdir(parents=True, exist_ok=True)
    for sub in SUBFOLDER_OUTPUT:
        (out_root / sub).mkdir(parents=True, exist_ok=True)
