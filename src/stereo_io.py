"""
Modul I/O video stereo: membaca pasangan video terpisah (kiri/kanan) maupun
satu video side-by-side (SBS), memeriksa sinkronisasi, dan menulis video keluaran.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def _buka_capture(path_video: str) -> cv2.VideoCapture:
    """Membuka file video dan memvalidasi keberadaannya."""
    p = Path(path_video)
    if not p.exists():
        raise FileNotFoundError(f"File video tidak ditemukan: {p}")
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        raise RuntimeError(f"Gagal membuka file video: {p}")
    return cap


def info_video_stereo(cfg: dict[str, Any]) -> dict[str, Any]:
    """
    Memeriksa sumber video stereo pada konfigurasi dan mengembalikan metadata:
    fps, jumlah_frame, ukuran_frame (lebar, tinggi) satu sisi, dan mode ('dual'/'sbs').
    """
    paths = cfg["paths"]
    video_sbs = paths.get("video_sbs")

    if video_sbs:
        cap = _buka_capture(video_sbs)
        try:
            lebar_penuh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            tinggi = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
            jumlah = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if lebar_penuh % 2 != 0:
                raise ValueError(f"Lebar video SBS ({lebar_penuh}) harus genap agar dapat dibelah dua.")
            return {
                "fps": fps,
                "jumlah_frame": jumlah,
                "ukuran_frame": (lebar_penuh // 2, tinggi),
                "mode": "sbs",
            }
        finally:
            cap.release()

    video_kiri = paths.get("video_left")
    video_kanan = paths.get("video_right")
    if not video_kiri or not video_kanan:
        raise ValueError("paths.video_left dan paths.video_right wajib diisi jika paths.video_sbs bernilai null.")

    cap_k = _buka_capture(video_kiri)
    cap_kn = _buka_capture(video_kanan)
    try:
        lk, tk = int(cap_k.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap_k.get(cv2.CAP_PROP_FRAME_HEIGHT))
        lkn, tkn = int(cap_kn.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap_kn.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if (lk, tk) != (lkn, tkn):
            raise ValueError(
                f"Resolusi video kiri ({lk}x{tk}) berbeda dengan video kanan ({lkn}x{tkn})."
            )

        nk = int(cap_k.get(cv2.CAP_PROP_FRAME_COUNT))
        nkn = int(cap_kn.get(cv2.CAP_PROP_FRAME_COUNT))
        if nk != nkn:
            logger.warning(
                "Jumlah frame video kiri (%d) berbeda dengan kanan (%d); memakai minimum (%d).",
                nk,
                nkn,
                min(nk, nkn),
            )

        fps_k = float(cap_k.get(cv2.CAP_PROP_FPS)) or 30.0
        return {
            "fps": fps_k,
            "jumlah_frame": min(nk, nkn),
            "ukuran_frame": (lk, tk),
            "mode": "dual",
        }
    finally:
        cap_k.release()
        cap_kn.release()


def baca_pasangan_frame(
    cfg: dict[str, Any],
    start_frame: int | None = None,
    end_frame: int | None = None,
    step: int | None = None,
) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """
    Generator pembaca pasangan frame video stereo (indeks_frame, frame_kiri, frame_kanan).
    Mendukung mode dua file terpisah maupun satu file side-by-side (SBS).
    """
    proc = cfg["processing"]
    awal = int(proc["start_frame"] if start_frame is None else start_frame)
    akhir_cfg = proc["end_frame"] if end_frame is None else end_frame
    langkah = max(1, int(proc["step"] if step is None else step))

    info = info_video_stereo(cfg)
    total = int(info["jumlah_frame"])
    batas_akhir = total if akhir_cfg is None else min(total, int(akhir_cfg))
    if awal < 0 or awal >= batas_akhir:
        return

    paths = cfg["paths"]
    if info["mode"] == "sbs":
        cap = _buka_capture(paths["video_sbs"])
        try:
            if awal > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, awal)
            idx = awal
            while idx < batas_akhir:
                ret, frame = cap.read()
                if not ret:
                    break
                if (idx - awal) % langkah == 0:
                    tengah = frame.shape[1] // 2
                    yield idx, frame[:, :tengah].copy(), frame[:, tengah:].copy()
                idx += 1
        finally:
            cap.release()
        return

    cap_k = _buka_capture(paths["video_left"])
    cap_kn = _buka_capture(paths["video_right"])
    try:
        if awal > 0:
            cap_k.set(cv2.CAP_PROP_POS_FRAMES, awal)
            cap_kn.set(cv2.CAP_PROP_POS_FRAMES, awal)
        idx = awal
        while idx < batas_akhir:
            ret_k, fk = cap_k.read()
            ret_kn, fkn = cap_kn.read()
            if not ret_k or not ret_kn:
                break
            if (idx - awal) % langkah == 0:
                yield idx, fk, fkn
            idx += 1
    finally:
        cap_k.release()
        cap_kn.release()


def buat_penulis_video(path_keluaran: str, fps: float, ukuran_frame: tuple[int, int]) -> cv2.VideoWriter:
    """
    Membuat cv2.VideoWriter dengan codec mp4v dan memverifikasi penulis terbuka.
    """
    p = Path(path_keluaran)
    p.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(p), fourcc, float(fps), (int(ukuran_frame[0]), int(ukuran_frame[1])))
    if not writer.isOpened():
        raise RuntimeError(f"Gagal menginisialisasi VideoWriter ke: {p}")
    return writer
