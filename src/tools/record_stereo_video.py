"""
Alat bantu opsional untuk merekam pasangan video stereo kiri dan kanan secara
sinkron ke folder videos/ ketika mahasiswa perlu merekam ulang data video.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import cv2

INDEKS_KIRI_DEFAULT = 1
INDEKS_KANAN_DEFAULT = 2
LEBAR_DEFAULT = 1280
TINGGI_DEFAULT = 720
FPS_DEFAULT = 30.0


def _buka_kamera(indeks: int, lebar: int, tinggi: int) -> cv2.VideoCapture:
    """Membuka kamera menggunakan backend DirectShow pada Windows."""
    cap = cv2.VideoCapture(indeks, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(indeks)
    if not cap.isOpened():
        raise RuntimeError(f"Tidak dapat membuka kamera indeks {indeks}.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, lebar)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, tinggi)
    return cap


def rekam_video_stereo(
    out_kiri: str = "videos/rekaman_left.mp4",
    out_kanan: str = "videos/rekaman_right.mp4",
    idx_kiri: int = INDEKS_KIRI_DEFAULT,
    idx_kanan: int = INDEKS_KANAN_DEFAULT,
    lebar: int = LEBAR_DEFAULT,
    tinggi: int = TINGGI_DEFAULT,
    fps: float = FPS_DEFAULT,
) -> None:
    """Merekam video dari kamera kiri dan kanan secara bersamaan."""
    Path(out_kiri).parent.mkdir(parents=True, exist_ok=True)
    Path(out_kanan).parent.mkdir(parents=True, exist_ok=True)

    cap_k = _buka_kamera(idx_kiri, lebar, tinggi)
    cap_kn = _buka_kamera(idx_kanan, lebar, tinggi)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer_k = cv2.VideoWriter(out_kiri, fourcc, fps, (lebar, tinggi))
    writer_kn = cv2.VideoWriter(out_kanan, fourcc, fps, (lebar, tinggi))

    merekam = False
    ditukar = False
    jumlah = 0
    waktu_mulai = 0.0

    try:
        while True:
            ret1, f1 = cap_k.read()
            ret2, f2 = cap_kn.read()
            if not ret1 or not ret2:
                print("Gagal membaca frame dari kamera.")
                break

            fk, fkn = (f2, f1) if ditukar else (f1, f2)
            if merekam:
                writer_k.write(fk)
                writer_kn.write(fkn)
                jumlah += 1

            preview = cv2.resize(cv2.hconcat([fk, fkn]), (1280, 360))
            status = f"REC ({jumlah} frame, {time.time() - waktu_mulai:.1f}s)" if merekam else "SIAP"
            warna = (0, 0, 255) if merekam else (0, 220, 0)
            cv2.putText(preview, f"{status} | [R] Rekam/Stop  [W] Tukar  [Q/Esc] Keluar", (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, warna, 2)
            cv2.imshow("Perekam Stereo Video", preview)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("r"):
                merekam = not merekam
                if merekam and waktu_mulai == 0.0:
                    waktu_mulai = time.time()
            elif key == ord("w"):
                ditukar = not ditukar
            elif key in (ord("q"), 27):
                break
    finally:
        cap_k.release()
        cap_kn.release()
        writer_k.release()
        writer_kn.release()
        cv2.destroyAllWindows()
        print(f"Selesai merekam {jumlah} frame ke {out_kiri} & {out_kanan}.")


def main() -> None:
    """Titik masuk CLI alat perekam video stereo."""
    parser = argparse.ArgumentParser(description="Perekam Video Stereo Kiri/Kanan Sinkron")
    parser.add_argument("--left-out", default="videos/rekaman_left.mp4")
    parser.add_argument("--right-out", default="videos/rekaman_right.mp4")
    parser.add_argument("--left-idx", type=int, default=INDEKS_KIRI_DEFAULT)
    parser.add_argument("--right-idx", type=int, default=INDEKS_KANAN_DEFAULT)
    args = parser.parse_args()
    rekam_video_stereo(args.left_out, args.right_out, args.left_idx, args.right_idx)


if __name__ == "__main__":
    main()
