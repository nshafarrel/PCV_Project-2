"""
Unit test untuk validasi konfigurasi, perhitungan error evaluasi, dan grafik OpenCV.
"""

from __future__ import annotations

from pathlib import Path
import tempfile

from src.config import muat_config
from src.evaluation import hitung_metrik_error
from src.visualization import gambar_grafik_tinggi


def test_validasi_square_size_null() -> None:
    """Memastikan muat_config(butuh_square_size=True) menolak square_size_cm null."""
    cfg = muat_config()
    if cfg["chessboard"]["square_size_cm"] is None:
        try:
            muat_config(butuh_square_size=True)
            raise AssertionError("Seharusnya melempar ValueError saat square_size_cm null")
        except ValueError:
            pass


def test_hitung_metrik_error_dan_grafik() -> None:
    """Menguji rumus error absolut/relatif dan pembuatan grafik PNG murni OpenCV."""
    err = hitung_metrik_error(172.0, 170.0)
    assert abs(err["error_absolut_cm"] - 2.0) < 1e-6
    assert abs(err["error_relatif_persen"] - (200.0 / 170.0)) < 1e-4

    with tempfile.TemporaryDirectory() as tmp:
        out_png = Path(tmp) / "_unit_test_plot.png"
        gambar_grafik_tinggi([0, 1, 2, 3], [169.5, 170.2, None, 170.0], 170.0, str(out_png))
        assert out_png.exists() and out_png.stat().st_size > 1000
