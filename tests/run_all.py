"""
Runner seluruh unit/integration test bebas framework serta audit AST impor
untuk memastikan kepatuhan penuh terhadap batasan OpenCV + NumPy + stdlib.
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path
import sys

ROOT_PROYEK = Path(__file__).resolve().parents[1]
if str(ROOT_PROYEK) not in sys.path:
    sys.path.insert(0, str(ROOT_PROYEK))

MODUL_DIIZINKAN = set(sys.stdlib_module_names) | {"cv2", "numpy", "src", "tests", "__future__"}
MODUL_TES = (
    "tests.test_calibration_rectification",
    "tests.test_disparity_depth",
    "tests.test_segmentation_measurement",
    "tests.test_evaluation_pipeline",
)


def audit_impor_ast() -> list[str]:
    """Memeriksa seluruh pernyataan import pada src/ dan tests/ menggunakan AST."""
    pelanggaran: list[str] = []
    for folder in (ROOT_PROYEK / "src", ROOT_PROYEK / "tests"):
        for py_file in sorted(folder.rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        if top not in MODUL_DIIZINKAN:
                            pelanggaran.append(f"{py_file.relative_to(ROOT_PROYEK)}: import {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    if top not in MODUL_DIIZINKAN:
                        pelanggaran.append(f"{py_file.relative_to(ROOT_PROYEK)}: from {node.module} import ...")
    return pelanggaran


def main() -> int:
    """Menjalankan audit AST impor dan seluruh fungsi test_* pada paket tests/."""
    gagal = 0
    lulus = 0
    dilewati = 0

    print("=== 1. AUDIT AST IMPOR LIBRARY ===")
    pelanggaran = audit_impor_ast()
    if pelanggaran:
        for p in pelanggaran:
            print(f"[FAIL] Impor terlarang ditemukan: {p}")
        gagal += len(pelanggaran)
    else:
        print("[PASS] Seluruh file di src/ dan tests/ hanya memakai cv2, numpy, dan stdlib.")
        lulus += 1

    print("\n=== 2. EKSEKUSI SUITE PENGUJIAN ===")
    for nama_mod in MODUL_TES:
        mod = importlib.import_module(nama_mod)
        for attr in dir(mod):
            if not attr.startswith("test_"):
                continue
            fn = getattr(mod, attr)
            if not callable(fn):
                continue
            label = f"{nama_mod}.{attr}"
            try:
                hasil = fn()
                if isinstance(hasil, str) and hasil.startswith("SKIP"):
                    print(f"[SKIP] {label} -> {hasil}")
                    dilewati += 1
                else:
                    print(f"[PASS] {label}")
                    lulus += 1
            except Exception as exc:
                print(f"[FAIL] {label} -> {type(exc).__name__}: {exc}")
                gagal += 1

    print(f"\nRingkasan: PASS={lulus}, SKIP={dilewati}, FAIL={gagal}")
    return 0 if gagal == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
