"""Pruebas de scripts/check_project.py (ficha T11): un caso por regla, uno limpio y las excepciones."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import check_project as cp

PREPROC = {"CLAHE_CLIP_LIMIT", "GAUSSIAN_BLUR_KERNEL"}


def rules(source, rel="src/ejemplo.py"):
    return [r for _, r, _ in cp.check_python(rel, source, PREPROC)]


def test_codigo_limpio_pasa():
    src = (
        "from config.paths import RAW_IMAGES_DIR\n"
        "from config.preprocessing import CLAHE_CLIP_LIMIT\n"
        "import random\n"
        "x = train_test_split(df, test_size=0.2, random_state=42)\n"
        "y = df.sample(frac=0.5, random_state=42)\n"
        "z = random.sample(items, 3)\n"
        "c = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT)\n"
    )
    assert rules(src) == []


def test_ruta_absoluta():
    assert rules('p = "/lustre/home/user/data"\n') == ["ruta-absoluta"]
    assert rules('p = "C:\\\\datos\\\\img.png"\n') == ["ruta-absoluta"]


def test_ruta_absoluta_en_docstring_no_cuenta():
    assert rules('"""Uso: python /lustre/home/user/script.py"""\n') == []


def test_random_state():
    assert rules("a = train_test_split(df, test_size=0.2)\n") == ["random-state"]
    assert rules("b = df.sample(frac=1)\n") == ["random-state"]


def test_param_preproc_redefinido():
    assert rules("CLAHE_CLIP_LIMIT = 2.0\n") == ["param-preproc"]
    assert rules("CLAHE_CLIP_LIMIT = 2.0\n", rel=cp.PREPROC_CONFIG) == []


def test_param_preproc_clahe_literal():
    assert rules("c = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))\n") == ["param-preproc"]


def test_excepcion_con_motivo():
    assert rules("b = df.sample(frac=1)  # check: ignore[random-state] barajado por época\n") == []


def test_excepcion_sin_motivo_no_cuenta():
    assert rules("b = df.sample(frac=1)  # check: ignore[random-state]\n") == ["random-state"]


def test_excepcion_de_otra_regla_no_cuenta():
    assert rules("b = df.sample(frac=1)  # check: ignore[ruta-absoluta] motivo\n") == ["random-state"]


def test_archivo_en_data_o_models():
    assert [r for _, r, _ in cp.check_file_rules("data/images/raw/1.png")] == ["archivo"]
    assert [r for _, r, _ in cp.check_file_rules("models/x/model.keras")] == ["archivo"]
    assert cp.check_file_rules("models/hand-detector/hand_detector_experiments.pdf") == []


def test_archivo_grande(tmp_path, monkeypatch):
    monkeypatch.setattr(cp, "ROOT", str(tmp_path))
    (tmp_path / "grande.bin").write_bytes(b"0" * (cp.MAX_BYTES + 1))
    (tmp_path / "chico.bin").write_bytes(b"0")
    assert [r for _, r, _ in cp.check_file_rules("grande.bin")] == ["archivo"]
    assert cp.check_file_rules("chico.bin") == []


def test_repositorio_actual_pasa():
    assert cp.main([]) == 0
