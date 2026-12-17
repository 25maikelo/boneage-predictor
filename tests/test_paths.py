"""Pruebas de la elección del segmentador (T25): nunca usa otro en silencio ni lo sobrescribe."""
import hashlib
import os

import pytest

from config import paths

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture
def corridas(tmp_path, monkeypatch):
    for run in ("hand-detector_00", "hand-detector_34", "hand-detector_35"):
        os.makedirs(tmp_path / run / "models")
        (tmp_path / run / "models" / "modelo_segmentacion.h5").write_text(run)
    monkeypatch.setattr(paths, "HAND_DETECTOR_OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(paths, "HAND_DETECTOR_RUN", "hand-detector_34")
    monkeypatch.setattr(paths, "SEGMENTADORES_SHA256", {
        r: hashlib.sha256(r.encode()).hexdigest() for r in ("hand-detector_00", "hand-detector_34")})
    return tmp_path


def test_respeta_la_corrida_pedida(corridas):
    ruta = str(corridas / "hand-detector_00" / "models" / "modelo_segmentacion.h5")
    assert paths.get_segmentation_model_path("hand-detector_00") == ruta
    assert paths.get_segmentation_model_path(ruta) == ruta
    assert "hand-detector_34" in paths.get_segmentation_model_path()  # la activa, no la más nueva


def test_si_falta_no_elige_otra(corridas):
    with pytest.raises(FileNotFoundError):
        paths.get_segmentation_model_path("hand-detector_07")


def test_un_archivo_distinto_o_sin_registrar_detiene_el_proceso(corridas):
    (corridas / "hand-detector_00" / "models" / "modelo_segmentacion.h5").write_text("otros pesos")
    for run in ("hand-detector_00", "hand-detector_35"):
        with pytest.raises(ValueError, match="SEGMENTADORES_SHA256"):
            paths.get_segmentation_model_path(run)


def test_el_entrenador_solo_guarda_en_su_corrida():
    with open(os.path.join(RAIZ, "src", "preprocessing", "01_train_hand_detector.py"), encoding="utf-8") as f:
        texto = f.read()
    assert texto.count("model.save(") == 1 and "model.save(model_path)" in texto
    assert "get_segmentation_model_path" not in texto and "SEGMENTATION_MODEL_PATH" not in texto
