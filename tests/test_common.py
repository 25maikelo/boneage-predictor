"""src/utils/common.py da lo mismo que las copias que reemplazó (T14), leídas del commit anterior.

Lo que necesita TensorFlow corre solo con BONEAGE_PRUEBAS_TF=1 (importarlo tarda minutos en el clúster).
"""
import ast
import os
from types import SimpleNamespace

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from src.utils import common
from tests.conftest import git_show

ANTES = "feaf2e5"
COPIAS = ["07_validation", "08_mex_validation", "10_age_range_analysis"]
ORDEN = ["pinky", "middle", "thumb", "wrist"]
IMG = np.random.default_rng(0).integers(0, 256, (150, 110), dtype=np.uint8)


def viejo(script, **extra):
    """Las funciones de un script tal como estaban antes, sin ejecutar el resto (importa TensorFlow)."""
    arbol = ast.parse(git_show(ANTES, f"src/{script}.py"))
    arbol.body = [n for n in arbol.body if isinstance(n, ast.FunctionDef) and n.name != "main"]
    espacio = {"cv2": cv2, "np": np, "pd": pd, "plt": plt, "os": os, **extra}
    exec(compile(arbol, script, "exec"), espacio)  # noqa: S102 (código propio, de un commit fijo)
    return espacio


class Segmentador:
    """Cuatro bandas con ruido; sin la muñeca si `falta`."""
    def __init__(self, falta):
        self.falta = falta

    def predict(self, x, verbose=0):
        clases = np.random.default_rng(1).random((1, 224, 224, 5)) * 0.3
        for c in range(1, 4 if self.falta else 5):
            clases[0, 40 * c:40 * c + 30, 30 * c:30 * c + 60, c] += 1
        clases[..., 0] += 0.5
        clases[..., 4] -= 9 * self.falta
        return clases


@pytest.mark.parametrize("script", COPIAS)
@pytest.mark.parametrize("modo", ["spatial", "cropped"])
@pytest.mark.parametrize("falta", [False, True])
def test_segmentacion(script, modo, falta):
    cfg = SimpleNamespace(SEGMENT_MODE=modo, SEGMENT_CROP_PADDING=0.2)
    esperado = viejo(script)["get_segments"](IMG, Segmentador(falta), ORDEN, cfg)
    nuevo = common.get_segments(IMG, Segmentador(falta), ORDEN, cfg)
    assert list(nuevo) == list(esperado) and all(np.array_equal(nuevo[k], esperado[k]) for k in ORDEN)
    assert bool(nuevo["wrist"].any()) is not falta


@pytest.mark.parametrize("script", COPIAS)
def test_edades_y_normalizacion(script):
    v = viejo(script)
    edad = v.get("parse_age_to_months") or v["_parse_age_to_months"]
    for x in (5, 20, 21, 130.5, "7", "7,6", '"10,11"', "150", "a", "1,2,3", "x,1", None, np.nan, ""):
        np.testing.assert_equal(common.parse_age_to_months(x), edad(x))
    assert np.array_equal(common.normalize_image(IMG), v["normalize_image"](IMG))


@pytest.mark.parametrize("script", ["07_validation", "08_mex_validation", "09_performance_analysis"])
def test_mapa_de_calor_superpuesto(script):
    base, calor = cv2.cvtColor(IMG, cv2.COLOR_GRAY2BGR), IMG.astype(np.float32) / 255
    assert np.array_equal(common.overlay_masked(base, calor), viejo(script)["overlay_masked"](base, calor))


@pytest.mark.skipif(os.environ.get("BONEAGE_PRUEBAS_TF") != "1", reason="lenta: BONEAGE_PRUEBAS_TF=1")
def test_modelos_optimizador_y_saliencia(tmp_path):
    import tensorflow as tf
    from src.utils.losses import LOSS_MAP, dynamic_attention_loss

    x = tf.random.stateless_uniform((1, 8, 8, 3), (1, 2))
    for i, nombre in enumerate([*ORDEN[:3], "fusion"]):  # falta la muñeca
        m = tf.keras.Sequential([tf.keras.layers.Flatten(input_shape=(8, 8, 3)), tf.keras.layers.Dense(1)])
        m.compile("adam", "mae")
        m.save(tmp_path / "models" / f"{nombre}_model{'.keras' if i == 2 else ''}")
    m.save(tmp_path / "seg.h5")
    cfg = SimpleNamespace(SEGMENTS_ORDER=ORDEN, OPTIMIZER_CHOICE="sgd", LEARNING_RATE=0.01, LOSS_FUNCTION_NAME="mae")
    regiones, fusion = common.load_prediction_models(cfg, tmp_path)
    assert list(regiones) == ORDEN[:3] and common.load_prediction_models(cfg, tmp_path, regiones=False)[0] == {}
    v = viejo("07_validation", tf=tf, load_model=tf.keras.models.load_model, LOSS_MAP=LOSS_MAP,
              dynamic_attention_loss=dynamic_attention_loss)
    for seg, modelo in [*regiones.items(), ("fusion", fusion)]:
        previo = tf.keras.models.load_model(v["_resolve_model_path"](str(tmp_path / "models" / f"{seg}_model")))
        assert np.array_equal(modelo(x), previo(x))
        assert np.array_equal(common.compute_saliency_map(modelo, [x]), v["compute_saliency_map"](previo, [x]))
    for script in ("06_training", *COPIAS, "09_performance_analysis"):
        for nombre in ("sgd", "adam", "otro"):
            esperado = viejo(script, tf=tf)["get_optimizer"](nombre, 0.01).get_config()
            assert common.get_optimizer(nombre, 0.01).get_config() == esperado
    with pytest.raises(OSError):
        common.load_prediction_models(cfg, tmp_path / "nada")
