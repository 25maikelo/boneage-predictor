"""src/preprocessing/transforms.py da lo mismo que el código que reemplazó (T16).

El código anterior se lee del commit previo al cambio. 07 importa TensorFlow, así que de él solo se
ejecutan las dos funciones de preprocesamiento.
"""
import ast

import cv2
import numpy as np
import pytest

from src.preprocessing.transforms import VARIANTES
from tests.conftest import git_show, mano

ANTES = "3f3c49a"
rng = np.random.default_rng(0)
RUIDO = cv2.GaussianBlur(rng.integers(0, 256, (220, 260)).astype(np.uint8), (15, 15), 0)
IMAGENES = {
    "inclinada": mano((300, 260), (130, 150), (110, 210), 20),
    "lejos_del_centro": mano((240, 400), (90, 120), (70, 200), 30),
    "alineada": mano((200, 300), (150, 100), (240, 120), 0),
    "oscura": mano((300, 260), (130, 150), (110, 210), 70) // 12,
    "pequena": mano((300, 300), (150, 150), (30, 30), 10),
    "sin_mano": np.full((120, 120), 30, np.uint8),
    "ruido": RUIDO,
    "mano_con_ruido": cv2.addWeighted(mano((220, 260), (130, 110), (90, 150), -25), 0.7, RUIDO, 0.3, 0),
}


@pytest.mark.parametrize("nombre", IMAGENES)
def test_maestria_igual_que_la_copia_de_07(nombre):
    arbol = ast.parse(git_show(ANTES, "src/07_validation.py"))
    arbol.body = [n for n in arbol.body if getattr(n, "name", "") in ("frame_and_zoom", "clahe_equalize")]
    viejo = {"cv2": cv2, "np": np}
    exec(compile(arbol, "07", "exec"), viejo)  # noqa: S102 (código propio, de un commit fijo)
    esperada = viejo["clahe_equalize"](viejo["frame_and_zoom"](IMAGENES[nombre]))
    assert np.array_equal(VARIANTES["maestria"](IMAGENES[nombre]), esperada)


@pytest.mark.parametrize("nombre", IMAGENES)
def test_actual_igual_que_02_y_03(nombre, cargar, recortar):
    img = IMAGENES[nombre]
    r02, r03 = "src/preprocessing/02_frame_and_zoom.py", "src/preprocessing/03_histogram_equalization.py"
    estado, recortada = recortar(cargar(r02, ANTES), img)
    estado_nuevo, recortada_nueva = recortar(cargar(r02), img)
    assert estado == estado_nuevo and np.array_equal(recortada, recortada_nueva)
    assert np.array_equal(VARIANTES["actual"](img), cargar(r03, ANTES).ecualizacion_clahe(recortada))


def test_las_variantes_son_distintas():
    assert not np.array_equal(VARIANTES["actual"](IMAGENES["ruido"]), VARIANTES["maestria"](IMAGENES["ruido"]))
