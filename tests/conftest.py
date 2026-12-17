"""Utilidades de las pruebas del preprocesamiento (T13).

Los scripts del pipeline empiezan con un número (`02_…`), así que se cargan por ruta con importlib.
`cargar(rel, rev)` también carga la versión de un commit anterior, para comprobar en la misma prueba
que el código actual pasa y que la versión previa a la corrección falla.
"""
import importlib.util
import os
import subprocess
import sys

import cv2
import numpy as np
import pytest

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)


def git_show(rev, rel):
    return subprocess.run(["git", "show", f"{rev}:{rel}"], cwd=RAIZ, capture_output=True, text=True,
                          check=True).stdout


def mano(shape, centro, tam, angulo):
    """Fondo gris oscuro (20) con un rectángulo claro (200) girado: una "mano" sintética."""
    img = np.full(shape, 20, np.uint8)
    cv2.fillPoly(img, [np.intp(cv2.boxPoints((centro, tam, angulo)))], 200)
    return img


@pytest.fixture
def cargar(tmp_path):
    def _cargar(rel, rev=None):
        path = os.path.join(RAIZ, rel)
        if rev:
            path = str(tmp_path / f"v{len(os.listdir(tmp_path))}_{os.path.basename(rel)}")
            with open(path, "w", encoding="utf-8") as f:
                f.write(git_show(rev, rel))
        spec = importlib.util.spec_from_file_location(f"t13_{abs(hash(path))}", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    return _cargar


@pytest.fixture
def recortar(tmp_path):
    """(estado, imagen de salida) de `rotar_y_recortar` del módulo dado sobre img."""
    def _recortar(mod, img):
        src, dst = str(tmp_path / "entrada.png"), str(tmp_path / "salida.png")
        cv2.imwrite(src, img)
        estado = mod.rotar_y_recortar(src, dst)
        return estado, cv2.imread(dst, cv2.IMREAD_GRAYSCALE)
    return _recortar
