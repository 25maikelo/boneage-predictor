"""Pruebas de src/utils/reproducibilidad.py (T5).

La de TensorFlow es lenta (importarlo tarda minutos en el clúster): corre solo con BONEAGE_PRUEBAS_TF=1.
"""
import os
import subprocess
import sys

import pytest

from src.utils.reproducibilidad import huella_de_imagenes, ruta_del_proyecto

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENTRENAR = """
import sys; sys.path.insert(0, {raiz!r})
import numpy as np, tensorflow as tf
from src.utils.reproducibilidad import fijar_semillas
fijar_semillas(int(sys.argv[1]))
x = np.random.rand(64, 8, 8, 3).astype("float32"); y = np.random.rand(64).astype("float32")
m = tf.keras.Sequential([tf.keras.layers.Conv2D(4, 3, input_shape=(8, 8, 3)), tf.keras.layers.Flatten(),
                         tf.keras.layers.Dropout(0.5), tf.keras.layers.Dense(1)])
m.compile("adam", "mae"); m.fit(x, y, epochs=2, batch_size=8, verbose=0)
print(sum(float(np.abs(w).sum()) for w in m.get_weights()))
"""


def test_rutas_relativas_desde_la_raiz():
    assert ruta_del_proyecto("data/x", "/raiz") == "/raiz/data/x"
    assert ruta_del_proyecto("/abs/x", "/raiz") == "/abs/x"


def test_huella_cambia_con_el_contenido_y_cuenta_faltantes(tmp_path):
    for region in ("pinky", "wrist"):
        (tmp_path / region).mkdir()
        (tmp_path / region / "1.png").write_bytes(b"a")
    antes = huella_de_imagenes(str(tmp_path), [1], ["pinky", "wrist"])
    assert antes == huella_de_imagenes(str(tmp_path), [1], ["pinky", "wrist"]) and antes[1] == 0
    (tmp_path / "wrist" / "1.png").write_bytes(b"b")
    assert huella_de_imagenes(str(tmp_path), [1], ["pinky", "wrist"])[0] != antes[0]
    assert huella_de_imagenes(str(tmp_path), [1, 2], ["pinky", "wrist"])[1] == 2


@pytest.mark.skipif(os.environ.get("BONEAGE_PRUEBAS_TF") != "1", reason="lenta: BONEAGE_PRUEBAS_TF=1")
def test_misma_semilla_mismos_pesos():
    def pesos(semilla):
        r = subprocess.run([sys.executable, "-c", ENTRENAR.format(raiz=RAIZ), str(semilla)], capture_output=True,
                           text=True, check=True, env={**os.environ, "PYTHONHASHSEED": str(semilla)})
        return r.stdout.strip().splitlines()[-1]
    assert pesos(42) == pesos(42) != pesos(7)


def test_commit_sin_git(tmp_path):
    """En nodos sin git, el commit se lee de .git (suelto o empaquetado)."""
    from src.utils.reproducibilidad import _commit_sin_git

    (tmp_path / ".git" / "refs" / "heads").mkdir(parents=True)
    (tmp_path / ".git" / "HEAD").write_text("ref: refs/heads/master\n")
    (tmp_path / ".git" / "packed-refs").write_text("# pack\nabc123 refs/heads/master\n")
    assert _commit_sin_git(tmp_path) == "abc123"
    (tmp_path / ".git" / "refs" / "heads" / "master").write_text("def456\n")
    assert _commit_sin_git(tmp_path) == "def456"
