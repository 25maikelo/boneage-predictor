"""Entrenamientos repetibles (T5): semillas fijas y un registro de con qué se entrenó.

Sin semillas, dos entrenamientos idénticos del exp 27 dieron 5.77 y 13.13 meses en validación interna
(docs/specs/doctorado/protocolo_comparacion.md).
"""

import datetime as dt
import hashlib
import json
import os
import platform
import random
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

SEMILLA = 42


def fijar_semillas(semilla=SEMILLA):
    """Semillas de Python, NumPy y TensorFlow, y operaciones deterministas en TensorFlow.

    PYTHONHASHSEED solo vale si se fija antes de arrancar Python: lo hace slurm/06_training.slurm.
    """
    import tensorflow as tf  # noqa: PLC0415 (importarlo tarda; solo al entrenar)

    os.environ["PYTHONHASHSEED"] = str(semilla)
    random.seed(semilla)
    np.random.seed(semilla)  # noqa: NPY002 (el aumento de Keras usa el generador global)
    tf.random.set_seed(semilla)
    tf.config.experimental.enable_op_determinism()


def ruta_del_proyecto(ruta, raiz):
    """Las rutas relativas del config del experimento se leen desde la raíz del proyecto."""
    return ruta if os.path.isabs(ruta) else os.path.join(raiz, ruta)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def huella_de_imagenes(carpeta, ids, regiones):
    """(SHA-256 del contenido de las imágenes de entrada en orden fijo, cuántas faltan).

    El entrenamiento usa una imagen negra si falta una; aquí cuenta como "falta"."""

    def linea(par):
        path = os.path.join(carpeta, par[0], f"{par[1]}.png")
        return f"{par[0]}/{par[1]}:{_sha256(path) if os.path.exists(path) else 'falta'}\n"

    h, faltan = hashlib.sha256(), 0
    with ThreadPoolExecutor(8) as hilos:  # leer de Lustre es casi todo espera; map conserva el orden
        for texto in hilos.map(linea, [(region, pid) for region in regiones for pid in sorted(ids)]):
            faltan += texto.endswith(":falta\n")
            h.update(texto.encode())
    return h.hexdigest(), faltan


def _commit_sin_git(raiz):
    """Commit de HEAD leído de .git, para nodos sin git."""
    git = Path(raiz, ".git")
    head = (git / "HEAD").read_text().strip()
    if not head.startswith("ref: "):
        return head
    ref = head[5:]
    if (git / ref).exists():
        return (git / ref).read_text().strip()
    for linea in (git / "packed-refs").read_text().splitlines():
        if linea.endswith(" " + ref):
            return linea.split()[0]
    return None


def registrar(exp_dir, raiz, cfg, csv, segmentador, ids):
    """Escribe registro_entrenamiento.json en la carpeta del experimento y lo devuelve."""
    import tensorflow as tf  # noqa: PLC0415

    def git(*args):  # algunos nodos (nvd02) no tienen git: None = desconocido
        try:
            return subprocess.run(["git", *args], cwd=raiz, capture_output=True, text=True).stdout.strip()
        except OSError:
            return None

    info = tf.sysconfig.get_build_info()
    huella, faltan = huella_de_imagenes(cfg.SEGMENTS_FOLDER, ids, cfg.SEGMENTS_ORDER)
    registro = {
        "inicio": dt.datetime.now().isoformat(timespec="seconds"),
        "commit": git("rev-parse", "HEAD") or _commit_sin_git(raiz),
        "cambios_sin_commit": None if (st := git("status", "--porcelain")) is None else bool(st),
        "semilla": getattr(cfg, "SEED", SEMILLA),
        "config_sha256": _sha256(os.path.join(exp_dir, "config.py")),
        "csv": os.path.relpath(csv, raiz),
        "csv_sha256": _sha256(csv),
        "segmentador": os.path.relpath(segmentador, raiz),
        "segmentador_sha256": _sha256(segmentador),
        "imagenes": os.path.relpath(cfg.SEGMENTS_FOLDER, raiz),
        "n_imagenes": len(ids),
        "imagenes_sha256": huella,
        "imagenes_faltantes": faltan,
        "tensorflow": tf.__version__,
        "cuda": info.get("cuda_version"),
        "cudnn": info.get("cudnn_version"),
        "nodo": platform.node(),
        "job_slurm": os.environ.get("SLURM_JOB_ID"),
    }
    with open(os.path.join(exp_dir, "registro_entrenamiento.json"), "w", encoding="utf-8") as f:
        json.dump(registro, f, indent=1)
    return registro
