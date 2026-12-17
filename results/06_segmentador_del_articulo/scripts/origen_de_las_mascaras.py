"""Qué segmentador generó las regiones con que se entrenó el modelo del artículo (T25). Solo lee.

Rehace una muestra desde data/images/raw con el recorte y la ecualización anteriores a las correcciones
(un clon en el commit 91779b2) y compara las regiones con las de data/images/maestria_2026-06: las
espaciales (2026-04-19, entrenamiento del exp 27) y las máscaras (2026-06-19).

  python origen_de_las_mascaras.py <clon en 91779b2> <salida.json> <nombre>=<modelo.h5> ...
"""
import importlib.util
import json
import os
import random
import sys
import tempfile

import cv2
import numpy as np
from comparar_segmentadores import REGIONES, cargar

IMAGENES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "data", "images")
N = 60


def paso(clon, nombre):
    spec = importlib.util.spec_from_file_location(nombre[:2], os.path.join(clon, "src", "preprocessing", nombre))
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


def iou(a, b):
    return float((a & b).sum() / (a | b).sum()) if (a | b).any() else 1.0  # vacía en las dos: coincide


def main(clon, salida, segmentadores):
    recorte, contraste = paso(clon, "02_frame_and_zoom.py"), paso(clon, "03_histogram_equalization.py")
    modelos = {n: cargar(r) for n, r in (s.split("=", 1) for s in segmentadores)}
    ids = random.Random(42).sample(sorted(os.listdir(os.path.join(IMAGENES, "raw"))), N)
    ious = {n: {"espaciales_2026-04-19": [], "mascaras_2026-06-19": []} for n in modelos}
    with tempfile.TemporaryDirectory() as tmp:
        for nombre in ids:
            recorte.rotar_y_recortar(os.path.join(IMAGENES, "raw", nombre), os.path.join(tmp, nombre))
            img = contraste.ecualizacion_clahe(cv2.imread(os.path.join(tmp, nombre), cv2.IMREAD_GRAYSCALE))
            x = cv2.resize(cv2.cvtColor(img, cv2.COLOR_GRAY2RGB), (224, 224)) / 255.0
            leer = [os.path.join(IMAGENES, "maestria_2026-06", *p, nombre)
                    for p in [("masks",), *(("segmented", r) for r in REGIONES)]]
            mascara, *regiones = (cv2.imread(p, cv2.IMREAD_GRAYSCALE) for p in leer)
            for n, modelo in modelos.items():
                pred = np.argmax(modelo.predict(x[None], verbose=0)[0], -1).astype(np.uint8)
                pred = cv2.resize(pred, img.shape[::-1], interpolation=cv2.INTER_NEAREST)
                if mascara.shape != img.shape or regiones[0].shape != img.shape:
                    raise ValueError(f"{nombre}: el tamaño no coincide con el guardado")
                ious[n]["mascaras_2026-06-19"].append(iou(pred > 0, mascara > 0))
                ious[n]["espaciales_2026-04-19"] += [iou((pred == c) & (img > 0), g > 0)
                                                     for c, g in enumerate(regiones, 1)]
    out = {"n_imagenes": N, "iou": {n: {k: {"media": float(np.mean(v)), "minimo": min(v),
                                           "identicas": sum(x == 1 for x in v), "total": len(v)}
                                       for k, v in d.items()} for n, d in ious.items()}}
    with open(salida, "w", encoding="utf-8") as f:
        json.dump(out, f)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
