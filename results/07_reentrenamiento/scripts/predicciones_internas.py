"""Predicción por imagen en la validación interna (20 % de 11,783, random_state=42) de los exps 27, 102 y 103.

Lee las mismas regiones con que se entrenó cada modelo y en orden fijo, sin barajar.
Uso: python results/07_reentrenamiento/scripts/predicciones_internas.py 27 102 103
"""
import json
import os
import sys

RAIZ = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, RAIZ)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from config.experiment import get_experiment_output_dir, load_experiment_config  # noqa: E402
from src.utils.common import load_prediction_models, setup_gpu  # noqa: E402
from src.utils.reproducibilidad import ruta_del_proyecto  # noqa: E402

# El publicado se entrenó en julio de 2026, antes de las correcciones: con las regiones de la maestría
REGIONES = {27: "data/images/maestria_2026-06/segmented"}


def leer(carpeta, seg, pid, size):
    """Igual que fusion_data_generator de 06_training.py, sin aumento."""
    img = cv2.imread(os.path.join(carpeta, seg, f"{pid}.png"))
    img = np.zeros((*size, 3), np.uint8) if img is None else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return cv2.resize(img, size) / 255.0


def predecir(exp):
    cfg = load_experiment_config(exp)
    carpeta = ruta_del_proyecto(REGIONES.get(exp, getattr(cfg, "SEGMENTS_FOLDER", None)), RAIZ)
    df = pd.read_csv(ruta_del_proyecto(cfg.DATASET_PATH, RAIZ))
    _, val = train_test_split(df[df["boneage"].between(*cfg.AGE_RANGE)], test_size=cfg.TEST_SPLIT, random_state=42)
    _, fusion = load_prediction_models(cfg, get_experiment_output_dir(exp), regiones=False)
    preds = []
    for i in range(0, len(val), cfg.BATCH_SIZE):
        lote = val.iloc[i:i + cfg.BATCH_SIZE]
        x = [np.array([leer(carpeta, seg, pid, cfg.IMAGE_SIZE) for pid in lote["id"]], "float32")
             for seg in cfg.SEGMENTS_ORDER]
        if cfg.USE_GENDER:
            x.append(lote["male"].fillna(0).to_numpy("float32").reshape(-1, 1))
        preds += fusion.predict_on_batch(x).ravel().tolist()
    salida = {"exp": exp, "regiones": os.path.relpath(carpeta, RAIZ), "ids": val["id"].astype(str).tolist(),
              "trues": val["boneage"].astype(float).tolist(), "preds": preds}
    mae = np.abs(np.array(preds) - val["boneage"].to_numpy()).mean()
    print(f"exp {exp}: n={len(preds)} MAE={mae:.2f} ({salida['regiones']})")
    with open(os.path.join(RAIZ, "results/07_reentrenamiento/datos", f"interna_{exp}.json"), "w") as f:
        json.dump(salida, f, separators=(",", ":"))


if __name__ == "__main__":
    setup_gpu()
    for e in sys.argv[1:]:
        predecir(int(e))
