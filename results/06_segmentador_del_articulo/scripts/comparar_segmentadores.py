"""Identifica qué segmentador produjo cada resultado (T25). Solo lee modelos; escribe un JSON.

Para cada segmentador calcula el Dice por región en las 76 imágenes de validación y lo compara con los
resultados guardados de E09 (promedios) y E10 (imagen por imagen). Con --mex compara, además, las
predicciones del exp 27 en México hechas con ese segmentador contra las guardadas en experiments/27/.

  python comparar_segmentadores.py <salida.json> <nombre>=<modelo.h5> ... [--mex <nombre>=<plot_data.json> ...]
"""
import hashlib
import json
import os
import sys

import h5py
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

RESULTS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(RESULTS, "02_articulo", "scripts"))
from per_class_dice import load_data  # noqa: E402

PLANTILLA = os.path.join(os.path.dirname(RESULTS), "models", "hand-detector", "hand-detector_34", "models",
                         "modelo_segmentacion.h5")  # misma arquitectura
REGIONES = ("pinky", "middle", "thumb", "wrist")


def leer(*ruta):
    with open(os.path.join(RESULTS, *ruta), encoding="utf-8") as f:
        return json.load(f)


def cargar(ruta):
    """El modelo del .h5. Si es de Keras 3 (no abre en TF 2.10), pone sus pesos en la PLANTILLA, capa por capa."""
    with h5py.File(ruta, "r") as f:
        if not f.attrs["keras_version"].startswith("3"):
            return tf.keras.models.load_model(ruta, compile=False)
        grupos = [f["model_weights"][c] for c in f["model_weights"].attrs["layer_names"]]
        pesos = [g[w][()] for g in grupos for w in g.attrs["weight_names"]]
    modelo = tf.keras.models.load_model(PLANTILLA, compile=False)
    destinos = [w for capa in modelo.layers for w in capa.trainable_weights + capa.non_trainable_weights]
    if len(destinos) != len(pesos):
        raise ValueError(f"{ruta}: {len(pesos)} pesos, se esperaban {len(destinos)}")
    for destino, valor in zip(destinos, pesos):
        destino.assign(valor)
    return modelo


def dice(ruta, x_val, y_val):
    """{región: [Dice por imagen, None si no está anotada]} y el agregado del entrenamiento (con el fondo)."""
    prob = cargar(ruta).predict(x_val, batch_size=4, verbose=0)
    pred, out = np.argmax(prob, -1), {}
    real, uno = np.eye(5)[y_val[..., 0]], np.eye(5)[pred]
    agregado = float(np.mean(2 * (real * uno).sum((1, 2)) / (real.sum((1, 2)) + uno.sum((1, 2)) + 1e-7)))
    for c, region in enumerate(REGIONES, 1):
        t, p = y_val[..., 0] == c, pred == c
        out[region] = [float(2 * (a & b).sum() / (a.sum() + b.sum())) if a.any() else None for a, b in zip(t, p)]
    return out, agregado


def mex(ruta):
    """{id: (edad real, predicción)} de un plot_data.json del paso 08."""
    s = leer(ruta)["scatter"]
    return {str(i): (float(t), float(np.ravel(p)[0])) for i, t, p in zip(s["ids"], s["trues"], s["preds"])}


def main(salida, args):
    corte = args.index("--mex") if "--mex" in args else len(args)
    x, y, ids = load_data()
    _, x_val, _, y_val, _, ids_val = train_test_split(x, y, ids, test_size=0.2, random_state=42)
    e09 = leer("02_articulo", "datos", "per_class_dice_results.json")["per_class"]
    e10 = {d["id"]: d for d in leer("03_diagnostico_segmentacion", "datos", "per_image_dice.json")}
    out = {"n": len(ids_val), "segmentadores": {}, "mexico_exp27": {}}
    for nombre, ruta in (a.split("=", 1) for a in args[:corte]):
        with open(ruta, "rb") as f:
            suma = hashlib.sha256(f.read()).hexdigest()
        d, agregado = dice(ruta, x_val, y_val)
        media = {r: float(np.mean([v for v in d[r] if v is not None])) for r in REGIONES}
        out["segmentadores"][nombre] = {
            "sha256": suma, "dice": media, "macro": float(np.mean(list(media.values()))), "agregado": agregado,
            "dif_max_E09": max(abs(media[r] - e09[r]["mean_dice"]) for r in REGIONES),
            "dif_max_E10": max(abs(v - e10[i][r]["dice"]) for r in REGIONES for i, v in zip(ids_val, d[r])
                               if v is not None)}
    guardado = mex(os.path.join(os.path.dirname(RESULTS), "experiments", "27", "mex-validation", "plot_data.json"))
    for nombre, ruta in (a.split("=", 1) for a in args[corte + 1:]):
        nuevo = mex(ruta)
        comunes = nuevo.keys() & guardado.keys()
        out["mexico_exp27"][nombre] = {
            "n": len(nuevo), "mae": float(np.mean([abs(t - p) for t, p in nuevo.values()])),
            "mismas_imagenes": nuevo.keys() == guardado.keys(),
            "dif_max": max(abs(nuevo[i][1] - guardado[i][1]) for i in comunes)}
    with open(salida, "w", encoding="utf-8") as f:
        json.dump(out, f)
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
