#!/usr/bin/env python3
"""
Validación del modelo sobre el dataset de validación estándar.
Genera mapas de saliencia, gráficos y tabla resumen.

Uso:
    python src/validation.py --experiment 26
"""

import os
import sys
import gc
import logging
import random
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

tf.get_logger().setLevel("ERROR")

from collections import defaultdict


from config.paths import VALIDATION_CSV, VALIDATION_IMAGES_DIR
from config.segmentation import HAND_DETECTOR_RUN
from config.experiment import load_experiment_config, get_experiment_output_dir
from src.preprocessing.transforms import VARIANTES
from src.utils.common import (
    compute_saliency_map,
    create_sample_table,
    datos_de_validacion,
    get_segments,
    load_all_models,
    normalize_image,
    overlay_masked,
    parse_age_to_months,
    plot_gender_pie,
    plot_summary_table,
    setup_gpu,
    validation_parser,
)
from src.utils.timing import report_timing, setup_logging, timer

START_TIME = time.time()
NUM_SAMPLE_RESULTS = 3


def parse_args():
    return validation_parser("Validación bone age predictor").parse_args()


def main():
    args = parse_args()
    setup_gpu()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    cfg = load_experiment_config(args.experiment)
    exp_dir = get_experiment_output_dir(args.experiment)
    print(f"Preprocesamiento: {args.preproc}")
    OUTPUT_FOLDER = os.path.join(exp_dir, "validation")
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    print(f"Cargando modelos del experimento {args.experiment}...")
    with timer("Carga de modelos"):
        seg_model, segment_models, fusion_model = load_all_models(cfg, exp_dir)

    df = pd.read_csv(VALIDATION_CSV)
    df.reset_index(drop=True, inplace=True)
    if "boneage" in df.columns:
        df["boneage"] = df["boneage"].apply(parse_age_to_months)
    max_samples = getattr(cfg, "MAX_SAMPLES", None)
    if max_samples:
        df = df.sample(n=min(max_samples, len(df)), random_state=42).reset_index(drop=True)
        print(f"[Quick test] Limitando validación a {len(df)} muestras.")

    # Guardar edades para regeneración multiidioma
    _plot_data = {"ages": df["boneage"].dropna().tolist()}

    # Histograma de edades
    plt.figure(figsize=(7, 4))
    df["boneage"].hist(bins=20, color="#5b8ff9", edgecolor="k", alpha=0.8)
    plt.xlabel("Edad (meses)", fontsize=14)
    plt.ylabel("Frecuencia", fontsize=14)
    plt.title("Distribución de Edad (Dataset de Validación)", fontsize=16)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_FOLDER, "histograma_edad_validacion.png"))
    plt.close()

    # Pastel de distribución de sexo
    if "male" in df.columns:
        gender_map = {"TRUE": "Masculino", "FALSE": "Femenino", True: "Masculino", False: "Femenino"}
        gender_labels = df["male"].map(gender_map)
        gender_counts = gender_labels.value_counts()
        _plot_data["gender"] = gender_counts.to_dict()
        plot_gender_pie(gender_counts, os.path.join(OUTPUT_FOLDER, "sexo_pastel_validacion.png"))

    rows, preds, trues, failed = [], [], [], []
    times_log = defaultdict(list)
    # Reservoir sampling: guarda solo NUM_SAMPLE_RESULTS candidatos en memoria
    candidates = []
    n_seen = 0

    with timer("Inferencia sobre dataset de validación"):
        for i, (_, row) in enumerate(df.iterrows()):
            sid = str(row["id"])
            real_age = float(row["boneage"])
            img_path = os.path.join(VALIDATION_IMAGES_DIR, f"{sid}.png")
            gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if gray is None:
                failed.append((sid, "not_found"))
                continue
            t1 = time.time()
            try:
                eq = VARIANTES[args.preproc](gray)
            except Exception as e:
                failed.append((sid, f"preprocess: {e}"))
                continue
            t2 = time.time()
            try:
                segments = get_segments(eq, seg_model, cfg.SEGMENTS_ORDER, cfg)
                if any(np.sum(s) == 0 for s in segments.values()):
                    failed.append((sid, "empty_segment"))
                    continue
            except Exception as e:
                failed.append((sid, f"segment: {e}"))
                continue
            t3 = time.time()
            try:
                fusion_inputs = [
                    tf.expand_dims(
                        normalize_image(cv2.resize(segments[seg], cfg.IMAGE_SIZE, interpolation=cv2.INTER_CUBIC)), 0
                    )
                    for seg in cfg.SEGMENTS_ORDER
                ]
                if cfg.USE_GENDER:
                    fusion_inputs.append(tf.constant([[float(row.get("male", 0))]], tf.float32))
                pred_age = float(fusion_model.predict(fusion_inputs, verbose=0).flatten()[0])
            except Exception as e:
                failed.append((sid, f"predict: {e}"))
                continue
            t4 = time.time()

            preds.append(pred_age)
            trues.append(real_age)
            times_log["preprocess"].append(t2 - t1)
            times_log["segment"].append(t3 - t2)
            times_log["predict"].append(t4 - t3)
            rows.append(
                {
                    "id": sid,
                    "real_age": real_age,
                    "pred_age": pred_age,
                    "diff_months": abs(pred_age - real_age),
                    "status": "ok",
                }
            )

            # Reservoir sampling — mantiene solo NUM_SAMPLE_RESULTS en memoria
            n_seen += 1
            candidate = {
                "sid": sid,
                "eq": eq,
                "segments": segments,
                "row": row,
                "real_age": real_age,
                "pred_age": pred_age,
            }
            if len(candidates) < NUM_SAMPLE_RESULTS:
                candidates.append(candidate)
            else:
                j = random.randint(0, n_seen - 1)
                if j < NUM_SAMPLE_RESULTS:
                    candidates[j] = candidate

            if i % 100 == 0:
                gc.collect()

    chosen = candidates
    for item in chosen:
        sid, eq, segments, row = item["sid"], item["eq"], item["segments"], item["row"]
        base = cv2.cvtColor(eq, cv2.COLOR_GRAY2BGR)
        result = base.copy()
        for seg, model in segment_models.items():
            seg_r = cv2.resize(segments[seg], cfg.IMAGE_SIZE, interpolation=cv2.INTER_CUBIC)
            tensor = tf.expand_dims(normalize_image(seg_r), 0)
            inp = [tensor]
            if cfg.USE_GENDER and len(model.inputs) > 1:
                inp.append(tf.constant([[float(row.get("male", 0))]], dtype=tf.float32))
            heat = compute_saliency_map(model, inp)
            heat = cv2.resize(heat, (result.shape[1], result.shape[0]), interpolation=cv2.INTER_CUBIC)
            result = overlay_masked(result, heat)
        text = (
            f"ID: {sid}\nReal: {item['real_age']:.1f} m\n"
            f"Predicción: {item['pred_age']:.1f} m\n"
            f"Diferencia: {abs(item['pred_age'] - item['real_age']):.1f} m"
        )
        create_sample_table(text, result, os.path.join(OUTPUT_FOLDER, f"sample_result_{sid}.png"))

    # Guardar datos de scatter y resumen para regeneración multiidioma
    mae, _plot_data["scatter"], _plot_data["summary"] = datos_de_validacion(
        rows, trues, preds, failed, args.preproc, getattr(cfg, "SEGMENTATION_MODEL", HAND_DETECTOR_RUN)
    )
    _plot_data["summary"].update(
        {
            "time_preprocess": float(np.mean(times_log["preprocess"])) if times_log["preprocess"] else None,
            "time_segment": float(np.mean(times_log["segment"])) if times_log["segment"] else None,
            "time_predict": float(np.mean(times_log["predict"])) if times_log["predict"] else None,
        }
    )
    import json as _json

    with open(os.path.join(OUTPUT_FOLDER, "plot_data.json"), "w") as _f:
        _json.dump(_plot_data, _f, indent=2)

    # Tabla resumen
    summary_data = [
        ["Métrica", "Valor"],
        ["Imágenes procesadas", str(len(rows))],
        ["Imágenes fallidas", str(len(failed))],
        ["MAE (meses)", f"{mae:.2f}"],
        [
            "Tiempo medio preprocess (s)",
            f"{np.mean(times_log['preprocess']):.2f}" if times_log["preprocess"] else "N/A",
        ],
        ["Tiempo medio segmentación (s)", f"{np.mean(times_log['segment']):.2f}" if times_log["segment"] else "N/A"],
        ["Tiempo medio predicción (s)", f"{np.mean(times_log['predict']):.2f}" if times_log["predict"] else "N/A"],
    ]
    plot_summary_table(summary_data, "Resumen de Validación", os.path.join(OUTPUT_FOLDER, "validation_summary.png"))

    if preds:
        plt.figure(figsize=(7, 5))
        plt.scatter(trues, preds, c="#325288", alpha=0.7, edgecolors="k", s=80)
        plt.xlabel("Edad real (meses)")
        plt.ylabel("Predicción (meses)")
        plt.title("Dispersión: Edad Real vs Predicción")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_FOLDER, "scatter_pred_vs_real.png"))
        plt.close()

    print(f"MAE: {mae:.2f} meses | Procesadas: {len(rows)} | Fallidas: {len(failed)}")


if __name__ == "__main__":
    _args = parse_args()
    _exp_dir = get_experiment_output_dir(_args.experiment)
    setup_logging("07_validation.py", log_dir=_exp_dir)
    main()
    report_timing(START_TIME, "07_validation.py")
