#!/usr/bin/env python3
"""
Validación del modelo sobre el dataset de validación mexicano.

Uso:
    python src/mex_validation.py --experiment 26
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


from config.paths import MEX_CSV, MEX_IMAGES_DIR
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
    return validation_parser("Validación dataset mexicano").parse_args()


def main():
    args = parse_args()
    setup_gpu()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    cfg = load_experiment_config(args.experiment)
    exp_dir = get_experiment_output_dir(args.experiment)
    print(f"Preprocesamiento: {args.preproc}")
    OUTPUT_FOLDER = os.path.join(exp_dir, "mex-validation")
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    print(f"Cargando modelos del experimento {args.experiment}...")
    with timer("Carga de modelos"):
        seg_model, segment_models, fusion_model = load_all_models(cfg, exp_dir)

    df = pd.read_csv(MEX_CSV)
    df.reset_index(drop=True, inplace=True)
    df["real_age"] = df["real_age"].apply(parse_age_to_months)
    df["bone_age"] = df["bone_age"].apply(parse_age_to_months)
    max_samples = getattr(cfg, "MAX_SAMPLES", None)
    if max_samples:
        df = df.sample(n=min(max_samples, len(df)), random_state=42).reset_index(drop=True)
        print(f"[Quick test] Limitando mex-validación a {len(df)} muestras.")

    # Guardar edades para regeneración multiidioma
    _plot_data = {"ages": df["bone_age"].dropna().tolist()}

    # Histograma de edades
    plt.figure(figsize=(7, 4))
    df["bone_age"].hist(bins=20, color="#5b8ff9", edgecolor="k", alpha=0.8)
    plt.xlabel("Edad (meses)", fontsize=14)
    plt.ylabel("Frecuencia", fontsize=14)
    plt.title("Distribución de Edad (Dataset de Validación)", fontsize=16)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_FOLDER, "histograma_edad_validacion.png"))
    plt.close()

    # Pastel de distribución de sexo
    if "gender" in df.columns:
        gender_map = {"M": "Masculino", "F": "Femenino"}
        gender_labels = df["gender"].map(gender_map)
        gender_counts = gender_labels.value_counts()
        _plot_data["gender"] = gender_counts.to_dict()
        plot_gender_pie(gender_counts, os.path.join(OUTPUT_FOLDER, "sexo_pastel_validacion.png"))

    rows, preds, trues, failed = [], [], [], []
    candidates = []
    n_seen = 0

    with timer("Inferencia sobre dataset mexicano"):
        for i, (_, row) in enumerate(df.iterrows()):
            sid = str(row["ID"])
            bone_age_true = float(row["bone_age"])
            img_path = os.path.join(MEX_IMAGES_DIR, f"{sid}.png")
            gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if gray is None:
                failed.append((sid, "not_found"))
                continue
            try:
                eq = VARIANTES[args.preproc](gray)
                segments = get_segments(eq, seg_model, cfg.SEGMENTS_ORDER, cfg)
                if any(np.sum(s) == 0 for s in segments.values()):
                    failed.append((sid, "empty_segment"))
                    continue
            except Exception as e:
                failed.append((sid, f"preprocess: {e}"))
                continue
            try:
                fusion_inputs = [
                    tf.expand_dims(
                        normalize_image(cv2.resize(segments[seg], cfg.IMAGE_SIZE, interpolation=cv2.INTER_CUBIC)), 0
                    )
                    for seg in cfg.SEGMENTS_ORDER
                ]
                if cfg.USE_GENDER and "gender" in row:
                    fusion_inputs.append(tf.constant([[1.0 if row["gender"] == "M" else 0.0]], tf.float32))
                pred_age = float(fusion_model.predict(fusion_inputs, verbose=0).flatten()[0])
            except Exception as e:
                failed.append((sid, f"predict: {e}"))
                continue

            if not np.isnan(pred_age) and not np.isnan(bone_age_true):
                preds.append(pred_age)
                trues.append(bone_age_true)
                rows.append(
                    {
                        "id": sid,
                        "bone_age": bone_age_true,
                        "pred_age": pred_age,
                        "diff_months": abs(pred_age - bone_age_true),
                    }
                )
                n_seen += 1
                candidate = {
                    "id": sid,
                    "eq": eq,
                    "segments": segments,
                    "row": row,
                    "bone_age": bone_age_true,
                    "pred_age": pred_age,
                    "diff_months": abs(pred_age - bone_age_true),
                }
                if len(candidates) < NUM_SAMPLE_RESULTS:
                    candidates.append(candidate)
                else:
                    j = random.randint(0, n_seen - 1)
                    if j < NUM_SAMPLE_RESULTS:
                        candidates[j] = candidate
            else:
                failed.append((sid, "nan"))

            if i % 50 == 0:
                gc.collect()

    # Guardar datos de scatter y resumen para regeneración multiidioma
    mae, _plot_data["scatter"], _plot_data["summary"] = datos_de_validacion(
        rows, trues, preds, failed, args.preproc, getattr(cfg, "SEGMENTATION_MODEL", HAND_DETECTOR_RUN)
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
    ]
    plot_summary_table(
        summary_data, "Resumen de Validación (MEX)", os.path.join(OUTPUT_FOLDER, "validation_summary.png")
    )

    # Muestras con saliencia
    for item in candidates:
        sid, eq, segments, df_row = item["id"], item["eq"], item["segments"], item["row"]
        base = cv2.cvtColor(eq, cv2.COLOR_GRAY2BGR)
        result = base.copy()
        for seg, model in segment_models.items():
            seg_r = cv2.resize(segments[seg], cfg.IMAGE_SIZE, interpolation=cv2.INTER_CUBIC)
            tensor = tf.expand_dims(normalize_image(seg_r), 0)
            inp = [tensor]
            if cfg.USE_GENDER and "gender" in df_row and len(model.inputs) > 1:
                inp.append(tf.constant([[1.0 if df_row["gender"] == "M" else 0.0]], tf.float32))
            heat = compute_saliency_map(model, inp)
            heat = cv2.resize(heat, (result.shape[1], result.shape[0]), interpolation=cv2.INTER_CUBIC)
            result = overlay_masked(result, heat)
        text = (
            f"ID: {sid}\nEdad ósea (TW3): {item['bone_age']:.1f} m\n"
            f"Predicción: {item['pred_age']:.1f} m\n"
            f"Diferencia: {item['diff_months']:.1f} m"
        )
        create_sample_table(text, result, os.path.join(OUTPUT_FOLDER, f"sample_result_{sid}.png"))

    if preds:
        plt.figure(figsize=(7, 5))
        plt.scatter(trues, preds, c="#325288", alpha=0.7, edgecolors="k", s=80)
        plt.xlabel("Edad ósea real, TW3 (meses)")
        plt.ylabel("Predicción (meses)")
        plt.title("Dispersión: Edad Ósea (TW3) vs Predicción (MEX)")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_FOLDER, "scatter_pred_vs_real.png"))
        plt.close()

    print(f"MAE: {mae:.2f} meses | Procesadas: {len(rows)} | Fallidas: {len(failed)}")


if __name__ == "__main__":
    _args = parse_args()
    _exp_dir = get_experiment_output_dir(_args.experiment)
    setup_logging("08_mex_validation.py", log_dir=_exp_dir)
    main()
    report_timing(START_TIME, "08_mex_validation.py")
