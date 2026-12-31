#!/usr/bin/env python3
"""
Análisis de desempeño: tabla comparativa de modelos y mapas de saliencia.

Uso:
    python src/performance_analysis.py --experiment 26
"""

import os
import sys
import argparse
import logging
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

from config.paths import BALANCED_DATASET_CSV, SEGMENTED_IMAGES_DIR, EQUALIZED_IMAGES_DIR
from config.experiment import load_experiment_config, get_experiment_output_dir
from src.utils.common import (
    compute_saliency_map,
    create_sample_table,
    load_prediction_models,
    normalize_image,
    overlay_masked,
    setup_gpu,
)
from src.utils.timing import report_timing, setup_logging, timer

START_TIME = time.time()

SEGMENTS_TRANSLATION = {"thumb": "Pulgar", "middle": "Medio", "pinky": "Meñique", "wrist": "Muñeca"}


def safe_load_image(path, image_size):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        img = np.zeros((image_size[1], image_size[0]), dtype=np.uint8)
    else:
        img = cv2.resize(img, image_size)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def generate_comparative_table(fusion_model, segment_models, cfg, evaluation_path):
    df = pd.read_csv(BALANCED_DATASET_CSV)
    tr_df, va_df = df.head(32), df.tail(32)

    def load_seg_batch(sub_df):
        inputs = []
        for seg in cfg.SEGMENTS_ORDER:
            inputs.append(
                np.stack(
                    [
                        normalize_image(
                            safe_load_image(os.path.join(SEGMENTED_IMAGES_DIR, seg, f"{r}.png"), cfg.IMAGE_SIZE)
                        )
                        for r in sub_df["id"]
                    ]
                )
            )
        if cfg.USE_GENDER:
            inputs.append(sub_df["male"].fillna(0).values.reshape(-1, 1))
        return inputs

    tr_in, va_in = load_seg_batch(tr_df), load_seg_batch(va_df)
    tr_t = tr_df["boneage"].astype("float32").values
    va_t = va_df["boneage"].astype("float32").values

    rows = []
    tr_loss, tr_mae = fusion_model.evaluate(tr_in, tr_t, verbose=0)
    va_loss, va_mae = fusion_model.evaluate(va_in, va_t, verbose=0)
    rows.append(
        [
            "Fusionado",
            f"{fusion_model.count_params():,}",
            f"{tr_loss:.4f}",
            f"{tr_mae:.4f}",
            f"{va_loss:.4f}",
            f"{va_mae:.4f}",
        ]
    )

    for seg, model in segment_models.items():
        idx = cfg.SEGMENTS_ORDER.index(seg)
        use_gender_seg = cfg.USE_GENDER and len(model.inputs) > 1
        inp_tr = [tr_in[idx]] + ([tr_in[-1]] if use_gender_seg else [])
        inp_va = [va_in[idx]] + ([va_in[-1]] if use_gender_seg else [])
        tr_loss, tr_mae = model.evaluate(inp_tr, tr_t, verbose=0)
        va_loss, va_mae = model.evaluate(inp_va, va_t, verbose=0)
        rows.append(
            [
                SEGMENTS_TRANSLATION.get(seg, seg),
                f"{model.count_params():,}",
                f"{tr_loss:.4f}",
                f"{tr_mae:.4f}",
                f"{va_loss:.4f}",
                f"{va_mae:.4f}",
            ]
        )

    cols = ["Modelo", "Parámetros", "Loss Train", "MAE Train", "Loss Val", "MAE Val"]
    df_res = pd.DataFrame(rows, columns=cols)

    # Guardar datos para regeneración multiidioma
    import json as _json

    with open(os.path.join(evaluation_path, "comparative_table_data.json"), "w") as _f:
        _json.dump({"rows": rows, "cols": cols}, _f, indent=2)

    fig, ax = plt.subplots(figsize=(12, 0.5 + 0.4 * len(df_res)))
    fig.patch.set_visible(False)
    ax.axis("off")
    tbl = ax.table(cellText=df_res.values, colLabels=cols, cellLoc="center", loc="center")
    tbl.scale(1, 2)
    for (i, _j), cell in tbl.get_celld().items():
        if i == 0:
            cell.set_facecolor("#40466e")
            cell.set_text_props(color="white", weight="bold")
        else:
            cell.set_facecolor("#f1f1f2" if i % 2 == 0 else "#e0e0e0")
        cell.set_edgecolor("black")
    plt.savefig(
        os.path.join(evaluation_path, "tabla_comparativa.png"), bbox_inches="tight", pad_inches=0, transparent=True
    )
    plt.close(fig)
    logging.info("Tabla comparativa guardada.")


def parse_args():
    parser = argparse.ArgumentParser(description="Análisis de desempeño")
    parser.add_argument("--experiment", type=int, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    setup_gpu()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    cfg = load_experiment_config(args.experiment)
    exp_dir = get_experiment_output_dir(args.experiment)
    evaluation_path = os.path.join(exp_dir, "evaluation")
    os.makedirs(evaluation_path, exist_ok=True)

    with timer("Carga de modelos"):
        segment_models, fusion_model = load_prediction_models(cfg, exp_dir)

    # Muestras con saliencia
    df = pd.read_csv(BALANCED_DATASET_CSV)
    sample_df = df.sample(n=3, random_state=42)
    with timer("Generación de saliencias"):
        for _, row in sample_df.iterrows():
            sid = str(row["id"])
            real_age = row["boneage"]
            fusion_inputs = [
                tf.expand_dims(
                    normalize_image(
                        safe_load_image(os.path.join(SEGMENTED_IMAGES_DIR, seg, f"{sid}.png"), cfg.IMAGE_SIZE)
                    ),
                    0,
                )
                for seg in cfg.SEGMENTS_ORDER
            ]
            if cfg.USE_GENDER:
                fusion_inputs.append(tf.constant([[float(row.get("male", 0))]], tf.float32))
            pred_age = float(fusion_model.predict(fusion_inputs, verbose=0).flatten()[0])
            diff = abs(pred_age - real_age)

            base_img = safe_load_image(os.path.join(EQUALIZED_IMAGES_DIR, f"{sid}.png"), cfg.IMAGE_SIZE)
            result = base_img.copy()
            for seg, model in segment_models.items():
                seg_tensor = tf.expand_dims(
                    normalize_image(
                        safe_load_image(os.path.join(SEGMENTED_IMAGES_DIR, seg, f"{sid}.png"), cfg.IMAGE_SIZE)
                    ),
                    0,
                )
                sal_inputs = [seg_tensor]
                if cfg.USE_GENDER and len(model.inputs) > 1:
                    sal_inputs.append(tf.constant([[float(row.get("male", 0))]], tf.float32))
                heat = compute_saliency_map(model, sal_inputs)
                result = overlay_masked(result, heat)

            text = f"ID: {sid}\nReal: {real_age:.1f} m\nPredicción: {pred_age:.1f} m\nDiferencia: {diff:.1f} m"
            create_sample_table(text, result, os.path.join(evaluation_path, f"sample_result_{sid}.png"), fontsize=12)

    with timer("Tabla comparativa"):
        generate_comparative_table(fusion_model, segment_models, cfg, evaluation_path)

    logging.info("===== ANÁLISIS COMPLETADO =====")


if __name__ == "__main__":
    _args = parse_args()
    _exp_dir = get_experiment_output_dir(_args.experiment)
    setup_logging("09_performance_analysis.py", log_dir=_exp_dir)
    main()
    report_timing(START_TIME, "09_performance_analysis.py")
