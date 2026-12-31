"""Funciones que compartían varios scripts del pipeline, una sola vez (T14).

TensorFlow se importa dentro de cada función: tarda minutos en el clúster y las demás no lo necesitan.
"""

import argparse
import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import cm

from config.paths import get_segmentation_model_path
from src.preprocessing.transforms import VARIANTES


# ─── TensorFlow y modelos ────────────────────────────────────────────────────
def setup_gpu():
    import tensorflow as tf  # noqa: PLC0415

    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"GPU disponible: {[g.name for g in gpus]}")
    else:
        print("ADVERTENCIA: No se detectó GPU. Ejecutando en CPU.")


def get_optimizer(choice, lr):
    """Es la versión de 06. Las copias de 07–10 no conocían "adamw" y usaban Adam; ahí el optimizador solo
    sirve para compilar y no cambia las predicciones."""
    import tensorflow as tf  # noqa: PLC0415

    c = (choice or "").lower()
    if c == "sgd":
        return tf.keras.optimizers.SGD(learning_rate=lr, momentum=0.9)
    if c == "adamw":
        try:
            from tensorflow_addons.optimizers import AdamW  # noqa: PLC0415

            return AdamW(learning_rate=lr, weight_decay=1e-4)
        except ImportError:
            print("AdamW no disponible, usando Adam")
    return tf.keras.optimizers.Adam(learning_rate=lr)


def ruta_modelo(base_path):
    """Carpeta SavedModel o archivo .keras, lo que exista; None si no hay ninguno."""
    return next((p for p in (base_path, base_path + ".keras") if os.path.exists(p)), None)


def load_prediction_models(cfg, exp_dir, regiones=True):
    """(modelos por región, modelo final). Sin `regiones` solo carga el final. Una región que no exista se omite;
    una dañada detiene el proceso (la copia de 07 la omitía en silencio)."""
    from tensorflow.keras.models import load_model  # noqa: PLC0415

    from src.utils.losses import LOSS_MAP, dynamic_attention_loss  # noqa: PLC0415

    def cargar(nombre, obligatorio):
        base = os.path.join(exp_dir, "models", nombre)
        path = ruta_modelo(base)
        if path is None:
            if obligatorio:
                raise OSError(f"No existe el modelo {base} (ni .keras)")
            return None
        m = load_model(path, custom_objects=LOSS_MAP)
        m.compile(optimizer=opt, loss=loss_fn, metrics=["mae"])
        return m

    loss_fn = LOSS_MAP.get(cfg.LOSS_FUNCTION_NAME, dynamic_attention_loss)
    opt = get_optimizer(cfg.OPTIMIZER_CHOICE, cfg.LEARNING_RATE)
    if getattr(cfg, "MODEL_TYPE", "backbone") == "unified_cnn":
        return {}, cargar("unified_model", True)
    por_region = {seg: cargar(f"{seg}_model", False) for seg in cfg.SEGMENTS_ORDER} if regiones else {}
    return {seg: m for seg, m in por_region.items() if m is not None}, cargar("fusion_model", True)


def load_all_models(cfg, exp_dir, regiones=True):
    """(segmentador, modelos por región, modelo final)."""
    from tensorflow.keras.models import load_model  # noqa: PLC0415

    seg_path = get_segmentation_model_path(getattr(cfg, "SEGMENTATION_MODEL", None))
    print(f"Modelo de segmentación: {seg_path}")
    return (load_model(seg_path, compile=False), *load_prediction_models(cfg, exp_dir, regiones))


# ─── Segmentación de una imagen ──────────────────────────────────────────────
def _predict_mask(img, model):
    h0, w0 = img.shape
    inp = cv2.resize(cv2.cvtColor(img, cv2.COLOR_GRAY2RGB), (224, 224)) / 255.0
    pred = model.predict(inp[np.newaxis, ...], verbose=0)[0]
    mask = np.argmax(pred, axis=-1).astype(np.uint8)
    return cv2.resize(mask, (w0, h0), interpolation=cv2.INTER_NEAREST)


def _isolate(img, mask, segments_order):
    orig3 = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return {
        name: np.where((mask == cid)[:, :, None], orig3, 0).astype(np.uint8)
        for cid, name in enumerate(segments_order, start=1)
    }


def segment_spatial(img, model, segments_order):
    """Cada región en su posición original, con el resto en negro."""
    return _isolate(img, _predict_mask(img, model), segments_order)


def segment_crop_bbox(img, model, segments_order, padding_ratio=0.15):
    """Igual que segment_spatial, pero recorta cada segmento a su bounding box
    (+ padding relativo), sin preservar la posición espacial original.
    Espejo de apply_mask_crop_bbox en src/preprocessing/04_segment_images.py."""
    h0, w0 = img.shape
    mask = _predict_mask(img, model)
    segments = _isolate(img, mask, segments_order)
    for cid, name in enumerate(segments_order, start=1):
        ys, xs = np.where(mask == cid)
        if len(xs) == 0:
            segments[name] = np.zeros((1, 1, 3), dtype=np.uint8)
            continue
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        pad_x = int(round((x1 - x0 + 1) * padding_ratio))
        pad_y = int(round((y1 - y0 + 1) * padding_ratio))
        segments[name] = segments[name][
            max(0, y0 - pad_y) : min(h0 - 1, y1 + pad_y) + 1, max(0, x0 - pad_x) : min(w0 - 1, x1 + pad_x) + 1
        ]
    return segments


def get_segments(img, model, segments_order, cfg):
    """Dispatcher: elige spatial o cropped según cfg.SEGMENT_MODE
    (default 'spatial' — compatibilidad con experimentos existentes)."""
    if getattr(cfg, "SEGMENT_MODE", "spatial") == "cropped":
        return segment_crop_bbox(img, model, segments_order, getattr(cfg, "SEGMENT_CROP_PADDING", 0.15))
    return segment_spatial(img, model, segments_order)


def normalize_image(img):
    return img.astype("float32") / 255.0


# ─── Argumentos y datos ───────────────────────────────────────────────────────────────────
def validation_parser(descripcion):
    """Argumentos comunes de 07, 08 y 10."""
    parser = argparse.ArgumentParser(description=descripcion)
    parser.add_argument("--experiment", type=int, required=True)
    parser.add_argument(
        "--preproc",
        choices=sorted(VARIANTES),
        default="actual",
        help="Preprocesamiento: el mismo con el que se entrenó el modelo",
    )
    return parser


def datos_de_validacion(rows, trues, preds, failed, preproc, segmentador):
    """MAE y los bloques "scatter" y "summary" de plot_data.json que escriben 07 y 08."""
    mae = np.mean(np.abs(np.array(preds) - np.array(trues))) if preds else np.nan
    scatter = {
        "ids": [r["id"] for r in rows],
        "trues": [float(v) for v in trues],
        "preds": [float(v) for v in preds],
    }
    summary = {
        "processed": len(rows),
        "failed": len(failed),
        "mae": float(mae) if preds else None,
        "preproc": preproc,
        "segmentador": segmentador,
    }
    return mae, scatter, summary


def parse_age_to_months(age_str):
    """Convierte edad a meses. Maneja años enteros (≤20), formato 'A,M' y valores ya en meses (>20)."""
    if pd.isnull(age_str):
        return np.nan
    if isinstance(age_str, (int, float)):
        return float(age_str) * 12 if age_str <= 20 else float(age_str)
    s = str(age_str).replace('"', "").strip()
    try:
        if "," in s:
            y, m = s.split(",")
            return int(y) * 12 + int(m)
        num = float(s)
        return num * 12 if num <= 20 else num
    except ValueError:
        return np.nan


# ─── Saliencia y figuras ─────────────────────────────────────────────────────
def compute_saliency_map(model, inputs):
    import tensorflow as tf  # noqa: PLC0415

    img_t = inputs[0]
    with tf.GradientTape() as tape:
        tape.watch(img_t)
        preds = model(inputs, training=False)
        score = tf.reshape(preds, [-1])[0]
    grads = tape.gradient(score, img_t)[0]
    sal = tf.reduce_max(tf.abs(grads), axis=-1)
    return (sal / (tf.reduce_max(sal) + 1e-8)).numpy()


def overlay_masked(base_img, heatmap, alpha=0.4):
    colored = cv2.applyColorMap((heatmap * 255).astype(np.uint8), cv2.COLORMAP_JET)
    colored = cv2.resize(colored, (base_img.shape[1], base_img.shape[0])).astype(np.float32)
    result = base_img.astype(np.float32)
    mask = heatmap >= np.percentile(heatmap, 97)
    result[mask] = result[mask] * (1 - alpha) + colored[mask] * alpha
    return np.clip(result, 0, 255).astype(np.uint8)


def create_sample_table(text, img, path, fontsize=16):
    fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    ax[0].axis("off")
    ax[0].text(0.5, 0.5, text, ha="center", va="center", fontsize=fontsize, wrap=True)
    ax[1].axis("off")
    ax[1].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close(fig)


def pastel_de_sexo(values, labels):
    """Pastel de sexo con el estilo de las validaciones, en los ejes actuales (también lo usa generate_plots)."""
    _, texts, autotexts = plt.pie(
        values,
        labels=labels,
        autopct="%1.1f%%",
        startangle=90,
        colors=[cm.tab10(0), cm.tab10(1)],
        textprops={"fontsize": 14},
    )
    for t in texts:
        t.set_fontsize(16)
    for at in autotexts:
        at.set_fontsize(15)
        at.set_color("white")
        at.set_weight("bold")


def plot_gender_pie(gender_counts, path):
    plt.figure(figsize=(5, 5))
    pastel_de_sexo(gender_counts.values, gender_counts.index)
    plt.title("Distribución de Sexo (Validación)", fontsize=16, weight="bold")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_summary_table(summary_data, titulo, path):
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.axis("off")
    tbl = ax.table(cellText=summary_data, cellLoc="center", loc="center", colWidths=[0.36, 0.24])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(16)
    for i in range(len(summary_data)):
        for j in range(2):
            cell = tbl[(i, j)]
            cell.set_facecolor("#4062bb" if i == 0 else ("#dbe2ef" if i % 2 else "#f9f7f7"))
            if i == 0:
                cell.set_text_props(weight="bold", color="white")
            cell.set_edgecolor("#112d4e")
    tbl.scale(1.3, 1.7)
    plt.title(titulo, fontsize=19, weight="bold", color="#112d4e", pad=18)
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close(fig)
