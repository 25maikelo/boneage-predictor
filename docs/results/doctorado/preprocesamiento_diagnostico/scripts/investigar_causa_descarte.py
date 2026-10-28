"""
Tarea 4.1.9 (tasks.md): investiga la causa de fondo del descarte en el recorte sobre
el dataset COMPLETO regenerado (no la muestra de 800), usando la lista real de
220 imagenes que cayeron en estado "discard_area" (data/images/crop_fallbacks.json),
con los 4 fixes geometricos ya aplicados en produccion.

El hallazgo 2 de diagnostico.md atribuyo los peores recortes a bajo contraste global
(muestra de 800, inspeccion de 5 casos). Aqui se verifica esa hipotesis sobre la
poblacion COMPLETA de descartes reales, no una muestra, midiendo:
  - Contraste global (desviacion estandar de intensidad) de la imagen raw.
  - Separabilidad de Otsu (criterio de varianza entre clases / varianza total en el
    umbral elegido, 0-1): que tan bien separa Otsu mano de fondo. Valores bajos
    indican que no hay dos modas claras (la hipotesis de "bajo contraste rompe Otsu").
Se compara contra un grupo control de imagenes que SI tuvieron estado "ok", mismo
tamano de muestra, random_state=42.

Uso:
    python docs/results/doctorado/preprocesamiento_diagnostico/scripts/investigar_causa_descarte.py
"""
import os, sys, json, random

PROJECT_ROOT = "/lustre/home/mlozano/boneage-predictor"
sys.path.insert(0, PROJECT_ROOT)
OUT_DIR = os.path.join(PROJECT_ROOT, "docs/results/doctorado/preprocesamiento_diagnostico")

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config.paths import RAW_IMAGES_DIR, IMAGES_DIR

RANDOM_SEED = 42
N_EXAMPLES = 5


def otsu_separability(img_gray):
    """Criterio de Otsu normalizado (varianza entre clases / varianza total) en el
    umbral que Otsu elige. 1.0 = separacion perfecta en dos modas; cerca de 0 = casi
    no hay separacion (una sola moda, consistente con bajo contraste global)."""
    hist = cv2.calcHist([img_gray], [0], None, [256], [0, 256]).flatten()
    p = hist / hist.sum()
    levels = np.arange(256)
    total_mean = np.sum(levels * p)
    total_var = np.sum(((levels - total_mean) ** 2) * p)
    if total_var == 0:
        return 0.0

    thresh, _ = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    t = int(thresh)
    w0 = np.sum(p[: t + 1])
    w1 = np.sum(p[t + 1 :])
    if w0 == 0 or w1 == 0:
        return 0.0
    mu0 = np.sum(levels[: t + 1] * p[: t + 1]) / w0
    mu1 = np.sum(levels[t + 1 :] * p[t + 1 :]) / w1
    between_var = w0 * w1 * (mu0 - mu1) ** 2
    return float(between_var / total_var)


def verificar_inversion(thresh):
    bordes = (
        np.any(thresh[0, :] == 255) or np.any(thresh[-1, :] == 255) or
        np.any(thresh[:, 0] == 255) or np.any(thresh[:, -1] == 255)
    )
    if bordes:
        thresh = cv2.bitwise_not(thresh)
    return thresh


def es_franja_de_borde(img_gray, kernel_size=(9, 9), dilation_iters=4):
    """Replica la deteccion de contorno de 02_frame_and_zoom.py y revisa si el
    contorno de mayor area tiene la firma de una franja de borde negro de la
    placa (aspecto >4:1, cubre >85% de un lado), en vez de la mano."""
    h, w = img_gray.shape
    blur = cv2.GaussianBlur(img_gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh = verificar_inversion(thresh)
    kernel = np.ones(kernel_size, np.uint8)
    dilated = cv2.dilate(thresh, kernel, iterations=dilation_iters)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return False
    biggest = max(contours, key=cv2.contourArea)
    rw, rh = cv2.minAreaRect(biggest)[1]
    if rw == 0 or rh == 0:
        return False
    aspect = max(rw, rh) / max(min(rw, rh), 1)
    long_side_frac = max(rw, rh) / max(h, w)
    return aspect > 4 and long_side_frac > 0.85


def image_stats(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    return {
        "contraste_std": float(np.std(img)),
        "otsu_separabilidad": otsu_separability(img),
        "franja_de_borde": es_franja_de_borde(img),
    }


def summarize(stats_list):
    arr = {k: np.array([s[k] for s in stats_list]) for k in ["contraste_std", "otsu_separabilidad"]}
    return {
        k: {
            "mean": float(v.mean()),
            "std": float(v.std()),
            "p10": float(np.percentile(v, 10)),
            "p50": float(np.percentile(v, 50)),
            "p90": float(np.percentile(v, 90)),
        }
        for k, v in arr.items()
    }


def main():
    random.seed(RANDOM_SEED)

    fallbacks_path = os.path.join(IMAGES_DIR, "crop_fallbacks.json")
    fallbacks = json.load(open(fallbacks_path, encoding="utf-8"))
    discard_files = sorted(fallbacks.keys())
    print(f"Imagenes en discard_area (produccion completa): {len(discard_files)}")

    all_files = set(os.listdir(RAW_IMAGES_DIR))
    ok_pool = sorted(all_files - set(discard_files))
    control_files = random.sample(ok_pool, len(discard_files))
    print(f"Grupo control (estado ok, muestreo aleatorio): {len(control_files)}")

    discard_stats = []
    for fn in discard_files:
        s = image_stats(os.path.join(RAW_IMAGES_DIR, fn))
        if s is not None:
            s["file"] = fn
            discard_stats.append(s)

    control_stats = []
    for fn in control_files:
        s = image_stats(os.path.join(RAW_IMAGES_DIR, fn))
        if s is not None:
            s["file"] = fn
            control_stats.append(s)

    summary = {
        "n_discard": len(discard_stats),
        "n_control": len(control_stats),
        "discard_area": summarize(discard_stats),
        "control_ok": summarize(control_stats),
    }

    # Cuantos del grupo discard tienen contraste/separabilidad claramente mas bajo
    # que la mediana del grupo control (umbral: por debajo del p10 de control).
    control_contraste_p10 = summary["control_ok"]["contraste_std"]["p10"]
    control_separabilidad_p10 = summary["control_ok"]["otsu_separabilidad"]["p10"]
    n_bajo_contraste = sum(1 for s in discard_stats if s["contraste_std"] < control_contraste_p10)
    n_baja_separabilidad = sum(1 for s in discard_stats if s["otsu_separabilidad"] < control_separabilidad_p10)
    summary["n_discard_bajo_contraste_vs_p10_control"] = n_bajo_contraste
    summary["n_discard_baja_separabilidad_vs_p10_control"] = n_baja_separabilidad

    # Causa 2: contorno mas grande = franja de borde negro, no la mano.
    low_contrast_set = {s["file"] for s in discard_stats if s["contraste_std"] < control_contraste_p10}
    border_bug_set = {s["file"] for s in discard_stats if s["franja_de_borde"]}
    union = low_contrast_set | border_bug_set
    both = low_contrast_set & border_bug_set
    sin_explicar = set(discard_files) - union
    summary["causa_bajo_contraste"] = {"n": len(low_contrast_set), "pct": 100 * len(low_contrast_set) / len(discard_files)}
    summary["causa_franja_de_borde"] = {"n": len(border_bug_set), "pct": 100 * len(border_bug_set) / len(discard_files)}
    summary["ambas_causas"] = len(both)
    summary["al_menos_una_causa"] = {"n": len(union), "pct": 100 * len(union) / len(discard_files)}
    summary["sin_causa_identificada"] = {"n": len(sin_explicar), "pct": 100 * len(sin_explicar) / len(discard_files), "archivos": sorted(sin_explicar)}

    out_json = os.path.join(OUT_DIR, "results_json", "causa_descarte_produccion.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    # Histograma comparativo: contraste global, discard vs. control
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    d_contraste = [s["contraste_std"] for s in discard_stats]
    c_contraste = [s["contraste_std"] for s in control_stats]
    axes[0].hist(c_contraste, bins=30, alpha=0.6, label="control (ok)", color="#27ae60")
    axes[0].hist(d_contraste, bins=30, alpha=0.6, label="discard_area", color="#c0392b")
    axes[0].set_xlabel("Contraste global (std de intensidad)")
    axes[0].set_ylabel("Frecuencia")
    axes[0].set_title("Contraste: descarte vs. control")
    axes[0].legend()

    d_sep = [s["otsu_separabilidad"] for s in discard_stats]
    c_sep = [s["otsu_separabilidad"] for s in control_stats]
    axes[1].hist(c_sep, bins=30, alpha=0.6, label="control (ok)", color="#27ae60")
    axes[1].hist(d_sep, bins=30, alpha=0.6, label="discard_area", color="#c0392b")
    axes[1].set_xlabel("Separabilidad de Otsu (0-1)")
    axes[1].set_title("Separabilidad: descarte vs. control")
    axes[1].legend()

    plt.tight_layout()
    fig_path = os.path.join(OUT_DIR, "figures", "causa_descarte_produccion.png")
    plt.savefig(fig_path, dpi=150)
    plt.close()
    print(f"Figura guardada en: {fig_path}")

    # Ejemplos visuales: los N_EXAMPLES casos de discard_area con MAYOR contraste
    # (si incluso esos tienen bajo contraste real, refuerza la hipotesis; si tienen
    # contraste alto, senala una causa distinta no explicada por "bajo contraste").
    discard_sorted = sorted(discard_stats, key=lambda s: -s["contraste_std"])[:N_EXAMPLES]
    fig, axes = plt.subplots(1, N_EXAMPLES, figsize=(4 * N_EXAMPLES, 4.5))
    for ax, s in zip(axes, discard_sorted):
        img = cv2.imread(os.path.join(RAW_IMAGES_DIR, s["file"]), cv2.IMREAD_GRAYSCALE)
        ax.imshow(img, cmap="gray")
        ax.set_title(f"{s['file']}\nstd={s['contraste_std']:.1f}, sep={s['otsu_separabilidad']:.2f}", fontsize=9)
        ax.axis("off")
    plt.suptitle("Casos de discard_area con MAYOR contraste (los menos explicados por la hipotesis)")
    plt.tight_layout()
    fig2_path = os.path.join(OUT_DIR, "figures", "causa_descarte_casos_altos.png")
    plt.savefig(fig2_path, dpi=150)
    plt.close()
    print(f"Figura guardada en: {fig2_path}")


if __name__ == "__main__":
    main()
