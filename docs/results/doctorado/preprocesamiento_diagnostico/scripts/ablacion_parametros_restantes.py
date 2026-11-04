"""
Tarea 4.1.10 (tasks.md): ablacion de los 8 parametros de config/preprocessing.py que
quedaban sin barrer (solo CLAHE_CLIP_LIMIT y CLAHE_TILE_GRID_SIZE se habian ablacionado,
hallazgo 3 de diagnostico.md). Barrido uno-a-la-vez (los demas parametros quedan en su
valor actual de produccion) sobre la misma muestra de 800 imagenes raw, random_state=42,
usada en auditoria_preprocesamiento.py, para comparabilidad directa.

Replica la logica ACTUAL de produccion (con los fixes de canvas expandido y tolerancia
de angulo ya aplicados), no la version anterior a esos fixes.

02_frame_and_zoom.py:
  - GAUSSIAN_BLUR_KERNEL, DILATION_KERNEL_SIZE, DILATION_ITERATIONS: fill ratio y tasa
    de descarte del recorte resultante.
  - MIN_CROP_AREA_RATIO: sensibilidad de la tasa de descarte al umbral (recalculado
    sobre las fracciones de area ya computadas en el barrido anterior, sin re-procesar).
  - ANGLE_BOUNDARY_TOLERANCE: que fraccion de imagenes cambia su angulo final de rotacion
    respecto al valor actual.

03_histogram_equalization.py (con CLAHE_CLIP_LIMIT=4.0, CLAHE_TILE_GRID_SIZE=(8,8) fijos,
ya adoptados en el hallazgo 3):
  - BLEND_CLAHE_WEIGHT, FINAL_CONTRAST_ALPHA, FINAL_CONTRAST_BETA: contraste (std),
    entropia, tasa de saturacion del resultado final.

Uso:
    python docs/results/doctorado/preprocesamiento_diagnostico/scripts/ablacion_parametros_restantes.py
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

from config.paths import RAW_IMAGES_DIR
from config.preprocessing import (
    GAUSSIAN_BLUR_KERNEL, DILATION_KERNEL_SIZE, DILATION_ITERATIONS,
    ANGLE_BOUNDARY_TOLERANCE, MIN_CROP_AREA_RATIO,
    CLAHE_CLIP_LIMIT, CLAHE_TILE_GRID_SIZE, BLEND_CLAHE_WEIGHT,
    FINAL_CONTRAST_ALPHA, FINAL_CONTRAST_BETA,
)

RANDOM_SEED = 42
SAMPLE_SIZE = 800


# ---------------------------------------------------------------------------
# 02_frame_and_zoom.py: replica EXACTA de la logica actual de produccion
# (con canvas expandido y tolerancia de angulo), parametrizable.
# ---------------------------------------------------------------------------

def verificar_inversion(thresh):
    bordes = (
        np.any(thresh[0, :] == 255) or np.any(thresh[-1, :] == 255) or
        np.any(thresh[:, 0] == 255) or np.any(thresh[:, -1] == 255)
    )
    if bordes:
        thresh = cv2.bitwise_not(thresh)
    return thresh


def rotar_y_recortar(img, blur_kernel=GAUSSIAN_BLUR_KERNEL, kernel_size=DILATION_KERNEL_SIZE,
                      dilation_iters=DILATION_ITERATIONS, angle_tol=ANGLE_BOUNDARY_TOLERANCE):
    """Devuelve (crop, estado, angulo_final, frac_area)."""
    blur = cv2.GaussianBlur(img, blur_kernel, 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh = verificar_inversion(thresh)
    kernel = np.ones(kernel_size, np.uint8)
    dilated = cv2.dilate(thresh, kernel, iterations=dilation_iters)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img, "no_contour", None, 0.0

    rect = cv2.minAreaRect(max(contours, key=cv2.contourArea))
    box = np.intp(cv2.boxPoints(rect))
    angle = rect[-1]
    w_rect, h_rect = rect[1]
    if w_rect < h_rect and abs(angle - 90) > angle_tol:
        angle += 90
    if angle > 45:
        angle -= 90

    h, w = img.shape
    cx, cy = w / 2, h / 2
    M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    new_w = int(h * sin + w * cos)
    new_h = int(h * cos + w * sin)
    M[0, 2] += (new_w / 2) - cx
    M[1, 2] += (new_h / 2) - cy
    rotated = cv2.warpAffine(img, M, (new_w, new_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    ones = np.ones((len(box), 1))
    box_h = np.hstack([box, ones])
    box_r = np.dot(M, box_h.T).T.astype(int)
    x0, y0 = max(0, box_r[:, 0].min()), max(0, box_r[:, 1].min())
    x1, y1 = min(new_w, box_r[:, 0].max()), min(new_h, box_r[:, 1].max())
    if x0 >= x1 or y0 >= y1:
        return img, "degenerate", angle, 0.0

    cropped = rotated[y0:y1, x0:x1]
    frac = cropped.size / img.size
    estado = "discard_area" if frac < MIN_CROP_AREA_RATIO else "ok"
    return cropped, estado, angle, frac


def fill_ratio(crop_gray):
    blur = cv2.GaussianBlur(crop_gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh = verificar_inversion(thresh)
    return float(np.mean(thresh > 0))


def barrer_parametro_02(files, nombre, valores, kwarg_name):
    """Barre un parametro de rotar_y_recortar uno-a-la-vez. Devuelve dict de resultados
    por valor: tasa de descarte y fill ratio medio/mediana de los 'ok'."""
    resultados = {}
    for valor in valores:
        estados = []
        fill_ratios = []
        kwargs = {kwarg_name: valor}
        for fn in files:
            img = cv2.imread(os.path.join(RAW_IMAGES_DIR, fn), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            crop, estado, _, _ = rotar_y_recortar(img, **kwargs)
            estados.append(estado)
            if estado == "ok":
                fill_ratios.append(fill_ratio(crop))
        n = len(estados)
        n_ok = sum(1 for e in estados if e == "ok")
        resultados[str(valor)] = {
            "n": n,
            "tasa_descarte_pct": round(100 * (n - n_ok) / n, 2) if n else None,
            "fill_ratio_mean": round(float(np.mean(fill_ratios)), 4) if fill_ratios else None,
            "fill_ratio_median": round(float(np.median(fill_ratios)), 4) if fill_ratios else None,
        }
        print(f"  {nombre}={valor}: {resultados[str(valor)]}")
    return resultados


# ---------------------------------------------------------------------------
# 03_histogram_equalization.py: replica de la logica actual de produccion
# ---------------------------------------------------------------------------

def ecualizacion_clahe(img, blend=BLEND_CLAHE_WEIGHT, alpha=FINAL_CONTRAST_ALPHA, beta=FINAL_CONTRAST_BETA):
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID_SIZE)
    eq = clahe.apply(img)
    blended = cv2.addWeighted(img, 1 - blend, eq, blend, 0)
    adjusted = blended.astype(np.float32) * alpha + beta
    return np.clip(adjusted, 0, 255).astype(np.uint8)


def image_quality_metrics(img):
    std = float(np.std(img))
    hist = cv2.calcHist([img], [0], None, [256], [0, 256]).flatten()
    p = hist / hist.sum()
    p_nonzero = p[p > 0]
    entropy = float(-np.sum(p_nonzero * np.log2(p_nonzero)))
    clip_rate = float(np.mean((img <= 1) | (img >= 254)))
    return {"std": std, "entropy": entropy, "clip_rate": clip_rate}


def barrer_parametro_03(files, nombre, valores, kwarg_name):
    resultados = {}
    for valor in valores:
        metrics_list = []
        kwargs = {kwarg_name: valor}
        for fn in files:
            img = cv2.imread(os.path.join(RAW_IMAGES_DIR, fn), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            out = ecualizacion_clahe(img, **kwargs)
            metrics_list.append(image_quality_metrics(out))
        arr = {k: np.array([m[k] for m in metrics_list]) for k in ["std", "entropy", "clip_rate"]}
        resultados[str(valor)] = {
            "contraste_std_mean": round(float(arr["std"].mean()), 3),
            "entropia_mean": round(float(arr["entropy"].mean()), 3),
            "pct_saturados_mean": round(100 * float(arr["clip_rate"].mean()), 3),
        }
        print(f"  {nombre}={valor}: {resultados[str(valor)]}")
    return resultados


def main():
    random.seed(RANDOM_SEED)
    all_files = sorted(os.listdir(RAW_IMAGES_DIR))
    sample = random.sample(all_files, min(SAMPLE_SIZE, len(all_files)))
    print(f"Muestra: {len(sample)} de {len(all_files)} imagenes raw (seed={RANDOM_SEED})")

    resultados = {}

    print("\n--- GAUSSIAN_BLUR_KERNEL (actual: (5,5)) ---")
    resultados["GAUSSIAN_BLUR_KERNEL"] = barrer_parametro_02(
        sample, "blur_kernel", [(3, 3), (5, 5), (7, 7), (9, 9)], "blur_kernel")

    print("\n--- DILATION_KERNEL_SIZE (actual: (9,9)) ---")
    resultados["DILATION_KERNEL_SIZE"] = barrer_parametro_02(
        sample, "kernel_size", [(5, 5), (9, 9), (13, 13), (15, 15)], "kernel_size")

    print("\n--- DILATION_ITERATIONS (actual: 4) ---")
    resultados["DILATION_ITERATIONS"] = barrer_parametro_02(
        sample, "dilation_iters", [2, 3, 4, 6], "dilation_iters")

    print("\n--- ANGLE_BOUNDARY_TOLERANCE: sensibilidad del angulo final (actual: 1.0) ---")
    angulos_por_tolerancia = {}
    for tol in [0.5, 1.0, 2.0, 3.0, 5.0]:
        angulos = {}
        for fn in sample:
            img = cv2.imread(os.path.join(RAW_IMAGES_DIR, fn), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            _, _, angle, _ = rotar_y_recortar(img, angle_tol=tol)
            angulos[fn] = angle
        angulos_por_tolerancia[str(tol)] = angulos
    base = angulos_por_tolerancia[str(1.0)]
    sens_angulo = {}
    for tol_str, angulos in angulos_por_tolerancia.items():
        n_distinto = sum(
            1 for fn in sample
            if fn in angulos and fn in base and angulos[fn] is not None and base[fn] is not None
            and abs(angulos[fn] - base[fn]) > 0.01
        )
        pct = round(100 * n_distinto / len(sample), 2)
        sens_angulo[tol_str] = {"n_angulo_distinto_vs_actual": n_distinto, "pct": pct}
        print(f"  tolerancia={tol_str}: {sens_angulo[tol_str]}")
    resultados["ANGLE_BOUNDARY_TOLERANCE"] = sens_angulo

    print("\n--- MIN_CROP_AREA_RATIO: sensibilidad de la tasa de descarte (actual: 0.2) ---")
    fracs = {}
    for fn in sample:
        img = cv2.imread(os.path.join(RAW_IMAGES_DIR, fn), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        _, _, _, frac = rotar_y_recortar(img)
        fracs[fn] = frac
    sens_area = {}
    for umbral in [0.1, 0.15, 0.2, 0.25, 0.3]:
        n_descarte = sum(1 for f in fracs.values() if f < umbral)
        sens_area[str(umbral)] = {
            "n_descarte": n_descarte,
            "pct_descarte": round(100 * n_descarte / len(fracs), 2),
        }
        print(f"  umbral={umbral}: {sens_area[str(umbral)]}")
    resultados["MIN_CROP_AREA_RATIO"] = sens_area

    print("\n--- BLEND_CLAHE_WEIGHT (actual: 0.4) ---")
    resultados["BLEND_CLAHE_WEIGHT"] = barrer_parametro_03(
        sample, "blend", [0.0, 0.2, 0.4, 0.6, 0.8, 1.0], "blend")

    print("\n--- FINAL_CONTRAST_ALPHA (actual: 0.9) ---")
    resultados["FINAL_CONTRAST_ALPHA"] = barrer_parametro_03(
        sample, "alpha", [0.8, 0.9, 1.0, 1.1], "alpha")

    print("\n--- FINAL_CONTRAST_BETA (actual: -10) ---")
    resultados["FINAL_CONTRAST_BETA"] = barrer_parametro_03(
        sample, "beta", [-20, -10, 0, 10], "beta")

    out_path = os.path.join(OUT_DIR, "results_json", "ablacion_parametros_restantes.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(resultados, f, indent=2, ensure_ascii=False)
    print(f"\nGuardado en: {out_path}")

    # Figura resumen: 2x2 paneles para los parametros de 02 (fill ratio vs. valor)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, (nombre, actual) in zip(
        axes.flat,
        [("GAUSSIAN_BLUR_KERNEL", "(5, 5)"), ("DILATION_KERNEL_SIZE", "(9, 9)"),
         ("DILATION_ITERATIONS", "4"), ("MIN_CROP_AREA_RATIO", "0.2")],
    ):
        datos = resultados[nombre]
        xs = list(datos.keys())
        if nombre == "MIN_CROP_AREA_RATIO":
            ys = [datos[x]["pct_descarte"] for x in xs]
            ax.set_ylabel("% descarte")
        else:
            ys = [datos[x]["tasa_descarte_pct"] for x in xs]
            ax.set_ylabel("% descarte")
        colors = ["#c0392b" if x == actual else "#5b8ff9" for x in xs]
        ax.bar(xs, ys, color=colors)
        ax.set_title(f"{nombre} (actual={actual} en rojo)", fontsize=10)
        ax.tick_params(axis="x", rotation=30)
    plt.tight_layout()
    fig_path = os.path.join(OUT_DIR, "figures", "ablacion_parametros_02.png")
    plt.savefig(fig_path, dpi=150)
    plt.close()
    print(f"Figura guardada en: {fig_path}")

    # Figura resumen: 1x3 paneles para los parametros de 03 (contraste/entropia/saturacion)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for ax, (nombre, actual, metrica, ylabel) in zip(
        axes,
        [("BLEND_CLAHE_WEIGHT", "0.4", "contraste_std_mean", "Contraste (std)"),
         ("FINAL_CONTRAST_ALPHA", "0.9", "contraste_std_mean", "Contraste (std)"),
         ("FINAL_CONTRAST_BETA", "-10", "pct_saturados_mean", "% saturados")],
    ):
        datos = resultados[nombre]
        xs = list(datos.keys())
        ys = [datos[x][metrica] for x in xs]
        colors = ["#c0392b" if x == actual else "#5b8ff9" for x in xs]
        ax.bar(xs, ys, color=colors)
        ax.set_title(f"{nombre}\n(actual={actual} en rojo)", fontsize=10)
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=30)
    plt.tight_layout()
    fig_path = os.path.join(OUT_DIR, "figures", "ablacion_parametros_03.png")
    plt.savefig(fig_path, dpi=150)
    plt.close()
    print(f"Figura guardada en: {fig_path}")


if __name__ == "__main__":
    main()
