"""
Tercera alternativa para el bug de franja de borde (hallazgo 7), esta vez ESPECIFICA a
los casos que fallan en vez de una regla global sobre todas las imagenes. Las dos
alternativas anteriores (regla de mayoria, muestreo de esquinas en verificar_inversion)
cambian la decision de polaridad para TODAS las imagenes y por eso rompen casos que hoy
funcionan bien. Esta propuesta no toca verificar_inversion() en absoluto: antes de
cualquier otra cosa, recorta corridas de columnas/filas casi puro negro que arrancan
desde cada borde (el borde negro solido de la placa/letterboxing). Para una imagen SIN
ese patron, el recorte es un no-op exacto (ningun pixel se quita): cero riesgo de
regresion en el resto del dataset, a diferencia de las dos alternativas anteriores.

No modifica el pipeline de produccion. Compara, sobre los mismos 220 descartes reales y
la misma muestra de control de 3,000 "ok" (random_state=42) usada en los dos
experimentos anteriores, cuantas imagenes cambian de estado.

Uso:
    python docs/results/doctorado/preprocesamiento_diagnostico/scripts/validar_recorte_borde_solido.py
"""
import os, sys, json, random

PROJECT_ROOT = "/lustre/home/mlozano/boneage-predictor"
sys.path.insert(0, PROJECT_ROOT)
OUT_DIR = os.path.join(PROJECT_ROOT, "docs/results/doctorado/preprocesamiento_diagnostico")

import cv2
import numpy as np

from config.paths import RAW_IMAGES_DIR

RANDOM_SEED = 42
OK_SAMPLE_SIZE = 3000  # misma muestra de control que los experimentos anteriores
UMBRAL_NEGRO = 10  # intensidad media por debajo de la cual una fila/columna cuenta como "borde solido"
MIN_FRAC_BORDE = 0.08  # no recortar nada si la corrida negra es menor a este % de la dimension
                        # (evita tocar margenes delgados normales, solo franjas grandes del bug)


def verificar_inversion(thresh):
    """Logica actual en produccion, sin cambios."""
    bordes = (
        np.any(thresh[0, :] == 255) or np.any(thresh[-1, :] == 255) or
        np.any(thresh[:, 0] == 255) or np.any(thresh[:, -1] == 255)
    )
    if bordes:
        thresh = cv2.bitwise_not(thresh)
    return thresh


def quitar_bordes_solidos(img, umbral=UMBRAL_NEGRO, min_frac=MIN_FRAC_BORDE):
    """Recorta corridas continuas de columnas/filas casi puro negro que arrancan
    desde cada uno de los 4 bordes, solo si la corrida alcanza min_frac de esa
    dimension (evita tocar margenes delgados normales). Nunca recorta mas de la
    mitad de cada dimension (limite de seguridad). Para una imagen sin bordes
    solidos SUSTANCIALES, no-op exacto."""
    h, w = img.shape
    col_means = img.mean(axis=0)
    row_means = img.mean(axis=1)

    left = 0
    while left < w // 2 and col_means[left] < umbral:
        left += 1
    if left < int(min_frac * w):
        left = 0

    right = w
    while right > w // 2 and col_means[right - 1] < umbral:
        right -= 1
    if (w - right) < int(min_frac * w):
        right = w

    top = 0
    while top < h // 2 and row_means[top] < umbral:
        top += 1
    if top < int(min_frac * h):
        top = 0

    bottom = h
    while bottom > h // 2 and row_means[bottom - 1] < umbral:
        bottom -= 1
    if (h - bottom) < int(min_frac * h):
        bottom = h

    return img[top:bottom, left:right]


def rotar_y_recortar(img, kernel_size=(9, 9), dilation_iters=4, quitar_borde=False):
    """Replica rotar_y_recortar de 02_frame_and_zoom.py. Si quitar_borde=True,
    aplica quitar_bordes_solidos() antes de todo lo demas. Devuelve (crop_size_frac,
    estado)."""
    if quitar_borde:
        img = quitar_bordes_solidos(img)
    h, w = img.shape
    if h == 0 or w == 0:
        return 0.0, "degenerate"

    blur = cv2.GaussianBlur(img, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh = verificar_inversion(thresh)
    kernel = np.ones(kernel_size, np.uint8)
    dilated = cv2.dilate(thresh, kernel, iterations=dilation_iters)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0, "no_contour"

    rect = cv2.minAreaRect(max(contours, key=cv2.contourArea))
    box = np.intp(cv2.boxPoints(rect))
    angle = rect[-1]
    w_rect, h_rect = rect[1]
    if w_rect < h_rect and abs(angle - 90) > 1.0:
        angle += 90
    if angle > 45:
        angle -= 90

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
        return 0.0, "degenerate"

    crop_size = (x1 - x0) * (y1 - y0)
    frac = crop_size / (h * w)
    if frac < 0.2:
        return frac, "discard_area"
    return frac, "ok"


MIN_FRAC_SWEEP = [0.0, 0.02, 0.03, 0.05, 0.08, 0.12, 0.15, 0.2]
N_OK_POOL_TOTAL = None  # se calcula en main() para extrapolar regresiones al dataset completo


def main():
    global N_OK_POOL_TOTAL
    from config.paths import IMAGES_DIR
    fallbacks = json.load(open(os.path.join(IMAGES_DIR, "crop_fallbacks.json"), encoding="utf-8"))
    discard_files = sorted(fallbacks.keys())
    all_files = sorted(os.listdir(RAW_IMAGES_DIR))
    ok_pool = sorted(set(all_files) - set(discard_files))
    N_OK_POOL_TOTAL = len(ok_pool)
    random.seed(RANDOM_SEED)
    ok_files = sorted(random.sample(ok_pool, min(OK_SAMPLE_SIZE, len(ok_pool))))

    print(f"Dataset completo: {len(all_files)} ({len(discard_files)} discard_area, "
          f"{len(ok_pool)} ok totales, muestra de control: {len(ok_files)})")

    def estado_sin_recorte(files):
        estados = {}
        for fn in files:
            img = cv2.imread(os.path.join(RAW_IMAGES_DIR, fn), cv2.IMREAD_GRAYSCALE)
            if img is None:
                estados[fn] = "no_load"
                continue
            _, estado = rotar_y_recortar(img, quitar_borde=False)
            estados[fn] = estado
        return estados

    def estado_con_recorte(files, min_frac):
        estados = {}
        for fn in files:
            img = cv2.imread(os.path.join(RAW_IMAGES_DIR, fn), cv2.IMREAD_GRAYSCALE)
            if img is None:
                estados[fn] = "no_load"
                continue
            img_t = quitar_bordes_solidos(img, min_frac=min_frac)
            h, w = img_t.shape
            if h == 0 or w == 0:
                estados[fn] = "degenerate"
                continue
            blur = cv2.GaussianBlur(img_t, (5, 5), 0)
            _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            thresh = verificar_inversion(thresh)
            kernel = np.ones((9, 9), np.uint8)
            dilated = cv2.dilate(thresh, kernel, iterations=4)
            contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                estados[fn] = "no_contour"
                continue
            rect = cv2.minAreaRect(max(contours, key=cv2.contourArea))
            box = np.intp(cv2.boxPoints(rect))
            angle = rect[-1]
            w_rect, h_rect = rect[1]
            if w_rect < h_rect and abs(angle - 90) > 1.0:
                angle += 90
            if angle > 45:
                angle -= 90
            cx, cy = w / 2, h / 2
            M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
            cos, sin = abs(M[0, 0]), abs(M[0, 1])
            new_w = int(h * sin + w * cos)
            new_h = int(h * cos + w * sin)
            M[0, 2] += (new_w / 2) - cx
            M[1, 2] += (new_h / 2) - cy
            ones = np.ones((len(box), 1))
            box_h = np.hstack([box, ones])
            box_r = np.dot(M, box_h.T).T.astype(int)
            x0, y0 = max(0, box_r[:, 0].min()), max(0, box_r[:, 1].min())
            x1, y1 = min(new_w, box_r[:, 0].max()), min(new_h, box_r[:, 1].max())
            if x0 >= x1 or y0 >= y1:
                estados[fn] = "degenerate"
                continue
            frac = (x1 - x0) * (y1 - y0) / (h * w)
            estados[fn] = "discard_area" if frac < 0.2 else "ok"
        return estados

    print("Evaluando estado actual (sin recorte de borde) para los 220 discard_area y la muestra ok...")
    discard_actual = estado_sin_recorte(discard_files)
    ok_actual = estado_sin_recorte(ok_files)

    resultados_por_umbral = []
    for min_frac in MIN_FRAC_SWEEP:
        print(f"Probando min_frac={min_frac} ...")
        discard_nuevo = estado_con_recorte(discard_files, min_frac)
        ok_nuevo = estado_con_recorte(ok_files, min_frac)

        recuperados = [fn for fn in discard_files if discard_actual[fn] != "ok" and discard_nuevo[fn] == "ok"]
        regresiones = [fn for fn in ok_files if ok_actual[fn] == "ok" and ok_nuevo[fn] != "ok"]
        pct_regresiones = 100 * len(regresiones) / len(ok_files)
        regresiones_extrapoladas = round(pct_regresiones / 100 * N_OK_POOL_TOTAL)

        fila = {
            "min_frac": min_frac,
            "n_recuperados": len(recuperados),
            "n_regresiones_muestra": len(regresiones),
            "pct_regresiones_muestra": round(pct_regresiones, 2),
            "regresiones_extrapoladas_dataset_completo": regresiones_extrapoladas,
            "balance_neto": len(recuperados) - regresiones_extrapoladas,
        }
        resultados_por_umbral.append(fila)
        print(fila)

    summary = {
        "umbral_negro": UMBRAL_NEGRO,
        "n_discard_total": len(discard_files),
        "n_ok_total_evaluado": len(ok_files),
        "n_ok_pool_completo": N_OK_POOL_TOTAL,
        "sweep": resultados_por_umbral,
    }

    out_path = os.path.join(OUT_DIR, "results_json", "validacion_recorte_borde_solido_sweep.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nGuardado en: {out_path}")


if __name__ == "__main__":
    main()
