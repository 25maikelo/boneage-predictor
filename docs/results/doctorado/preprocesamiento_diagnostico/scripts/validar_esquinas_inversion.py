"""
Segunda alternativa a verificar_inversion() en 02_frame_and_zoom.py (hallazgo 7). La
regla de mayoria sobre todo el borde (validar_mayoria_inversion.py) se descarto: rompia
~600 imagenes para arreglar 80. Esta prueba usa muestreo de esquinas en vez de revisar
el borde completo, tecnica usada para estimacion de fondo en otros dominios (perfilado
de haces laser, estandar ISO 11146-3, corner_fraction=0.035 por default; estimacion de
fondo en vigilancia; segmentacion de ceramica): se asume que el fondo esta representado
de forma mas confiable en las 4 esquinas que en el borde completo, porque evita que un
artefacto puntual en cualquier parte del borde (letra "L" de la etiqueta, ruido, marca)
dispare una inversion incorrecta.

No modifica el pipeline de produccion. Compara, sobre los mismos 220 descartes reales y
la misma muestra de control de 3,000 "ok" (random_state=42) usada en
validar_mayoria_inversion.py, cuantas imagenes cambian de estado con la regla de
esquinas en vez de la regla actual ("any" pixel del borde completo).

Uso:
    python docs/results/doctorado/preprocesamiento_diagnostico/scripts/validar_esquinas_inversion.py
"""
import os, sys, json, random

PROJECT_ROOT = "/lustre/home/mlozano/boneage-predictor"
sys.path.insert(0, PROJECT_ROOT)
OUT_DIR = os.path.join(PROJECT_ROOT, "docs/results/doctorado/preprocesamiento_diagnostico")

import cv2
import numpy as np

from config.paths import RAW_IMAGES_DIR

RANDOM_SEED = 42
OK_SAMPLE_SIZE = 3000  # misma muestra de control que validar_mayoria_inversion.py
CORNER_FRAC = 0.035  # ISO 11146-3, fraccion del alto/ancho por esquina


def verificar_inversion_any(thresh):
    """Logica actual en produccion."""
    bordes = (
        np.any(thresh[0, :] == 255) or np.any(thresh[-1, :] == 255) or
        np.any(thresh[:, 0] == 255) or np.any(thresh[:, -1] == 255)
    )
    if bordes:
        thresh = cv2.bitwise_not(thresh)
    return thresh


def verificar_inversion_esquinas(thresh, corner_frac=CORNER_FRAC):
    """Propuesta: invertir solo si la MAYORIA de los pixeles en las 4 esquinas
    (no el borde completo) son blancos."""
    h, w = thresh.shape
    ch = max(1, int(round(h * corner_frac)))
    cw = max(1, int(round(w * corner_frac)))
    corners = np.concatenate([
        thresh[:ch, :cw].ravel(),
        thresh[:ch, -cw:].ravel(),
        thresh[-ch:, :cw].ravel(),
        thresh[-ch:, -cw:].ravel(),
    ])
    frac_blanco = np.mean(corners == 255)
    if frac_blanco > 0.5:
        thresh = cv2.bitwise_not(thresh)
    return thresh


def rotar_y_recortar(img, kernel_size=(9, 9), dilation_iters=4, inversion_fn=verificar_inversion_any):
    """Replica rotar_y_recortar de 02_frame_and_zoom.py, con la funcion de
    inversion intercambiable. Devuelve (crop_size_frac, estado)."""
    h, w = img.shape
    blur = cv2.GaussianBlur(img, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh = inversion_fn(thresh)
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


def main():
    from config.paths import IMAGES_DIR
    fallbacks = json.load(open(os.path.join(IMAGES_DIR, "crop_fallbacks.json"), encoding="utf-8"))
    discard_files = sorted(fallbacks.keys())
    all_files = sorted(os.listdir(RAW_IMAGES_DIR))
    ok_pool = sorted(set(all_files) - set(discard_files))
    random.seed(RANDOM_SEED)
    ok_files = sorted(random.sample(ok_pool, min(OK_SAMPLE_SIZE, len(ok_pool))))

    print(f"Dataset completo: {len(all_files)} ({len(discard_files)} discard_area, "
          f"{len(ok_pool)} ok totales, muestra de control: {len(ok_files)})")

    def evaluar(files, inversion_fn):
        estados = {}
        for fn in files:
            img = cv2.imread(os.path.join(RAW_IMAGES_DIR, fn), cv2.IMREAD_GRAYSCALE)
            if img is None:
                estados[fn] = "no_load"
                continue
            _, estado = rotar_y_recortar(img, inversion_fn=inversion_fn)
            estados[fn] = estado
        return estados

    print("Evaluando los 220 discard_area con la regla actual (any) y la propuesta (esquinas)...")
    discard_any = evaluar(discard_files, verificar_inversion_any)
    discard_esquinas = evaluar(discard_files, verificar_inversion_esquinas)

    print(f"Evaluando los {len(ok_files)} 'ok' de control con ambas reglas (confirmar que no haya regresiones)...")
    ok_any = evaluar(ok_files, verificar_inversion_any)
    ok_esquinas = evaluar(ok_files, verificar_inversion_esquinas)

    recuperados = [fn for fn in discard_files if discard_any[fn] != "ok" and discard_esquinas[fn] == "ok"]
    sigue_mal = [fn for fn in discard_files if discard_esquinas[fn] != "ok"]
    regresiones = [fn for fn in ok_files if ok_any[fn] == "ok" and ok_esquinas[fn] != "ok"]

    summary = {
        "corner_frac": CORNER_FRAC,
        "n_discard_total": len(discard_files),
        "n_recuperados_a_ok": len(recuperados),
        "pct_recuperados": 100 * len(recuperados) / len(discard_files),
        "n_sigue_discard_o_peor": len(sigue_mal),
        "n_ok_total_evaluado": len(ok_files),
        "n_regresiones_en_ok": len(regresiones),
        "pct_regresiones": 100 * len(regresiones) / len(ok_files),
        "archivos_recuperados": recuperados,
        "archivos_regresion": regresiones[:50],
        "archivos_sigue_mal_estado": {fn: discard_esquinas[fn] for fn in sigue_mal[:50]},
    }

    out_path = os.path.join(OUT_DIR, "results_json", "validacion_esquinas_inversion.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nGuardado en: {out_path}")


if __name__ == "__main__":
    main()
