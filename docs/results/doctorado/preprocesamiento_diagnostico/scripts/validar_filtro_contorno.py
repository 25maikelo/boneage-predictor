"""
Cuarta alternativa para el bug de franja de borde (hallazgo 7), el candidato original
propuesto antes de explorar variantes de verificar_inversion(). No toca la decision de
inversion ni preprocesa la imagen: cambia unicamente la seleccion de contorno.

En vez de max(contours, key=cv2.contourArea), excluye primero los contornos con la
firma de franja de borde confirmada en la investigacion (aspecto >4:1, cubre >85% de
un lado de la imagen) y elige el mayor entre los que queden. Si TODOS los contornos
tienen esa firma (caso degenerado), usa el comportamiento actual sin cambios, para
nunca producir un resultado peor que hoy.

Para una imagen cuyo contorno mas grande no tiene esa forma (la inmensa mayoria del
dataset, incluida cualquier mano real), el filtro no cambia nada: cero riesgo de
regresion por diseño, a diferencia de las tres alternativas anteriores que ya se
descartaron.

No modifica el pipeline de produccion. Compara, sobre los mismos 220 descartes reales y
la misma muestra de control de 3,000 "ok" (random_state=42) usada en los experimentos
anteriores, cuantas imagenes cambian de estado.

Uso:
    python docs/results/doctorado/preprocesamiento_diagnostico/scripts/validar_filtro_contorno.py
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
ASPECT_MIN = 4.0
LONG_SIDE_FRAC_MIN = 0.85


def verificar_inversion(thresh):
    """Logica actual en produccion, sin cambios."""
    bordes = (
        np.any(thresh[0, :] == 255) or np.any(thresh[-1, :] == 255) or
        np.any(thresh[:, 0] == 255) or np.any(thresh[:, -1] == 255)
    )
    if bordes:
        thresh = cv2.bitwise_not(thresh)
    return thresh


def es_franja_de_borde(contour, h, w):
    rw, rh = cv2.minAreaRect(contour)[1]
    if rw == 0 or rh == 0:
        return False
    aspect = max(rw, rh) / max(min(rw, rh), 1)
    long_side_frac = max(rw, rh) / max(h, w)
    return aspect > ASPECT_MIN and long_side_frac > LONG_SIDE_FRAC_MIN


def elegir_contorno(contours, h, w, filtrar=True):
    if not filtrar:
        return max(contours, key=cv2.contourArea)
    candidatos = [c for c in contours if not es_franja_de_borde(c, h, w)]
    if not candidatos:
        candidatos = contours  # fallback: nunca peor que el comportamiento actual
    return max(candidatos, key=cv2.contourArea)


def rotar_y_recortar(img, kernel_size=(9, 9), dilation_iters=4, filtrar_contorno=False):
    """Replica rotar_y_recortar de 02_frame_and_zoom.py. Si filtrar_contorno=True,
    excluye contornos con forma de franja antes de elegir el de mayor area. Devuelve
    (crop_size_frac, estado)."""
    h, w = img.shape
    blur = cv2.GaussianBlur(img, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh = verificar_inversion(thresh)
    kernel = np.ones(kernel_size, np.uint8)
    dilated = cv2.dilate(thresh, kernel, iterations=dilation_iters)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0, "no_contour"

    biggest = elegir_contorno(contours, h, w, filtrar=filtrar_contorno)
    rect = cv2.minAreaRect(biggest)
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

    def evaluar(files, filtrar_contorno):
        estados = {}
        for fn in files:
            img = cv2.imread(os.path.join(RAW_IMAGES_DIR, fn), cv2.IMREAD_GRAYSCALE)
            if img is None:
                estados[fn] = "no_load"
                continue
            _, estado = rotar_y_recortar(img, filtrar_contorno=filtrar_contorno)
            estados[fn] = estado
        return estados

    print("Evaluando los 220 discard_area: actual vs. con filtro de contorno...")
    discard_actual = evaluar(discard_files, filtrar_contorno=False)
    discard_nuevo = evaluar(discard_files, filtrar_contorno=True)

    print(f"Evaluando los {len(ok_files)} 'ok' de control: actual vs. con filtro de contorno...")
    ok_actual = evaluar(ok_files, filtrar_contorno=False)
    ok_nuevo = evaluar(ok_files, filtrar_contorno=True)

    recuperados = [fn for fn in discard_files if discard_actual[fn] != "ok" and discard_nuevo[fn] == "ok"]
    sigue_mal = [fn for fn in discard_files if discard_nuevo[fn] != "ok"]
    regresiones = [fn for fn in ok_files if ok_actual[fn] == "ok" and ok_nuevo[fn] != "ok"]
    # cambios que no son ok->ok ni empeoran: por completitud, cualquier otro cambio de estado
    cualquier_cambio_ok = [fn for fn in ok_files if ok_actual[fn] != ok_nuevo[fn]]

    summary = {
        "aspect_min": ASPECT_MIN,
        "long_side_frac_min": LONG_SIDE_FRAC_MIN,
        "n_discard_total": len(discard_files),
        "n_recuperados_a_ok": len(recuperados),
        "pct_recuperados": 100 * len(recuperados) / len(discard_files),
        "n_sigue_discard_o_peor": len(sigue_mal),
        "n_ok_total_evaluado": len(ok_files),
        "n_regresiones_en_ok": len(regresiones),
        "pct_regresiones": 100 * len(regresiones) / len(ok_files),
        "n_cualquier_cambio_en_ok": len(cualquier_cambio_ok),
        "archivos_recuperados": recuperados,
        "archivos_regresion": regresiones,
        "archivos_sigue_mal_estado": {fn: discard_nuevo[fn] for fn in sigue_mal[:50]},
    }

    out_path = os.path.join(OUT_DIR, "results_json", "validacion_filtro_contorno.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nGuardado en: {out_path}")


if __name__ == "__main__":
    main()
