"""Cuantas imagenes de la base completa afectaba cada causa corregida.

Para cada imagen raw se reproduce el recorte de 02_frame_and_zoom.py con la
logica anterior y la actual, y la ecualizacion de 03_histogram_equalization.py,
para contar sobre la misma base (todas las imagenes) cuantas afectaba cada causa:

  1. rotacion_canvas: con el canvas del mismo tamano que el original, la caja de
     la mano rotada se sale del canvas (se pierde contenido), con el angulo que
     calculaba la logica anterior (como corria antes). rotacion_canvas_aislado
     usa el angulo ya corregido, para separar este bug del de 90 grados.
  2. giro_90: la logica anterior del angulo de frontera da un angulo final distinto
     al de la logica actual (giro de 90 grados espurio).
  3. negros_reflejados: en la ecualizacion actual, algun pixel cumple
     blended*alpha+beta < 0, que convertScaleAbs reflejaba en vez de saturar a 0.
  4. clahe: contraste (std) de la salida de 03 con clipLimit=4.0 mayor que con 2.0.

Ademas guarda el estado del recorte (ok / discard_area / ...) con la logica
anterior completa (angulo anterior + canvas del mismo tamano) y con la actual.

Uso (desde la raiz del repo):
    python docs/results/doctorado/preprocesamiento_diagnostico/scripts/medir_afectacion_base_completa.py
"""
import os, sys, json
from multiprocessing import Pool

sys.path.insert(0, os.getcwd())
import cv2
import numpy as np

from config.paths import RAW_IMAGES_DIR
from config.preprocessing import (
    GAUSSIAN_BLUR_KERNEL, DILATION_KERNEL_SIZE, DILATION_ITERATIONS,
    ANGLE_BOUNDARY_TOLERANCE, MIN_CROP_AREA_RATIO, CLAHE_TILE_GRID_SIZE,
    BLEND_CLAHE_WEIGHT, FINAL_CONTRAST_ALPHA, FINAL_CONTRAST_BETA,
)

OUT = os.path.join(os.path.dirname(__file__), "..", "results_json", "afectacion_base_completa.json")


def verificar_inversion(thresh):
    bordes = (np.any(thresh[0, :] == 255) or np.any(thresh[-1, :] == 255) or
              np.any(thresh[:, 0] == 255) or np.any(thresh[:, -1] == 255))
    return cv2.bitwise_not(thresh) if bordes else thresh


def detect(img):
    blur = cv2.GaussianBlur(img, GAUSSIAN_BLUR_KERNEL, 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh = verificar_inversion(thresh)
    dilated = cv2.dilate(thresh, np.ones(DILATION_KERNEL_SIZE, np.uint8), iterations=DILATION_ITERATIONS)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    rect = cv2.minAreaRect(max(contours, key=cv2.contourArea))
    return rect, np.intp(cv2.boxPoints(rect))


def angulo(rect, corregido):
    a = rect[-1]
    w_r, h_r = rect[1]
    if w_r < h_r and (not corregido or abs(a - 90) > ANGLE_BOUNDARY_TOLERANCE):
        a += 90
    if a > 45:
        a -= 90
    return a


def caja_rotada(img, box, a, expandido):
    h, w = img.shape
    cx, cy = w / 2, h / 2
    M = cv2.getRotationMatrix2D((cx, cy), a, 1.0)
    W, H = w, h
    if expandido:
        cos, sin = abs(M[0, 0]), abs(M[0, 1])
        W, H = int(h * sin + w * cos), int(h * cos + w * sin)
        M[0, 2] += W / 2 - cx
        M[1, 2] += H / 2 - cy
    br = np.dot(M, np.hstack([box, np.ones((len(box), 1))]).T).T.astype(int)
    return br, W, H


def estado(img, box, a, expandido):
    """Estado del recorte sin hacer warpAffine (solo geometria de la caja)."""
    br, W, H = caja_rotada(img, box, a, expandido)
    if expandido:
        x0, y0 = max(0, br[:, 0].min()), max(0, br[:, 1].min())
        x1, y1 = min(W, br[:, 0].max()), min(H, br[:, 1].max())
        if x0 >= x1 or y0 >= y1:
            return "degenerate"
        area = (x1 - x0) * (y1 - y0)
    else:
        # logica anterior: sin acotar; indices negativos en el slicing de numpy
        x0, y0, x1, y1 = br[:, 0].min(), br[:, 1].min(), br[:, 0].max(), br[:, 1].max()
        if x0 >= x1 or y0 >= y1:
            return "degenerate"
        area = np.zeros((H, W), np.uint8)[y0:y1, x0:x1].size
    return "discard_area" if area < MIN_CROP_AREA_RATIO * img.size else "ok"


def ecualizar(img, clip):
    eq = cv2.createCLAHE(clipLimit=clip, tileGridSize=CLAHE_TILE_GRID_SIZE).apply(img)
    blended = cv2.addWeighted(img, 1 - BLEND_CLAHE_WEIGHT, eq, BLEND_CLAHE_WEIGHT, 0)
    adj = blended.astype(np.float32) * FINAL_CONTRAST_ALPHA + FINAL_CONTRAST_BETA
    return adj, np.clip(adj, 0, 255).astype(np.uint8)


def procesar(fn):
    img = cv2.imread(os.path.join(RAW_IMAGES_DIR, fn), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    r = {"file": fn}
    det = detect(img)
    if det is None:
        r.update(estado_anterior="no_contour", estado_actual="no_contour",
                 giro_90=False, rotacion_canvas=False)
        recorte = img
    else:
        rect, box = det
        a_ant, a_fix = angulo(rect, False), angulo(rect, True)
        r["giro_90"] = bool(abs(a_ant - a_fix) > 1e-6)
        fuera = lambda br, W, H: bool(br[:, 0].min() < 0 or br[:, 1].min() < 0 or
                                      br[:, 0].max() > W or br[:, 1].max() > H)
        # como corria antes (angulo anterior) y aislado (angulo ya corregido)
        r["rotacion_canvas"] = fuera(*caja_rotada(img, box, a_ant, False))
        r["rotacion_canvas_aislado"] = fuera(*caja_rotada(img, box, a_fix, False))
        r["estado_anterior"] = estado(img, box, a_ant, False)
        r["estado_actual"] = estado(img, box, a_fix, True)
        recorte = img
        if r["estado_actual"] == "ok":
            # recorte real de produccion para medir la ecualizacion
            h, w = img.shape
            br2, W2, H2 = caja_rotada(img, box, a_fix, True)
            M = cv2.getRotationMatrix2D((w / 2, h / 2), a_fix, 1.0)
            cos, sin = abs(M[0, 0]), abs(M[0, 1])
            M[0, 2] += W2 / 2 - w / 2
            M[1, 2] += H2 / 2 - h / 2
            rot = cv2.warpAffine(img, M, (W2, H2), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            x0, y0 = max(0, br2[:, 0].min()), max(0, br2[:, 1].min())
            x1, y1 = min(W2, br2[:, 0].max()), min(H2, br2[:, 1].max())
            recorte = rot[y0:y1, x0:x1]
    adj4, out4 = ecualizar(recorte, 4.0)
    _, out2 = ecualizar(recorte, 2.0)
    neg = float(np.mean(adj4 < 0))
    r["frac_pixeles_negros_reflejados"] = round(neg, 5)
    r["negros_reflejados"] = neg > 0
    r["std_clip2"] = round(float(out2.std()), 3)
    r["std_clip4"] = round(float(out4.std()), 3)
    r["clahe_mas_contraste"] = r["std_clip4"] > r["std_clip2"]
    return r


def main():
    files = sorted(os.listdir(RAW_IMAGES_DIR))
    n_proc = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    with Pool(n_proc) as p:
        res = [r for r in p.imap(procesar, files, chunksize=32) if r is not None]
    n = len(res)
    cnt = lambda k: sum(1 for r in res if r.get(k))
    est = lambda k, v: sum(1 for r in res if r.get(k) == v)
    neg = np.array([r["frac_pixeles_negros_reflejados"] for r in res])
    resumen = {
        "n_imagenes": n,
        "rotacion_canvas": cnt("rotacion_canvas"),
        "rotacion_canvas_aislado": cnt("rotacion_canvas_aislado"),
        "rotacion_canvas_y_giro_90": sum(1 for r in res if r.get("rotacion_canvas") and r.get("giro_90")),
        "giro_90": cnt("giro_90"),
        "negros_reflejados": cnt("negros_reflejados"),
        "negros_reflejados_mas_1pct_pixeles": sum(1 for r in res if r["frac_pixeles_negros_reflejados"] > 0.01),
        "negros_reflejados_frac_pixeles_mediana": float(np.median(neg)),
        "negros_reflejados_frac_pixeles_media": float(neg.mean()),
        "clahe_mas_contraste": cnt("clahe_mas_contraste"),
        "discard_area_anterior": est("estado_anterior", "discard_area"),
        "discard_area_actual": est("estado_actual", "discard_area"),
    }
    print(json.dumps(resumen, indent=1))
    with open(OUT, "w") as f:
        json.dump({"resumen": resumen, "imagenes": res}, f, indent=1)


if __name__ == "__main__":
    main()
