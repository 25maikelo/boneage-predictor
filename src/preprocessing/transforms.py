"""Recorte y ecualización de las radiografías, en un solo lugar (T16).

Dos variantes:
    actual    la de producción, con las correcciones C02–C06 (results/cambios.md)
    maestria  la anterior, con la que se obtuvieron los resultados publicados; solo para reproducirlos
Cada modelo se evalúa con la variante con la que se entrenó. Los parámetros están en config/preprocessing.py.
"""
import cv2
import numpy as np

from config import preprocessing as cfg


def _caja_de_la_mano(img, blur_kernel, kernel_size, dilation_iters):
    """minAreaRect del contorno más grande (Otsu, invertido si lo blanco toca el borde), o None."""
    blur = cv2.GaussianBlur(img, blur_kernel, 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if (np.any(thresh[0, :] == 255) or np.any(thresh[-1, :] == 255) or
            np.any(thresh[:, 0] == 255) or np.any(thresh[:, -1] == 255)):
        thresh = cv2.bitwise_not(thresh)
    dilated = cv2.dilate(thresh, np.ones(kernel_size, np.uint8), iterations=dilation_iters)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return cv2.minAreaRect(max(contours, key=cv2.contourArea)) if contours else None


def _girar_caja(rect, M):
    box = np.intp(cv2.boxPoints(rect))
    return np.dot(M, np.hstack([box, np.ones((len(box), 1))]).T).T.astype(int)


def recortar_actual(img):
    """(imagen, estado): alinea el eje mayor de la mano y recorta el fondo.

    Si el estado no es "ok" (no_contour, degenerate, discard_area), devuelve la imagen original."""
    rect = _caja_de_la_mano(img, cfg.GAUSSIAN_BLUR_KERNEL, cfg.DILATION_KERNEL_SIZE, cfg.DILATION_ITERATIONS)
    if rect is None:
        return img, "no_contour"
    (w_rect, h_rect), angle = rect[1], rect[-1]
    # angle==90 es lo que da minAreaRect si el rectángulo ya está alineado: sumar 90 lo giraría de más (C05)
    if w_rect < h_rect and abs(angle - 90) > cfg.ANGLE_BOUNDARY_TOLERANCE:
        angle += 90
    if angle > 45:
        angle -= 90

    h, w = img.shape
    cx, cy = w / 2, h / 2
    M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    # Lienzo ampliado a toda la imagen rotada, para no perder la mano si está lejos del centro (C04)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    new_w = int(h * sin + w * cos)
    new_h = int(h * cos + w * sin)
    M[0, 2] += (new_w / 2) - cx
    M[1, 2] += (new_h / 2) - cy
    rotated = cv2.warpAffine(img, M, (new_w, new_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    box_r = _girar_caja(rect, M)
    x0, y0 = max(0, box_r[:, 0].min()), max(0, box_r[:, 1].min())
    x1, y1 = min(new_w, box_r[:, 0].max()), min(new_h, box_r[:, 1].max())
    if x0 >= x1 or y0 >= y1:
        return img, "degenerate"
    cropped = rotated[y0:y1, x0:x1]
    if cropped.size < cfg.MIN_CROP_AREA_RATIO * img.size:
        return img, "discard_area"
    return cropped, "ok"


def recortar_maestria(img):
    """Recorte anterior a C04 y C05, con sus defectos a propósito: no corregir."""
    rect = _caja_de_la_mano(img, cfg.MAESTRIA_GAUSSIAN_BLUR_KERNEL, cfg.MAESTRIA_DILATION_KERNEL_SIZE,
                            cfg.MAESTRIA_DILATION_ITERATIONS)
    if rect is None:
        return img
    (w_rect, h_rect), angle = rect[1], rect[-1]
    if w_rect < h_rect:
        angle += 90
    if angle > 45:
        angle -= 90
    h, w = img.shape
    M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    rot = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    box_r = _girar_caja(rect, M)
    x0, y0 = box_r.min(axis=0)
    x1, y1 = box_r.max(axis=0)
    if x0 >= x1 or y0 >= y1:
        return img
    crop = rot[y0:y1, x0:x1]
    return crop if crop.size >= cfg.MAESTRIA_MIN_CROP_AREA_RATIO * img.size else img


def _clahe_mezclado(img, clip_limit, tile_grid, peso):
    eq = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid).apply(img)
    return cv2.addWeighted(img, 1 - peso, eq, peso, 0)


def ecualizar_actual(img):
    blended = _clahe_mezclado(img, cfg.CLAHE_CLIP_LIMIT, cfg.CLAHE_TILE_GRID_SIZE, cfg.BLEND_CLAHE_WEIGHT)
    # No usar cv2.convertScaleAbs: refleja los negativos (el fondo oscuro) en vez de saturarlos a 0 (C06)
    adjusted = blended.astype(np.float32) * cfg.FINAL_CONTRAST_ALPHA + cfg.FINAL_CONTRAST_BETA
    return np.clip(adjusted, 0, 255).astype(np.uint8)


def ecualizar_maestria(img):
    """Ecualización anterior a C02 y C06, con sus defectos a propósito: no corregir."""
    blended = _clahe_mezclado(img, cfg.MAESTRIA_CLAHE_CLIP_LIMIT, cfg.MAESTRIA_CLAHE_TILE_GRID_SIZE,
                              cfg.MAESTRIA_BLEND_CLAHE_WEIGHT)
    return cv2.convertScaleAbs(blended, alpha=cfg.MAESTRIA_FINAL_CONTRAST_ALPHA,
                               beta=cfg.MAESTRIA_FINAL_CONTRAST_BETA)


VARIANTES = {
    "actual": lambda img: ecualizar_actual(recortar_actual(img)[0]),
    "maestria": lambda img: ecualizar_maestria(recortar_maestria(img)),
}
