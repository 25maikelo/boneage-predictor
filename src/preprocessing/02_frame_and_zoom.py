#!/usr/bin/env python3
"""
Paso 2: Rotación y recorte de imágenes de rayos X de mano.
Alinea horizontalmente el eje mayor de la mano y recorta el fondo.

Entrada:  data/images/raw/
Salida:   data/images/cropped/
          data/images/crop_fallbacks.json   (imágenes que no se pudieron recortar y su causa)

Uso:
    python src/preprocessing/02_frame_and_zoom.py
"""

import os
import sys
import json
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

import cv2

from config.paths import RAW_IMAGES_DIR, CROPPED_IMAGES_DIR, IMAGES_DIR
from src.preprocessing.transforms import recortar_actual
from src.utils.timing import report_timing, setup_logging

START_TIME = time.time()


def rotar_y_recortar(image_path, output_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"No se pudo cargar: {image_path}")
        return "no_load"
    salida, estado = recortar_actual(img)
    cv2.imwrite(output_path, salida)
    return estado


def procesar_todas():
    os.makedirs(CROPPED_IMAGES_DIR, exist_ok=True)
    files = [f for f in os.listdir(RAW_IMAGES_DIR) if f.lower().endswith(".png")]
    if not files:
        print(f"No se encontraron imágenes en {RAW_IMAGES_DIR}")
        return

    print(f"Procesando {len(files)} imágenes...")
    fallbacks = {}
    for i, fname in enumerate(files, 1):
        src = os.path.join(RAW_IMAGES_DIR, fname)
        dst = os.path.join(CROPPED_IMAGES_DIR, fname)
        estado = rotar_y_recortar(src, dst)
        if estado != "ok":
            fallbacks[fname] = estado
        if i % 500 == 0:
            print(f"  {i}/{len(files)} procesadas")

    print(f"Imágenes recortadas guardadas en: {CROPPED_IMAGES_DIR}")
    print(f"Imágenes sin recortar (fallback): {len(fallbacks)}/{len(files)}")

    fallbacks_path = os.path.join(IMAGES_DIR, "crop_fallbacks.json")
    with open(fallbacks_path, "w", encoding="utf-8") as f:
        json.dump(fallbacks, f, indent=2, ensure_ascii=False)
    print(f"Detalle de fallbacks guardado en: {fallbacks_path}")


if __name__ == "__main__":
    setup_logging("02_frame_and_zoom.py")
    procesar_todas()
    report_timing(START_TIME, "02_frame_and_zoom.py")
