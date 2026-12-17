"""
Fuente única de verdad para todas las rutas del proyecto.
Todos los scripts importan rutas desde aquí.
"""
import hashlib
import os

from config.segmentation import HAND_DETECTOR_RUN, SEGMENTADORES_SHA256

# Raíz del proyecto (carpeta que contiene config/)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ============================================================
# DATOS
# ============================================================
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

# Imágenes (pipeline de preprocesamiento)
IMAGES_DIR           = os.path.join(DATA_DIR, "images")
RAW_IMAGES_DIR       = os.path.join(IMAGES_DIR, "raw")
CROPPED_IMAGES_DIR   = os.path.join(IMAGES_DIR, "cropped")
EQUALIZED_IMAGES_DIR = os.path.join(IMAGES_DIR, "equalized")
MASKS_DIR            = os.path.join(IMAGES_DIR, "masks")
SEGMENTED_IMAGES_DIR = os.path.join(IMAGES_DIR, "segmented")
SEGMENTED_CROPPED_IMAGES_DIR = os.path.join(IMAGES_DIR, "segmented_cropped")

# Datos de entrenamiento del detector de mano (LabelMe format)
HAND_DETECTOR_DIR             = os.path.join(DATA_DIR, "hand-detector")
HAND_DETECTOR_IMAGES_DIR      = os.path.join(HAND_DETECTOR_DIR, "images")
HAND_DETECTOR_ANNOTATIONS_DIR = os.path.join(HAND_DETECTOR_DIR, "annotations")

# Entrenamiento
TRAINING_DIR         = os.path.join(DATA_DIR, "training")
TRAINING_CSV         = os.path.join(TRAINING_DIR, "boneage-training-dataset.csv")
DATASET_ANALYSIS_DIR = os.path.join(TRAINING_DIR, "dataset_analysis")
BALANCED_DATASET_CSV = os.path.join(DATASET_ANALYSIS_DIR, "balanced_dataset.csv")

# Validación estándar
VALIDATION_DIR        = os.path.join(DATA_DIR, "validation")
VALIDATION_CSV        = os.path.join(VALIDATION_DIR, "validation_dataset.csv")
VALIDATION_IMAGES_DIR = os.path.join(VALIDATION_DIR, "images")

# Validación mexicana
MEX_DIR        = os.path.join(DATA_DIR, "mex-validation")
MEX_CSV        = os.path.join(MEX_DIR, "mex_dataset.csv")
MEX_IMAGES_DIR = os.path.join(MEX_DIR, "images")

# ============================================================
# MODELOS PRE-ENTRENADOS
# ============================================================
PRETRAINED_MODELS_DIR    = os.path.join(PROJECT_ROOT, "models")
HAND_DETECTOR_OUTPUT_DIR = os.path.join(PRETRAINED_MODELS_DIR, "hand-detector")


def get_segmentation_model_path(modelo=None):
    """Ruta del segmentador, después de comprobar que es el archivo esperado (T25).

    Args:
        modelo: corrida (ej. 'hand-detector_00'), ruta a su .h5, o None para la
                activa (HAND_DETECTOR_RUN). Nunca elige otra: si el archivo falta,
                o su SHA-256 no es el de SEGMENTADORES_SHA256, lanza un error.
    """
    modelo = modelo or HAND_DETECTOR_RUN
    if not modelo.endswith(".h5"):
        modelo = os.path.join(HAND_DETECTOR_OUTPUT_DIR, modelo, "models", "modelo_segmentacion.h5")
    path = os.path.join(PROJECT_ROOT, modelo)  # si modelo es absoluta, queda igual
    if not os.path.exists(path):
        raise FileNotFoundError(f"Falta el segmentador {path}")
    run = os.path.basename(os.path.dirname(os.path.dirname(path)))
    with open(path, "rb") as f:
        suma = hashlib.sha256(f.read()).hexdigest()
    if suma != SEGMENTADORES_SHA256.get(run):
        raise ValueError(f"El segmentador de {run} no es el registrado en config/segmentation.py "
                         f"(SEGMENTADORES_SHA256). SHA-256 encontrado: {suma}")
    return path


# ============================================================
# EXPERIMENTOS
# ============================================================
EXPERIMENTS_DIR = os.path.join(PROJECT_ROOT, "experiments")

# ============================================================
# LOGS
# ============================================================
LOGS_DIR = os.path.join(PROJECT_ROOT, "logs")
