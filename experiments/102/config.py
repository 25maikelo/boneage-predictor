# Experimento 102 — modelo A · referencia: regiones de la maestría (protocolo de T3).
# Repite el exp 100 guardando la mejor época y no la última (T26).
# Igual al exp 27 salvo SEGMENTS_FOLDER, SEGMENTATION_MODEL y SEED.

IMAGE_SIZE = (112, 112)
BASE_MODEL_CHOICE = "densenet121"
WEIGHTS = None
DENSE_UNITS = 256
DROPOUT_RATE = 0.5
NUM_LAYERS_UNFREEZE = 10

BATCH_SIZE = 32
EPOCHS_SEGMENT = 15
FUSION_EPOCHS = 20
FINE_TUNING_EPOCHS = 10
LEARNING_RATE = 0.001
OPTIMIZER_CHOICE = "adam"
TEST_SPLIT = 0.2

AGE_RANGE = (24, 216)
USE_GENDER = True
USE_AUGMENTATION = True

LOSS_FUNCTION_NAME = "attention_loss"
INITIAL_K = 3.0

AUG_RESCALE = 1.0 / 255
AUG_HORIZONTAL_FLIP = False
AUG_ROTATION_RANGE = 20
AUG_BRIGHTNESS_RANGE = [0.8, 1.2]
AUG_ZOOM_RANGE = 0.2

USE_WARMUP = False
WARMUP_EPOCHS = 5
WARMUP_INITIAL_LR = 1e-5

SEGMENTS_ORDER = ["pinky", "middle", "thumb", "wrist"]

MODEL_TYPE = "backbone"
USE_CROSS_VALIDATION = False
N_FOLDS = 5
FREEZE_EXTRACTORS = True
DATASET_PATH = "data/training/dataset_analysis/balanced_dataset.csv"
SEGMENT_MODE = "spatial"
SEGMENTATION_MODEL = "hand-detector_00"
SEGMENTS_FOLDER = "data/images/maestria_2026-06/segmented"
SEED = 42
