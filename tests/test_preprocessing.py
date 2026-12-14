"""Una prueba por corrección del preprocesamiento y de la ruta del segmentador (T13, R4.1).

Cada prueba corre sobre el código actual y sobre la versión anterior a su commit de corrección: la
actual debe cumplir la propiedad y la anterior no, así la prueba demuestra que detecta el defecto.
C01 queda fuera: su lógica vive dentro de main() de 01_train_hand_detector.py.
"""
import cv2
import numpy as np
import pytest
from tests.conftest import mano

R02 = "src/preprocessing/02_frame_and_zoom.py"
R03 = "src/preprocessing/03_histogram_equalization.py"


def test_c04_rotar_no_pierde_la_mano_lejos_del_centro(cargar, recortar):
    """C04 (81f8f98): rotar sobre un lienzo ampliado. Contra 81f8f98^ se pierde el 18 % de la mano."""
    img = mano((240, 400), (90, 120), (70, 200), 30)
    total = (img > 120).sum()
    for rev, debe_conservar in ((None, True), ("81f8f98^", False)):
        estado, salida = recortar(cargar(R02, rev), img)
        assert estado == "ok"
        assert bool((salida > 120).sum() / total > 0.97) is debe_conservar, rev


def test_c05_rectangulo_alineado_no_se_gira_90_grados(cargar, recortar):
    """C05 (017d14e): con minAreaRect en 90° no se suma otro giro. Contra 017d14e^ la mano horizontal
    sale vertical."""
    img = mano((200, 300), (150, 100), (240, 120), 0)
    for rev, debe_seguir_horizontal in ((None, True), ("017d14e^", False)):
        estado, salida = recortar(cargar(R02, rev), img)
        assert estado == "ok"
        assert (salida.shape[1] > salida.shape[0]) is debe_seguir_horizontal, rev


def test_c06_los_oscuros_saturan_a_cero_sin_reflejarse(cargar):
    """C06 (018c402): recortar a [0, 255] en vez de convertScaleAbs. Contra 018c402^ el fondo oscuro
    (0–9) sale gris y la salida baja cuando la entrada sube."""
    for rev, debe_saturar in ((None, True), ("018c402^", False)):
        mod = cargar(R03, rev)
        salidas = [int(mod.ecualizacion_clahe(np.full((64, 64), v, np.uint8)).max()) for v in range(0, 30, 3)]
        monotona = all(a <= b for a, b in zip(salidas, salidas[1:]))
        assert (salidas[:3] == [0, 0, 0] and monotona) is debe_saturar, (rev, salidas)


def test_c02_clahe_usa_el_clip_limit_de_la_configuracion(cargar):
    """C02 (70e8a42): CLAHE con clipLimit 4.0, hoy CLAHE_CLIP_LIMIT de config/preprocessing.py. Contra
    70e8a42^ se usa 2.0."""
    from config import preprocessing as cfg

    assert cfg.CLAHE_CLIP_LIMIT == 4.0
    textura = cv2.GaussianBlur(np.random.default_rng(0).integers(0, 256, (128, 128)).astype(np.uint8), (9, 9), 0)
    clahe = cv2.createCLAHE(clipLimit=cfg.CLAHE_CLIP_LIMIT, tileGridSize=cfg.CLAHE_TILE_GRID_SIZE).apply(textura)
    mezcla = cv2.addWeighted(textura, 1 - cfg.BLEND_CLAHE_WEIGHT, clahe, cfg.BLEND_CLAHE_WEIGHT, 0)
    esperada = np.clip(mezcla.astype(np.float32) * cfg.FINAL_CONTRAST_ALPHA + cfg.FINAL_CONTRAST_BETA, 0, 255)
    for rev, debe_coincidir in ((None, True), ("70e8a42^", False)):
        salida = cargar(R03, rev).ecualizacion_clahe(textura)
        assert np.array_equal(salida, esperada.astype(np.uint8)) is debe_coincidir, rev


@pytest.mark.parametrize("prueba, rev_paths, rev_seg", [
    ("C03 (82da00e): SEGMENTATION_MODEL_PATH respeta HAND_DETECTOR_RUN", "82da00e^", None),
    ("C08 (4f91810): HAND_DETECTOR_RUN fijo en hand-detector_00", None, "4f91810^"),
])
def test_c03_c08_el_segmentador_usa_la_corrida_de_produccion(ruta_segmentador, prueba, rev_paths, rev_seg):
    """Con las corridas 00 y 34 presentes, la ruta debe ser la 00. Antes de C03 se ignoraba la corrida
    pedida y antes de C08 no había corrida pedida: en ambos casos salía la 34, la más nueva."""
    assert "hand-detector_00" in ruta_segmentador(), prueba
    assert "hand-detector_34" in ruta_segmentador(rev_paths, rev_seg), prueba
