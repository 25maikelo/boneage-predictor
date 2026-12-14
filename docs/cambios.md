# Cambios de código

> Un renglón por cambio de código del doctorado. Req = criterio de
> [requirements.md](planning/doctorado/requirements.md) (R4.1 corregir defecto con caso de prueba,
> R4.3 parámetros centralizados). Motivo = experimento de [experimentos.md](experimentos.md).

| ID | Fecha · commit | Archivo | Cambio | Motivo | Req | Efecto medido |
|---|---|---|---|---|---|---|
| C01 | 2026-10-11 · `91779b2` | `01_train_hand_detector.py` | Un solo generador de aumento para imagen y máscara | El entrenamiento con aumento colapsaba | R4.1 | Dice 0.19 → 0.91 (run 34) |
| C02 | 2026-10-14 · `70e8a42` | `02_frame_and_zoom.py`, `03_histogram_equalization.py` | CLAHE `clipLimit` 2.0 → 4.0 y registro de recortes fallidos | D04 | R4.1 | 10,717 de 12,811 con más contraste (D10) |
| C03 | 2026-10-14 · `82da00e` | `config/paths.py` | La ruta del segmentador respeta la corrida elegida | Usaba siempre la más nueva | R4.1 | — |
| C04 | 2026-10-14 · `81f8f98` | `02_frame_and_zoom.py` | Rotar sobre un lienzo ampliado | D05 | R4.1 | Afectaba a 817 de 12,811 (D10) |
| C05 | 2026-10-14 · `017d14e` | `02_frame_and_zoom.py` | Tolerancia en el ángulo de frontera de 90° | D06 | R4.1 | Afectaba a 362 de 12,811 (D10) |
| C06 | 2026-10-14 · `018c402` | `03_histogram_equalization.py` | Saturar a 0 en vez de reflejar los negros | D07 | R4.1 | Afectaba a 12,722 de 12,811 (D10) |
| C07 | 2026-10-14 · `085e55e` | `config/preprocessing.py` | 10 parámetros centralizados | Permitir ablaciones | R4.3 | Habilitó D09 |
| C08 | 2026-10-14 · `4f91810` | `config/segmentation.py` | Corrida del segmentador fija en `hand-detector_00` (antes, la más nueva) | Con los nombres de modelo corregidos, la elección automática tomaría `hand-detector_34`, una corrida desechable | R4.3 | — |

Con C02, C04, C05 y C06 se regeneraron las 12,811 imágenes (jobs SLURM 560591 y 561442):
recortes fallidos 641 → 220 (D10). La segmentación se regeneró con `hand-detector_00` (job 566737,
[T4](specs/doctorado/tasks.md)): 12,811 imágenes por región en `segmented/` y `segmented_cropped/`,
0 sin cargar; regiones vacías meñique 0, medio 34, pulgar 8, carpo 6 (antes 88, 34, 26, 39):
imágenes con alguna vacía 130 → 38. En 20 al azar (semilla 42), 2 con máscara fragmentada (6515, 11892).

Sin cambio de comportamiento (lint, comentarios o rutas en comentarios): `dc49090`, `ab408d5` (T10),
`3f4cff9` (T11) y `f49af75` (T21, docstrings de 02–04).
