# Cambios de código

> Un renglón por cambio de código del doctorado. Req = criterio de
> [requirements.md](../docs/specs/doctorado/requirements.md) (R4.1 corregir defecto con caso de prueba,
> R4.3 parámetros centralizados). Motivo = experimento de [README.md](README.md).

| ID | Fecha · commit | Archivo | Cambio | Motivo | Req | Efecto medido |
|---|---|---|---|---|---|---|
| C01 | 2026-10-11 · `91779b2` | `01_train_hand_detector.py` | Un solo generador de aumento para imagen y máscara | El entrenamiento con aumento colapsaba | R4.1 | Dice 0.19 → 0.91 (run 34) |
| C02 | 2026-10-14 · `70e8a42` | `02_frame_and_zoom.py`, `03_histogram_equalization.py` | CLAHE `clipLimit` 2.0 → 4.0 y registro de recortes fallidos | E13 | R4.1 | 10,717 de 12,811 con más contraste (E19) |
| C03 | 2026-10-14 · `82da00e` | `config/paths.py` | La ruta del segmentador respeta la corrida elegida | Usaba siempre la más nueva | R4.1 | — |
| C04 | 2026-10-14 · `81f8f98` | `02_frame_and_zoom.py` | Rotar sobre un lienzo ampliado | E14 | R4.1 | Afectaba a 817 de 12,811 (E19) |
| C05 | 2026-10-14 · `017d14e` | `02_frame_and_zoom.py` | Tolerancia en el ángulo de frontera de 90° | E15 | R4.1 | Afectaba a 362 de 12,811 (E19) |
| C06 | 2026-10-14 · `018c402` | `03_histogram_equalization.py` | Saturar a 0 en vez de reflejar los negros | E16 | R4.1 | Afectaba a 12,722 de 12,811 (E19) |
| C07 | 2026-10-14 · `085e55e` | `config/preprocessing.py` | 10 parámetros centralizados | Permitir ablaciones | R4.3 | Habilitó E18 |
| C08 | 2026-10-14 · `4f91810` | `config/segmentation.py` | Corrida del segmentador fija en `hand-detector_00` (antes, la más nueva) | Con los nombres de modelo corregidos, la elección automática tomaría `hand-detector_34`, una corrida desechable | R4.3 | — |
| C09 | 2026-12-17 · `c4f8fa3` | `config/paths.py`, `config/segmentation.py`, `01_train_hand_detector.py` | Segmentador activo: corrida 34; se comprueba su SHA-256 y entrenar ya no lo sobrescribe | E21 | R4.1 | El exp 27 vuelve a dar 16.38 en México |
| C10 | 2026-12-21 · `8b07f2a`, `af48377`, `66b260d` | `06_training.py`, `src/utils/reproducibilidad.py` | Semilla fija (42 por omisión) y operaciones deterministas; con `SEED` en el config, registro de con qué se entrenó; se respeta el `SEGMENTS_FOLDER` del config | Sin semilla, dos entrenamientos del exp 27 difieren mucho (E07) | R4.2 | Dos corridas de 1 época en nodos distintos: pesos idénticos |
| C11 | 2026-12-21 · `20bbaaa` | `src/preprocessing/transforms.py`, `02`, `03`, `07`, `08`, `10` | Recorte y ecualización en un solo módulo; la validación usa el de producción, o el anterior con `--preproc maestria` | La validación tenía copias anteriores a C02–C06 | R4.1 | Salida idéntica a la anterior; el modelo publicado repite 16.38 en México y 14.18 en RSNA |
| C12 | 2026-12-21 · `e16706c` | `src/utils/common.py`, `00`, `01`, `04`, `06`–`10` | Funciones compartidas una sola vez; un modelo de región dañado detiene `07` en vez de omitirse | Había hasta ocho copias, con diferencias | R3.3 | Predicciones idénticas; 16.38 en México |
| C13 | 2026-12-30 · `ac709b0` | `06_training.py`, `src/utils/mejor_epoca.py` | Se guarda la época con menor `val_loss`, no la última; la fusión y el ajuste fino parten de la mejor | En los exps 100 y 101 quedó la última época (E22) | R4.2 | E23 |

Con C02, C04, C05 y C06 se regeneraron las 12,811 imágenes (jobs SLURM 560591 y 561442):
recortes fallidos 641 → 220 (E19). La segmentación se regeneró con los pesos de la corrida 34 (job 566737,
[T4](../docs/specs/doctorado/tasks.md)): imágenes con alguna región vacía 130 → 38 (E20, [informe](05_segmentacion_regenerada/informe.md)).

Sin cambio de comportamiento (lint, comentarios o rutas en comentarios): `dc49090`, `ab408d5` (T10),
`3f4cff9` (T11), `f49af75` (T21, docstrings de 02–04) `7883dbd` (T22, rutas en comentarios) `97c27a4` (T25, estado) `c3d6562` y `feaf2e5` (solo documentación); T15: `82bef52` (formato, AST idéntico), `ac2daae` y `9f9cd59` (funciones compartidas, salidas idénticas).

Por un rebase, los registros citan otro commit con el mismo código: 100 y 101, `a514919` (hoy `af48377`); 102 y 103, `1ab7684` (hoy `ac709b0`).
