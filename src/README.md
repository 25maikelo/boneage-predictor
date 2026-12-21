# Pipeline — Bone Age Predictor

```
00 → 01 → 02 → 03 → 04 → 05 → 06 → 07 → 09 → 10
                                    ↓          ↓
                                    08 ────────┴→ 11
```

---

## Preprocesamiento

### 00 · Descarga del dataset
**Script:**
`src/preprocessing/00_download_dataset.py`

Descarga el dataset RSNA Bone Age desde Kaggle usando `kagglehub`.

**Salida:**
`data/images/raw/` — 13,014 imágenes PNG originales

---

### 01 · Entrenamiento del segmentador
**Script:**
`src/preprocessing/01_train_hand_detector.py`

Entrena el modelo UNet + MobileNetV2 para segmentación semántica de la mano en 4 regiones anatómicas. Cada ejecución genera un run en `models/hand-detector/hand-detector_NN/`.

**Entrada:**
`data/hand-detector/` — imágenes anotadas (LabelMe)

**Salida:**
`models/hand-detector/hand-detector_NN/models/modelo_segmentacion.h5`

**Tiempo:**
~29 min (GPU)

> El modelo activo es `hand-detector_34`, fijado en `HAND_DETECTOR_RUN` de `config/segmentation.py`; el del
> artículo es `hand-detector_00` (E21). Si el archivo falta o su SHA-256 no es el registrado ahí,
> `get_segmentation_model_path()` se detiene. Entrenar solo escribe en la carpeta de la corrida nueva.

---

### 02 · Recorte y zoom
**Script:**
`src/preprocessing/02_frame_and_zoom.py`

Rotación y recorte de las imágenes de rayos X. Incluye revisión manual de calidad (13 imágenes eliminadas, 190 volteadas — mano izquierda).
Rota sobre un lienzo ampliado (C04) y no suma un giro de 90° cuando el rectángulo ya está alineado (C05).
Las imágenes que no logra recortar se copian sin recortar y se registran con su causa en
`data/images/crop_fallbacks.json` (C02): 220 de 12,811 (E17, E19).

**Entrada:**
`data/images/raw/` (12,811 imágenes tras revisión)

**Salida:**
`data/images/cropped/` — 12,811 imágenes

**Tiempo:**
~19 min (CPU)

---

### 03 · Ecualización de histograma
**Script:**
`src/preprocessing/03_histogram_equalization.py`

Ecualización adaptativa CLAHE para mejorar el contraste de las radiografías. Los parámetros viven en
`config/preprocessing.py` (C07): `clipLimit` 4.0 (C02) y saturación a [0, 255] sin reflejar los negros (C06).

**Entrada:**
`data/images/cropped/`

**Salida:**
`data/images/equalized/` — 12,811 imágenes

**Tiempo:**
~11 min (CPU)

---

### 04 · Segmentación de imágenes
**Script:**
`src/preprocessing/04_segment_images.py`

Aplica el modelo de segmentación para extraer las 4 regiones anatómicas de cada imagen: `pinky`, `middle`, `thumb`, `wrist`. Genera también las máscaras de segmentación.

**Uso:**
`sbatch slurm/04_segment.slurm --mode both --padding 0.15`

- `--mode spatial` (por defecto): cada región conserva su posición en la imagen completa → `segmented/`.
- `--mode cropped`: cada región se recorta a su caja con `--padding` (fracción de la caja, 0.15) → `segmented_cropped/`. Una región no detectada se guarda como imagen de 1×1.
- `--mode both`: las dos salidas con una sola inferencia.

**Entrada:**
`data/images/equalized/`

**Salida:**
- `data/images/segmented/{pinky,middle,thumb,wrist}/` — 51,244 imágenes (12,811 × 4)
- `data/images/segmented_cropped/{pinky,middle,thumb,wrist}/` — 51,244 imágenes
- `data/images/masks/` — 12,811 máscaras PNG

**Modelo:**
`models/hand-detector/hand-detector_34/models/modelo_segmentacion.h5`

**Tiempo:**
~2h 05 min (GPU); 1 h 49 min con `--mode both` (T4, job 566737)

---

### Versiones de datos

| Versión | Carpetas | Preprocesamiento | Usada por |
|---|---|---|---|
| Maestría (jun 2026) | `data/images/maestria_2026-06/{segmented,segmented_cropped,masks}/` | Antes de C02–C08 | E07 y todos los experimentos ≤ 57 |
| Doctorado (dic 2026) | `data/images/{cropped,equalized}/` (oct 2026), `{segmented,segmented_cropped,masks}/` (T4) | Con C02–C08 | Reentrenamiento (T5) en adelante |

Los recortes y ecualizaciones de la maestría no se conservaron: las correcciones los sobrescribieron.
Para reproducir el modelo publicado (E07, exp 27), `SEGMENTS_FOLDER` debe apuntar a
`maestria_2026-06/segmented`: por defecto usa `data/images/segmented`, que ya es la versión del doctorado.
Igual con el exp 57, que fija `segmented_cropped`: debe apuntar a `maestria_2026-06/segmented_cropped`.

---

## Entrenamiento

### 05 · Análisis del dataset
**Script:**
`src/05_dataset_analysis.py`

**Uso:**
`python src/05_dataset_analysis.py --experiment N`

Filtra el CSV de entrenamiento para conservar solo imágenes con los 4 segmentos y edades con al menos 50 muestras. Genera el dataset balanceado.

**Entrada:**
`data/training/boneage-training-dataset.csv` (12,611 filas)

**Salida:**
`data/training/dataset_analysis/balanced_dataset.csv` (11,783 filas · 36 edades · rango 24–216 meses)

**Tiempo:**
~18 s

---

### 06 · Entrenamiento
**Script:**
`src/06_training.py`

**Uso:**
`python src/06_training.py --experiment N`

Entrena 4 modelos de segmento (uno por región anatómica) con K-Fold CV, luego construye y entrena el modelo de fusión. Soporta cinco modos vía `MODEL_TYPE` (ver [ARQUITECTURAS.md](ARQUITECTURAS.md) para el detalle de cada uno):

- `"backbone"` — red conocida, con o sin pesos previos según `WEIGHTS` (VGG16, DenseNet121, InceptionV3, ResNet50)
- `"simple_cnn"` — CNN desde cero con Flatten
- `"backbone_vectors"` — como `backbone`, pero la fusión recibe el vector intermedio (256-dim) en vez del escalar
- `"unified_cnn"` — las 4 ramas se entrenan end-to-end en una sola fase, sin segmento+fusión separados
- `"whole_hand"` — una sola rama sobre la mano completa, sin segmentar (baseline de comparación, no usa las 4 regiones)

**Fases:**
1. **Segmentos** — `EPOCHS_SEGMENT` épocas × 5 folds por segmento (4 segmentos)
2. **Fusión** — `FUSION_EPOCHS` épocas
3. **Fine-tuning** — `FINE_TUNING_EPOCHS` épocas con LR/10

> **Extractores congelados durante la fusión:** depende de `MODEL_TYPE` y `FREEZE_EXTRACTORS`.
> - `simple_cnn` / `backbone_vectors`: extractores congelados si `FREEZE_EXTRACTORS=True` (default); se descongelan en fine-tuning (`simple_cnn`) o permanecen según el flag (`backbone_vectors`).
> - `backbone`: `FREEZE_EXTRACTORS` no aplica (N/A) — toda la red (extractores + fusión) se entrena conjuntamente desde el inicio de la fase de fusión.

**Entrada:**
`data/images/segmented/`, CSV definido por `DATASET_PATH` (filtrado por `AGE_RANGE`)

**Salida:**
`experiments/N/models/`, `experiments/N/training_history/`

> **Nota:** por defecto `DATASET_PATH` es `data/training/boneage-training-dataset.csv` (raw). Los experimentos "balanceado" (39–41, 46) sobreescriben `DATASET_PATH` para usar `balanced_dataset.csv` (generado por el script 05).

---

## Validación y Análisis

### 07 · Validación estándar
**Script:**
`src/07_validation.py`

**Uso:**
`python src/07_validation.py --experiment N [--preproc maestria]`

Evalúa el modelo fusionado sobre el dataset de validación RSNA. Genera mapas de saliencia, scatter plots y tabla resumen.

> **Preprocesamiento (C11):** 07, 08 y 10 usan `src/preprocessing/transforms.py`, el mismo módulo que 02 y 03.
> `--preproc actual` (por omisión) es el corregido; `--preproc maestria`, el anterior. Usa siempre el del
> entrenamiento del modelo: para los experimentos de la maestría (01–60), `maestria` y, en su config,
> `SEGMENTATION_MODEL = "hand-detector_00"`. Las salidas guardan las dos cosas.

**Entrada:**
`data/validation/` (1,425 imágenes), `experiments/N/models/fusion_model`

**Salida:**
`experiments/N/validation/`

---

### 08 · Validación mexicana
**Script:**
`src/08_mex_validation.py`

**Uso:**
`python src/08_mex_validation.py --experiment N [--preproc maestria]`

Evalúa el modelo sobre el dataset de pacientes mexicanos (IMSS). Mide generalización geográfica.

**Entrada:**
`data/mex-validation/` (100 imágenes), `experiments/N/models/fusion_model`

**Salida:**
`experiments/N/mex-validation/`

---

### 09 · Análisis de desempeño
**Script:**
`src/09_performance_analysis.py`

**Uso:**
`python src/09_performance_analysis.py --experiment N`

Genera tabla comparativa de métricas, mapas de saliencia por segmento y análisis de errores.

**Entrada:**
`experiments/N/validation/`, `experiments/N/mex-validation/`

**Salida:**
`experiments/N/evaluation/`

---

### 10 · Análisis por rango de edad
**Script:**
`src/10_age_range_analysis.py`

**Uso:**
`python src/10_age_range_analysis.py --experiment N [--bin-size 12] [--dataset both]`

Descompone el error por intervalo de edad e identifica sesgos sistemáticos por rango etario.

**Entrada:**
`data/validation/`, `data/mex-validation/`, `experiments/N/models/`

**Salida:**
`experiments/N/age_range_analysis/`

---

### 11 · Validación pareada / ablación estadística
**Script:**
`src/11_paired_validation.py`

**Uso:**
`python src/11_paired_validation.py --experiments N1 N2 [N3 ...] [--source rsna|mex] [--test wilcoxon|bootstrap|both]`

Compara dos o más experimentos sobre los mismos pacientes (Wilcoxon + bootstrap pareado, corrección de Holm).

**Entrada:**
`experiments/N/validation/plot_data.json`, `experiments/N/mex-validation/plot_data.json` (requiere haber corrido 07/08 primero)

**Salida:**
Tabla impresa en consola; JSON opcional con `--output`

---

## Ejecución en Clúster (SLURM)

```bash
sbatch slurm/06_training.slurm N        # entrenamiento
sbatch slurm/07_validation.slurm N      # validación estándar
sbatch slurm/08_mex_validation.slurm N  # validación mexicana
sbatch slurm/09_performance_analysis.slurm N
sbatch slurm/10_age_range_analysis.slurm N 12 both  # análisis por rango de edad
sbatch slurm/11_paired_validation.slurm --experiments N1 N2  # validación pareada

bash scripts/quicktest.sh 99            # pipeline completo con datos mínimos
```

**Partición GPU** (`gpu`): nvd01, nvd02 — scripts 04, 06, 07, 08

**Partición CPU** (`q1`): quicktest y scripts ligeros
