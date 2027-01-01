# Bone Age Predictor

Predicción de edad ósea mediante aprendizaje profundo sobre radiografías de mano.
El sistema segmenta la mano en 4 regiones anatómicas y entrena modelos independientes que se fusionan para la predicción final.

---

## Estructura del Proyecto

```
boneage-predictor/
├── config/
│   ├── paths.py           ← Todas las rutas (fuente única de verdad)
│   ├── experiment.py      ← Cargador de configuraciones de experimento
│   ├── preprocessing.py   ← Parámetros del recorte y la ecualización (02, 03)
│   └── segmentation.py    ← Hiperparámetros y corrida activa del detector de mano
├── src/
│   ├── preprocessing/
│   │   ├── 00_download_dataset.py      ← Descarga imágenes de Kaggle
│   │   ├── 01_train_hand_detector.py   ← Entrena U-Net segmentador
│   │   ├── 02_frame_and_zoom.py        ← Rotación y recorte
│   │   ├── 03_histogram_equalization.py← CLAHE
│   │   └── 04_segment_images.py        ← Segmentación en 4 regiones
│   ├── utils/
│   │   ├── common.py        ← Funciones compartidas por los scripts (modelos, segmentación, figuras)
│   │   ├── losses.py        ← Funciones de pérdida personalizadas
│   │   ├── fusion_utils.py  ← Capas de fusión con atención
│   │   └── timing.py        ← Reporte de tiempos y logging a archivo
│   ├── 05_dataset_analysis.py
│   ├── 06_training.py       ← 5 modos vía MODEL_TYPE, ver src/ARQUITECTURAS.md
│   ├── 07_validation.py
│   ├── 08_mex_validation.py
│   ├── 09_performance_analysis.py
│   ├── 10_age_range_analysis.py
│   └── 11_paired_validation.py
├── slurm/                  ← Scripts de SLURM (00–11, uno por paso de pipeline)
├── scripts/                ← Utilidades: datos, reportes, check_project.py, estado_fichas.py, revisar_docs.py
├── tests/                  ← Pruebas con pytest (correcciones del preprocesamiento, hooks, panel)
├── .claude/                ← Hooks de fichas y calidad, skills y panel de fichas
├── .githooks/              ← pre-commit (se instala con scripts/install_hooks.sh)
├── experiments/
│   └── NN/
│       └── config.py       ← Hiperparámetros del experimento N
├── data/                   ← (gitignored) Datos del pipeline
│   ├── images/             ← Imágenes en distintas etapas
│   ├── hand-detector/      ← Imágenes etiquetadas para el segmentador
│   ├── training/           ← CSVs de entrenamiento
│   ├── validation/         ← Dataset de validación estándar
│   └── mex-validation/     ← Dataset de validación mexicano
├── models/                 ← (gitignored) Segmentadores (hand-detector_NN) y pesos preentrenados
├── logs/                   ← (gitignored) Logs de ejecución
├── docs/                   ← Qué es el proyecto, su plan y los documentos formales
├── results/                ← Experimentos y resultados por etapa, y cambios de código
├── bibliografia/           ← Referencias comentadas
├── presentaciones/         ← Guion y diapositivas
├── pyproject.toml          ← Configuración de ruff y pytest
├── requirements.txt
└── requirements-dev.txt    ← ruff, pylint, pytest
```

> **Documentación completa**: este README cubre instalación y ejecución básica. Para
> qué es el proyecto y su plan, ver [`docs/README.md`](docs/README.md); para los resultados,
> [`results/README.md`](results/README.md).

---

## Pipeline

`00 → 04` preprocesan (descarga, segmentador, recorte, CLAHE, segmentación en 4 regiones),
`05 → 06` entrenan y `07 → 11` validan y analizan. Entradas, salidas, opciones y versiones de los
datos de cada script: [`src/README.md`](src/README.md).

---

## Instalación

> Todos los comandos se ejecutan desde el **root del proyecto** (`boneage-predictor/`).

El proyecto usa **TensorFlow 2.10** en todos los entornos para garantizar compatibilidad uniforme.
En equipos locales con GPU moderna (CUDA 12.x) la GPU no será utilizada — el código correrá en CPU.
En el clúster HPC con CUDA 11.4 la GPU sí funciona.

### Compatibilidad de versiones

| Componente | Versión | Motivo |
|---|---|---|
| TensorFlow | 2.10 | Última versión compatible con GPU en clúster (CUDA 11.4, driver 470) |
| numpy | 1.23.x | TF 2.10 no soporta numpy 2.x |
| opencv | 4.9.x | Compilado contra numpy 1.x; versiones ≥ 4.10 requieren numpy 2.x |
| keras | bundled | Viene incluido en TF 2.10 — **no instalar keras por separado** |

### 1. Requisitos previos

- Python **3.9** (recomendado para TF 2.10; versiones ≥ 3.11 pueden tener incompatibilidades)
- Git

### 2. Crear y activar el entorno virtual

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**Linux / macOS:**
```bash
python -m venv venv
source venv/bin/activate
```

El prompt cambiará a `(venv)` cuando esté activo.

### 3. Instalar dependencias

**Windows:**
```bash
python.exe -m pip install --upgrade pip
python.exe -m pip install -r requirements.txt
```

**Linux / macOS:**
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. GPU en clúster HPC (Leo Átrox / CADS)

El clúster tiene driver NVIDIA 470 (CUDA 11.4). Usar el entorno conda preconfigurado:

```bash
module load anaconda3/2024.02
conda activate boneage_gpu
```

Para recrear el entorno desde cero:
```bash
conda create -n boneage_gpu python=3.9 -y
conda activate boneage_gpu
mkdir -p $CONDA_PREFIX/etc/conda/activate.d
echo 'export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$CONDA_PREFIX/lib/' \
     > $CONDA_PREFIX/etc/conda/activate.d/env_vars.sh
conda install -c conda-forge cudatoolkit=11.2 cudnn=8.1 -y
pip install -r requirements.txt
```

### 5. Verificar instalación

```bash
python -c "import tensorflow as tf; print(tf.__version__); print(tf.config.list_physical_devices('GPU'))"
```

Debe imprimir `2.10.x` y la lista de GPUs (vacía si solo hay CPU).

---

## Pipeline Completo

Todos los scripts se ejecutan desde el **root del proyecto** con el entorno virtual activo.

### Ejecución Local

```bash
# Paso 0: Descargar dataset RSNA Bone Age desde Kaggle
python src/preprocessing/00_download_dataset.py

# Paso 1: Entrenar detector de mano (U-Net + MobileNetV2)
#         Datos: data/hand-detector/images/ + data/hand-detector/annotations/
python src/preprocessing/01_train_hand_detector.py

# Paso 2: Rotación y recorte de imágenes
python src/preprocessing/02_frame_and_zoom.py

# Paso 3: Ecualización de histograma (CLAHE)
python src/preprocessing/03_histogram_equalization.py

# Paso 4: Segmentación en 4 regiones anatómicas
python src/preprocessing/04_segment_images.py --mode both   # spatial y cropped

# Paso 5: Análisis y balanceo del dataset
python src/05_dataset_analysis.py --experiment 26

# Paso 6: Entrenamiento de segmentos + fusión
python src/06_training.py --experiment 26

# Paso 7: Validación sobre dataset estándar
python src/07_validation.py --experiment 26

# Paso 8: Validación sobre dataset mexicano
python src/08_mex_validation.py --experiment 26

# Paso 9: Análisis de desempeño (tabla + saliencias)
python src/09_performance_analysis.py --experiment 26

# Paso 10: Análisis por rango de edad
python src/10_age_range_analysis.py --experiment 26

# Paso 11: Validación pareada contra otro experimento
python src/11_paired_validation.py --experiments 26 37
```

Cada script crea un log en `logs/<script_name>_YYYYMMDD_HHMMSS.log`.

### Ejecución en Clúster SLURM

Los mismos pasos, con `sbatch`. El argumento opcional es el número de experimento.

```bash
sbatch slurm/00_download.slurm
sbatch slurm/01_hand_detector.slurm
sbatch slurm/02_frame_and_zoom.slurm
sbatch slurm/03_histogram_equalization.slurm
sbatch slurm/04_segment.slurm --mode both
sbatch slurm/05_dataset_analysis.slurm 26
sbatch slurm/06_training.slurm 26
sbatch slurm/07_validation.slurm 26
sbatch slurm/08_mex_validation.slurm 26
sbatch slurm/09_performance_analysis.slurm 26
sbatch slurm/10_age_range_analysis.slurm 26
sbatch slurm/11_paired_validation.slurm --experiments 26 37
```

---

## Calidad de código y hooks

`bash scripts/install_hooks.sh` instala las herramientas (`requirements-dev.txt`) y activa el hook
`pre-commit`, que revisa los archivos de cada commit con `ruff`, `scripts/check_project.py` y la
detección de duplicados de `pylint`. Pruebas: `venv/bin/pytest`.

Al abrir Claude Code **dentro de este directorio**, `.claude/settings.json` activa además:
`task-guard` (hace cumplir las fichas de `docs/specs/*/tasks.md` en ramas `<rama>-T<n>` y registra las
frases de autorización en `.git/claude-task-guard.json`), la revisión de cada `.py` editado y una
puerta de calidad al terminar cada respuesta.

**Panel de fichas.** Claude Code carga solo el mod `.claude/skills/boneage-fichas/`: un panel con la
ficha activa (paso, presupuesto, aprobación, archivos fuera de Archivos), las fichas y sus esperas, las
autorizaciones vigentes, las ramas de tarea, los trabajos de SLURM de los últimos 3 días y la actividad.
Se actualiza al terminar cada respuesta; `/fichas` lo abre si se cerró. En una rama de tarea muestra
`T<n> · usadas/presupuesto` en la barra de estado y avisa sobre el prompt si falta `apruebo`, se pasa
del 80 % del presupuesto o hay archivos fuera. Los datos salen de `scripts/estado_fichas.py`.

**Documentación al día.** `venv/bin/python scripts/revisar_docs.py` dice qué está desactualizado en
los `.md` (enlaces y rutas rotas, límites de líneas, commits de código sin fila en `results/cambios.md`,
etapas sin enlace en `results/README.md`, fichas terminadas que siguen pendientes en `docs/plan.md`) sin
cambiar nada; el panel muestra
cuántos avisos hay. La skill `/actualizar-docs` los corrige. Se corre en `master` después de integrar
cada ficha, con su propio commit `docs:`.

---

## Configuración

### Rutas: `config/paths.py`

Fuente única de verdad para todas las rutas del proyecto.
**No edites rutas en los scripts individuales**, edita solo este archivo.

### Hiperparámetros del segmentador: `config/segmentation.py`

Controla el entrenamiento del modelo U-Net (script 01).
Edita este archivo para cambiar `EPOCHS`, `BATCH_SIZE`, `LEARNING_RATE`, etc.

### Hiperparámetros del preprocesamiento: `config/preprocessing.py`

Controla el recorte/rotación (script 02) y la ecualización CLAHE (script 03): kernel de blur,
dilatación, tolerancia del ángulo, área mínima de recorte, `clipLimit`/`tileGridSize` de CLAHE,
mezcla con la imagen original y ajuste final de contraste. Pensado para ablaciones futuras.

### Hiperparámetros por experimento: `experiments/<N>/config.py`

Cada experimento tiene su propio archivo. Para crear uno nuevo:

```bash
cp experiments/26/config.py experiments/27/config.py
# Edita experiments/27/config.py
python src/06_training.py --experiment 27
```

Variables clave:

| Variable | Descripción |
|---|---|
| `MODEL_TYPE` | Modo de arquitectura: `backbone`, `simple_cnn`, `backbone_vectors`, `unified_cnn`, `whole_hand`. Ver [`src/ARQUITECTURAS.md`](src/ARQUITECTURAS.md) |
| `IMAGE_SIZE` | Tamaño de entrada del modelo (px) |
| `BASE_MODEL_CHOICE` | Backbone: `vgg16`, `densenet121`, `inceptionv3`, `resnet50` |
| `LOSS_FUNCTION_NAME` | Pérdida: `attention_loss`, `dynamic_attention_loss`, `custom_mse_loss`, `custom_huber_loss` |
| `EPOCHS_SEGMENT` | Épocas de entrenamiento por segmento |
| `FUSION_EPOCHS` | Épocas del modelo de fusión |
| `FINE_TUNING_EPOCHS` | Épocas de fine-tuning del modelo de fusión |
| `USE_GENDER` | Incluir género como feature |
| `SEGMENTS_ORDER` | Orden de segmentos para el modelo de fusión |
| `USE_CROSS_VALIDATION` | Activar K-Fold CV en el entrenamiento de segmentos (`True`/`False`) |
| `N_FOLDS` | Número de folds para cross-validation (por defecto `5`) |

---

## Cross-Validation

El script `06_training.py` soporta **K-Fold Cross-Validation** sobre los modelos de segmento.
Se activa en el `config.py` del experimento:

```python
USE_CROSS_VALIDATION = True
N_FOLDS = 5
```

### Comportamiento

- Cada segmento (pinky, middle, thumb, wrist) se entrena `N_FOLDS` veces con distintas particiones del dataset.
- El fold con menor `val_loss` se guarda como `{segmento}_model.keras` (modelo definitivo).
- Los modelos intermedios se guardan como `{segmento}_fold{k}.keras`.
- El modelo de **fusión** se entrena una sola vez con los mejores modelos de segmento (Opción B estándar en papers).

### Salidas generadas en `experiments/N/training_history/`

| Archivo | Descripción |
|---|---|
| `{seg}_cv_metrics.json` | Métricas y historial completo de cada fold por segmento |
| `{seg}_fold{k}_history.png` | Curvas loss/MAE por época de cada fold |
| `cv_summary_table.png` | Tabla resumen: MAE por fold, media ± std, mejor fold |
| `cv_boxplot.png` | Boxplot de distribución del val MAE entre folds por segmento |
| `cv_heatmap.png` | Heatmap val MAE — Fold × Segmento |
| `{seg}_cv_bars.png` | Barras de val MAE y val Loss por fold |
| `cv_summary.json` | Resumen global con media, std y mejor fold por segmento |

---

## Regeneración de Gráficos en Otro Idioma

Todos los scripts guardan los datos subyacentes de sus gráficos en archivos JSON.
El script `scripts/generate_plots.py` lee esos JSONs y regenera los gráficos en el idioma elegido **sin necesidad de reentrenar ni de tener los modelos cargados**.

```bash
# Español (por defecto)
python scripts/generate_plots.py --experiment 30 --lang es

# Inglés
python scripts/generate_plots.py --experiment 30 --lang en
```

Los gráficos generados se guardan con sufijo `_es.png` o `_en.png` junto a los originales.

### Cobertura por script

| Script origen | Gráficos regenerados |
|---|---|
| `05_dataset_analysis` | Histogramas de distribución de edad, pastel original vs usables |
| `06_training` | Curvas loss/MAE por fold, histogramas de fusión y fine-tuning, todos los gráficos CV |
| `07_validation` | Histograma de edades, pastel de sexo, tabla resumen, scatter real vs predicción |
| `08_mex_validation` | Igual que 07 para el dataset mexicano |
| `09_performance_analysis` | Tabla comparativa de modelos |

### Datos guardados por script

Cada script guarda un archivo JSON con los datos de sus gráficos al ejecutarse:

| Script | Archivo JSON |
|---|---|
| `05` | `data/training/dataset_analysis/plot_data.json` |
| `06` (segmentos) | `experiments/N/training_history/{seg}_cv_metrics.json`, `{seg}_history.json` |
| `06` (fusión) | `experiments/N/training_history/fusion_history.json`, `fusion_ft.json` |
| `07` | `experiments/N/validation/plot_data.json` |
| `08` | `experiments/N/mex-validation/plot_data.json` |
| `09` | `experiments/N/evaluation/comparative_table_data.json` |

---

## Arquitectura

```
Imagen de RX
    ↓ Rotación + CLAHE
    ↓ Segmentación U-Net → [pinky | middle | thumb | wrist]
    ↓
 ┌──────┐ ┌────────┐ ┌───────┐ ┌───────┐
 │Pinky │ │ Middle │ │ Thumb │ │ Wrist │  ← Modelos CNN independientes
 └──┬───┘ └───┬────┘ └───┬───┘ └───┬───┘
    └──────────┴──────────┴─────────┘
                    ↓ Fusión + Género
              Predicción: Edad ósea (meses)
```

---

## Reportes de Tiempo

Todos los scripts imprimen un reporte al finalizar y crean un log en `logs/`:

```
=======================================================
[TIMING REPORT] 06_training.py
Tiempo total de ejecución: 2:34:07
Finalizado: 2026-03-11 15:42:00
=======================================================
```

---

## Copia en Drive

`scripts/respaldo.py` guarda en Drive (`BoneAgePredictor/respaldo`) lo que no está en GitHub. Cada paquete es un `.zip` sin cifrar:

| Paquete | Contenido | Cuándo |
|---|---|---|
| `resultados` | Todos los experimentos sin pesos, los exps 27 y 57 completos, los segmentadores `hand-detector_00` (artículo) y `hand-detector_34` (actual), los CSV, los datos del detector, presentaciones y bibliografía | Cada semana |
| `cohorte_mexicana` | `data/mex-validation` | Cada semana |
| `base` | Imágenes originales y las procesadas de la maestría | Solo al pedirlo (última: 2026-12-31, 17.6 GB) |

Si nada cambió, no se crea un paquete nuevo, y uno ya comprobado en Drive no se vuelve a subir. Se conservan las dos últimas versiones en el clúster y en Drive; las anteriores pasan a la papelera de Drive, donde ocupan espacio hasta 30 días. Si la limpieza se corta a medias, se completa en la siguiente copia (T27). El panel de fichas avisa si la copia falla o lleva más de 9 días sin completarse.

```bash
python scripts/respaldo.py copiar                   # los dos paquetes semanales
python scripts/respaldo.py copiar base              # las imágenes
python scripts/respaldo.py copiar --sin-subir       # solo armar y comprobar
```

**Permiso de Drive.** Si vence, renovarlo en el clúster con `rclone config reconnect gdrive:` y autorizar desde el navegador.

**Programación.** Línea de `crontab -e` en el nodo de acceso (domingos, 3:00):

```
0 3 * * 0 cd /ruta/al/proyecto && mkdir -p logs && nice venv/bin/python scripts/respaldo.py copiar >> logs/respaldo.log 2>&1
```

**Restaurar en otra computadora.** Clonar el repositorio, descargar de Drive cada `.zip` con su `.sha256` y, desde la raíz del repositorio:

```bash
python scripts/respaldo.py comprobar resultados_<fecha>.zip
python -m zipfile -e resultados_<fecha>.zip .
```

`MANIFIESTO.json`, dentro del `.zip`, indica la fecha, el commit y la suma de cada archivo.

---

## Dataset

El proyecto usa el dataset [RSNA Pediatric Bone Age Challenge](https://www.kaggle.com/datasets/kmader/rsna-bone-age) de Kaggle.
Se descarga automáticamente con `src/preprocessing/00_download_dataset.py`.

El detector de mano se entrena con imágenes etiquetadas manualmente en formato LabelMe,
almacenadas en `data/hand-detector/` (4 clases: pinky, middle, thumb, wrist).

También incluye validación sobre un dataset de pacientes mexicanos (no público).
