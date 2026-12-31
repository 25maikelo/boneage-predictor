# Doctorado: siguiente etapa — Tareas

**Requisitos:** [requirements.md](requirements.md) · **Diseño:** [design.md](design.md)

> Los requisitos se citan como `R<n>.<m>` = *Requirement n, criterio de aceptación m* del
> `requirements.md` del doctorado. Estas fichas cubren solo las tareas abiertas de corto plazo
> (próximos pasos del avance 2026B). Las tareas ya terminadas y las de largo plazo (Requirements 7–11)
> siguen como historial y plan en [`historico.md`](historico.md). Las ramas de tarea se crean desde
> `master` como `master-T<n>`. Las fichas terminadas antes de T22 citan las rutas que tenía entonces
> el repositorio.

## Fase 1. Trámites y datos

### T1 · Obtener la aprobación del protocolo

| Campo | Valor |
|---|---|
| **ID** | T1 |
| **Estado** | ✅ Terminada |
| **Requisitos** | R2.1, R2.2 |
| **Objetivo** | Tener el protocolo de investigación aprobado formalmente, que es la base de todo el plan doctoral. |
| **Criterios de terminado** | Dictamen de aprobación recibido y archivado<br>Si el comité pide ajustes, el cambio y su justificación quedan registrados en el plan |
| **Pruebas requeridas** | Ninguna (trámite administrativo). |
| **Presupuesto** | 0 líneas |
| **Archivos** | `docs/specs/doctorado/tasks.md` (solo el estado de T1) |

### T2 · Gestionar la base de datos mexicana ampliada

| Campo | Valor |
|---|---|
| **ID** | T2 |
| **Estado** | ⬜ Pendiente |
| **Requisitos** | R6.1 |
| **Objetivo** | Conseguir radiografías de mano de pacientes mexicanos con sus variables clínicas no identificativas, para entrenar y validar el predictor multimodal. |
| **Criterios de terminado** | Al menos una institución con acuerdo o carta de colaboración firmada<br>Dictamen de ética obtenido, o confirmación escrita de que no se requiere<br>Documento con las variables clínicas disponibles, su formato, el número de pacientes y el procedimiento de anonimización |
| **Pruebas requeridas** | Ninguna (gestión y documentación). |
| **Presupuesto** | 80 líneas |
| **Archivos** | `docs/specs/doctorado/datos_mexicanos.md`, `docs/specs/doctorado/tasks.md` (solo el estado de T2) |

## Fase 2. Reentrenamiento con el preprocesamiento corregido

### T3 · Definir el protocolo de comparación

| Campo | Valor |
|---|---|
| **ID** | T3 |
| **Estado** | ✅ Terminada |
| **Requisitos** | R5.1, R5.2, R5.3 |
| **Objetivo** | Fijar antes de reentrenar contra qué, con qué datos y con qué prueba estadística se medirá el impacto de las correcciones. |
| **Criterios de terminado** | Documento que fija el modelo baseline exacto (experimento y pesos)<br>Fija los conjuntos de evaluación: validación interna (n = 2,357), prueba independiente RSNA 10.8% (n = 1,393) y cohorte mexicana (n = 99)<br>Fija la semilla y el split, idénticos a los del baseline<br>Fija las métricas (MAE, sesgo, % dentro de ±6 y ±12 meses) y la prueba pareada (Wilcoxon con IC por bootstrap)<br>Fija el criterio de decisión, incluido cómo se reporta una mejora no significativa |
| **Pruebas requeridas** | Ninguna (tarea sin código). |
| **Presupuesto** | 120 líneas |
| **Archivos** | `docs/specs/doctorado/protocolo_comparacion.md`, `docs/specs/doctorado/tasks.md` (solo el estado de T3) |

### T4 · Regenerar la segmentación sobre la base corregida

| Campo | Valor |
|---|---|
| **ID** | T4 |
| **Estado** | ✅ Terminada |
| **Requisitos** | R4.2 |
| **Objetivo** | Que las regiones segmentadas que usa el predictor salgan de las 12,811 imágenes ya recortadas y ecualizadas con las correcciones, no de las anteriores. |
| **Criterios de terminado** | `04_segment_images.py` corrido sobre `data/images/equalized/` (job SLURM registrado)<br>`data/images/segmented/` y `segmented_cropped/` tienen las 4 regiones para cada imagen procesada, con fecha posterior a la ecualización (25 oct 2026)<br>Job, conteo de imágenes por región y de fallos registrados en `docs/cambios.md` (nota de regeneración) |
| **Pruebas requeridas** | Revisión visual de al menos 20 imágenes al azar (semilla 42) antes de dar por buena la corrida. |
| **Presupuesto** | 20 líneas |
| **Archivos** | `docs/cambios.md`, `docs/specs/doctorado/tasks.md` (solo el estado de T4) |

### T5 · Reentrenar el modelo de partida

| Campo | Valor |
|---|---|
| **ID** | T5 |
| **Estado** | ✅ Terminada |
| **Requisitos** | R4.2, R5.2 |
| **Objetivo** | Entrenar los dos modelos del [protocolo](protocolo_comparacion.md), A con las regiones de la maestría y B con las corregidas, de forma repetible: misma semilla, mismo resultado. |
| **Criterios de terminado** | `06_training.py` fija las semillas (`PYTHONHASHSEED`, `random`, NumPy y TensorFlow) con `SEED` del config del experimento (42 por omisión) y activa `enable_op_determinism()`<br>Cada entrenamiento guarda en su carpeta un registro: commit, `config.py`, SHA-256 del CSV, del segmentador y de la lista de imágenes de entrada, versiones de TensorFlow y CUDA, nodo y job de SLURM<br>`experiments/100/config.py` (A) y `experiments/101/config.py` (B): iguales al del exp 27 salvo `SEGMENTS_FOLDER` (A: `data/images/maestria_2026-06/segmented`; B: `data/images/segmented`), `SEGMENTATION_MODEL` (A: `hand-detector_00`; B: `hand-detector_34`) y `SEED = 42` (diff revisado)<br>Los dos entrenamientos completos, con job de SLURM registrado<br>`scripts/respaldo.py` respalda completos los exps 100 y 101 |
| **Pruebas requeridas** | `tests/test_semillas.py`: con la misma semilla, un modelo pequeño da los mismos pesos dos veces, y con otra semilla da otros<br>En el clúster, antes de entrenar: dos corridas de 1 época del exp 101 con la misma semilla dan los mismos pesos (SHA-256 iguales). Si no, se documenta la fuente y no se entrena hasta resolverla o aceptarla por escrito<br>Suite completa de `pytest` |
| **Presupuesto** | 360 líneas |
| **Archivos** | `src/06_training.py`, `src/utils/**`, `experiments/100/config.py`, `experiments/101/config.py`, `experiments/100/registro_entrenamiento.json`, `experiments/101/registro_entrenamiento.json`, `slurm/06_training.slurm`, `slurm/quicktest.slurm`, `scripts/respaldo.py`, `tests/test_respaldo.py`, `tests/test_semillas.py`, `docs/specs/doctorado/tasks.md` (solo el estado de T5) |

### T26 · Guardar la mejor época y reentrenar A y B

| Campo | Valor |
|---|---|
| **ID** | T26 |
| **Estado** | ✅ Terminada |
| **Requisitos** | R4.2, R5.2 |
| **Objetivo** | Que cada modelo quede con los pesos de su mejor época y no con los de la última, y repetir con eso los dos entrenamientos antes de medirlos en T6. En T5 se guardó la última: en validación interna, B dio 14.15 meses y su mejor época 13.01; varias regiones quedaron mucho peor que su mejor época (la muñeca de B, 72.4 frente a 19.8). Esa variación supera el umbral de 1 mes del protocolo. |
| **Criterios de terminado** | `06_training.py` guarda el modelo solo cuando baja `val_loss`, en todos los tipos de modelo (regiones, fusión, mano completa, CNN única y validación cruzada)<br>La fusión parte de la mejor época de cada región, y el ajuste fino, de la mejor época de la fusión, también si no hubo parada temprana. El modelo final es la mejor época entre fusión y ajuste fino<br>`experiments/102/config.py` (A) y `experiments/103/config.py` (B): iguales a los de 100 y 101 salvo el encabezado (diff revisado). Los exps 100 y 101 se conservan sin cambios<br>Los dos entrenamientos completos, con su registro y job de SLURM<br>El protocolo anota el cambio con fecha y motivo, antes de evaluar ningún modelo nuevo en RSNA o México, y señala que el publicado se guardó con la última época<br>`scripts/respaldo.py` respalda completos los exps 102 y 103 |
| **Pruebas requeridas** | `tests/test_mejor_epoca.py`: con una serie de `val_loss` que baja y luego sube, queda guardada la mejor época y no la última; el ajuste fino que no mejora no reemplaza a la fusión<br>En el clúster, antes de entrenar: dos corridas cortas (3 épocas) del exp 103 con la misma semilla dan los mismos pesos (SHA-256 iguales)<br>Al terminar: en A y en B, el `val_loss` del modelo final guardado, vuelto a calcular, coincide con el mejor de su historial<br>Suite completa de `pytest` |
| **Presupuesto** | 320 líneas |
| **Archivos** | `src/06_training.py`, `src/utils/**`, `experiments/102/config.py`, `experiments/103/config.py`, `experiments/102/registro_entrenamiento.json`, `experiments/103/registro_entrenamiento.json`, `scripts/respaldo.py`, `tests/test_respaldo.py`, `tests/test_mejor_epoca.py`, `docs/specs/doctorado/protocolo_comparacion.md`, `docs/specs/doctorado/tasks.md` (solo el estado de T26) |

### T6 · Medir el impacto de las correcciones

| Campo | Valor |
|---|---|
| **ID** | T6 |
| **Estado** | ✅ Terminada |
| **Requisitos** | R5.1, R5.2, R5.3, R5.4 |
| **Objetivo** | Saber si las correcciones de preprocesamiento mejoran la estimación de edad ósea, comparando los modelos A y B de T26 (exps 102 y 103) como fija el [protocolo](protocolo_comparacion.md). |
| **Criterios de terminado** | MAE, sesgo, desviación del error y % dentro de ±6/±12 meses de A, B y el publicado en los tres conjuntos del protocolo<br>Comparación pareada de B contra A sobre las imágenes que procesan los dos: Wilcoxon con p-valor e IC 95 % por bootstrap, en RSNA y en México; las imágenes que no se pudieron segmentar, aparte por modelo<br>Conclusión según la tabla de decisión del protocolo (mejora, empeora o sin diferencia demostrada), con la frase "no significativa" cuando corresponda<br>Reporte por imagen con mejores y peores casos por grupo de edad |
| **Pruebas requeridas** | Antes de comparar: con `--preproc maestria` (T16), el modelo publicado reproduce sus cifras guardadas (14.18 meses en RSNA con n = 1,393 y 16.38 en México con n = 99)<br>A se evalúa con `--preproc maestria` y el segmentador `hand-detector_00`; B, con `--preproc actual` y la corrida 34. La variante y el segmentador quedan registrados en cada salida |
| **Presupuesto** | 1,800 líneas (unas 1,300 son los registros de T14, T16 y T26 guardados en `registros/`) |
| **Archivos** | `results/07_reentrenamiento/**`, `results/README.md`, `slurm/07_validation.slurm`, `slurm/08_mex_validation.slurm`, `slurm/11_paired_validation.slurm`, `docs/specs/doctorado/tasks.md` (solo el estado de T6) |

## Fase 3. Fusión multimodal

### T7 · Resolver las preguntas abiertas del diseño de fusión

| Campo | Valor |
|---|---|
| **ID** | T7 |
| **Estado** | ⛔ Bloqueada: espera T2 (qué variables clínicas habrá) |
| **Requisitos** | R4.4, R4.5 |
| **Objetivo** | Cerrar las decisiones que bloquean el diseño detallado de la fusión multimodal. |
| **Criterios de terminado** | `design.md` sección 2 responde: variables clínicas a usar y su codificación<br>Entrenamiento de extremo a extremo o por etapas, con justificación<br>Tratamiento del sexo (entrada, estratificación o ambos)<br>Las tres estrategias (temprana, intermedia, tardía) descritas con su punto de unión en la arquitectura |
| **Pruebas requeridas** | Ninguna (tarea sin código). |
| **Presupuesto** | 100 líneas |
| **Archivos** | `docs/specs/doctorado/design.md`, `docs/specs/doctorado/tasks.md` (solo el estado de T7) |

### T8 · Implementar y comparar las estrategias de fusión

| Campo | Valor |
|---|---|
| **ID** | T8 |
| **Estado** | ⛔ Bloqueada: espera T6 y T7 |
| **Requisitos** | R4.4, R4.5, R5.1 |
| **Objetivo** | Tener al menos dos de las tres estrategias de fusión implementadas y comparadas con evidencia cuantitativa. |
| **Criterios de terminado** | Al menos dos estrategias entrenadas con el mismo split y semilla<br>Comparación con el protocolo de T3 contra el modelo reentrenado de T26 |
| **Pruebas requeridas** | Por definir (depende del diseño de T7). |
| **Presupuesto** | Por definir |
| **Archivos** | Por definir |

### T9 · Elegir la estrategia de fusión

| Campo | Valor |
|---|---|
| **ID** | T9 |
| **Estado** | ⛔ Bloqueada: espera T8 |
| **Requisitos** | R4.4 |
| **Objetivo** | Dejar documentada la estrategia de fusión que sigue el doctorado y por qué. |
| **Criterios de terminado** | Decisión registrada en `design.md` con las cifras de T8 que la justifican<br>Estrategias descartadas listadas con su motivo |
| **Pruebas requeridas** | Ninguna (tarea sin código). |
| **Presupuesto** | 60 líneas |
| **Archivos** | `docs/specs/doctorado/design.md`, `docs/specs/doctorado/tasks.md` (solo el estado de T9) |

## Fase 4. Documentación

### T10 · Reestructurar la documentación en tres tablas

| Campo | Valor |
|---|---|
| **ID** | T10 |
| **Estado** | ✅ Terminada |
| **Requisitos** | R3.2, R3.3, R4.1 |
| **Objetivo** | Reducir la documentación a cuatro archivos de lectura (índice, experimentos, cambios y fichas) y dejar el resto solo como evidencia enlazada. |
| **Criterios de terminado** | `docs/README.md` de 40 líneas o menos con: estado en 3 líneas, tabla de requisitos A–K (estado, evidencia `D##`/`C##`, fichas `T<n>`) y siguientes pasos enlazados a este `tasks.md`<br>`docs/experimentos.md` de 80 líneas o menos con columnas ID, fecha, pregunta, datos (n), resultado, conclusión y enlace a la evidencia; maestría como `M##` resumida por fase (mejor experimento de cada fase, enlazando a `experiments_master.md`) y doctorado como `D##`, uno por análisis (D01 diagnóstico de segmentación … D09 afectación en la base completa)<br>`docs/cambios.md` de 30 líneas o menos con una fila `C##` por cada commit `fix:`/`feat:` de código desde 2026-10-11: fecha, commit, archivo, cambio, `D##` que lo motivó, requisito y efecto medido<br>Eliminados (22 archivos, ≈1,800 líneas; quedan en el historial de git): `docs/scripts/*.md`, `fase_segmentacion.md`, `avance_presentacion.md`, `planning/doctorado/README.md`, los dos `resumen_avance.md`, `results/maestria/2026-05-28_*.md`, `results/maestria/2026-06-18_optimizacion.md`, `planning/maestria/plan_exploracion.md` y `arquitectura/propuesta_densenet_vector_fusion.md`; cualquier dato único que contengan queda antes en las tablas<br>Se conservan sin mover como evidencia o referencia: `results/doctorado/**`, `experiments_master.md`, `ablacion_backbones/`, `pipeline.md`, `arquitecturas.md`, `dataset_report.md`, `referencias.md`, `requirements.md`, `design.md` y `guion_presentacion.md` |
| **Pruebas requeridas** | Verificación de enlaces: todos los enlaces Markdown relativos de `docs/**/*.md` apuntan a archivos existentes (falla si se borran los archivos sin corregir sus referencias)<br>`grep` sin coincidencias de los nombres de los archivos eliminados en `docs/`, `src/` y `config/`<br>Cada cifra de `experimentos.md` y `cambios.md` coincide con su documento de evidencia (revisión fila por fila) |
| **Presupuesto** | 2,100 líneas (≈1,800 son eliminaciones) |
| **Archivos** | `docs/README.md`, `docs/experimentos.md`, `docs/cambios.md`, `docs/scripts/*.md`, `docs/planning/doctorado/README.md`, `docs/planning/doctorado/avance_presentacion.md`, `docs/planning/doctorado/fase_segmentacion.md`, `docs/planning/doctorado/tasks.md`, `docs/planning/doctorado/referencias.md`, `docs/planning/doctorado/design.md`, `docs/planning/pipeline.md`, `docs/planning/maestria/plan_exploracion.md`, `docs/results/maestria/2026-05-28_*.md`, `docs/results/maestria/2026-06-18_optimizacion.md`, `docs/arquitectura/propuesta_densenet_vector_fusion.md`, `docs/results/doctorado/*/resumen_avance.md`, `docs/results/doctorado/*/diagnostico.md`, `src/preprocessing/01_train_hand_detector.py`, `docs/specs/doctorado/tasks.md`<br>(en `design.md` y en `01_train_hand_detector.py` solo se corrigen enlaces o comentarios; editar `design.md` requiere además `autorizo especificación`) |

## Fase 5. Calidad de código

> T13 y T4 van en paralelo: T4 no escribe código (corre `04_segment_images.py` en SLURM), así que
> T13 se hace mientras corre su trabajo; si T13 encuentra un defecto en una corrección, se cancela el
> trabajo antes de que termine. T14 y T15 pueden esperar. Herramientas solo en Python (`ruff`, `pylint`, `pytest`): no
> hay Node en el clúster. Las verificaciones se aplican a los archivos que cambian, no al código
> antiguo completo, para no bloquear trabajo por deuda previa.

### T11 · Configurar el linter y las reglas propias del proyecto

| Campo | Valor |
|---|---|
| **ID** | T11 |
| **Estado** | ✅ Terminada |
| **Requisitos** | R3.3, R4.3 |
| **Objetivo** | Tener una revisión automática de errores reales, buenas prácticas, duplicación y reglas del proyecto, y dejar el código actual sin errores reales. |
| **Criterios de terminado** | `pyproject.toml` con `ruff` para Python 3.9: reglas `F`, `E` (sin `E501`, `E402`, `E701` ni `E702`; las dos últimas son estilo que resuelve el formateo de T15), `B`, `SIM`, `NPY`, `UP`; en `docs/**/scripts/` solo `F`; excluye `venv/`, `data/`, `models/`, `experiments/`<br>`pylint` configurado solo con `duplicate-code` (8 líneas o más) para `src/`, `scripts/` y `config/`<br>`requirements-dev.txt` con versiones fijas de `ruff`, `pylint` y `pytest`, instalado en `venv/`<br>`scripts/check_project.py` detecta: rutas absolutas en código, `train_test_split`/`.sample()` sin `random_state`, parámetros de preprocesamiento definidos fuera de `config/preprocessing.py`, y archivos de `data/`/`models/` o de más de 5 MB (con lista permitida) entre los archivos indicados<br>`ruff check src scripts config` sin errores: se corrigen los 36 errores reales actuales sin cambiar el comportamiento<br>`ruff check docs` sin errores: se corrigen los 9 imports y variables sin usar de los scripts de análisis |
| **Pruebas requeridas** | `tests/test_check_project.py`: un caso por regla con archivos sintéticos que debe fallar y uno limpio que debe pasar<br>`python scripts/check_project.py` pasa sobre el repositorio actual<br>`ruff check` pasa |
| **Presupuesto** | 400 líneas |
| **Archivos** | `pyproject.toml`, `requirements-dev.txt`, `scripts/check_project.py`, `tests/test_check_project.py`, `tests/__init__.py`, `src/**/*.py`, `scripts/*.py`, `config/*.py`, `docs/results/doctorado/*/scripts/*.py`, `docs/specs/doctorado/tasks.md` (solo el estado de T11) |

### T12 · Instalar los hooks de calidad y de fichas

| Campo | Valor |
|---|---|
| **ID** | T12 |
| **Estado** | ✅ Terminada |
| **Requisitos** | R3.3 |
| **Objetivo** | Que cada commit y cada edición de Claude pase por las revisiones de T11, y que las reglas de las fichas se cumplan solas. |
| **Criterios de terminado** | `.githooks/pre-commit` corre `ruff` y `check_project.py` solo sobre los archivos del commit, y bloquea si fallan; con `pylint duplicate-code` bloquea solo si la duplicación aumenta respecto de la base (la deuda previa no bloquea, la unifica T14)<br>`scripts/install_hooks.sh` configura `core.hooksPath=.githooks`<br>`.claude/settings.json` registra tres hooks en Python: `PostToolUse` (al editar un `.py` corre `ruff` sobre ese archivo y devuelve los errores), `PreToolUse` `task-guard` (en una rama `<rama>-T<n>` bloquea escribir fuera de **Archivos**, pasar el **Presupuesto**, empezar sin `apruebo T<n>`, editar `tasks.md` desde el shell y escribir en `.claude/hooks`) y `Stop` (en una rama de tarea no deja terminar si fallan las revisiones)<br>Las frases de autorización se registran con su vigencia de 12 h |
| **Pruebas requeridas** | `tests/test_task_guard.py`: escritura fuera de Archivos, presupuesto excedido, inicio sin aprobación, edición de `tasks.md` por shell y escritura en `.claude/hooks` se bloquean; un caso permitido pasa<br>Demostración manual: un commit con un error de `ruff` es rechazado por el hook |
| **Presupuesto** | 520 líneas |
| **Archivos** | `.githooks/pre-commit`, `scripts/install_hooks.sh`, `.claude/settings.json`, `.claude/hooks/*.py`, `tests/test_task_guard.py`, `README.md`, `docs/specs/doctorado/tasks.md` (solo el estado de T12)<br>Las autorizaciones se guardan en `.git/claude-task-guard.json`, fuera del árbol versionado |

### T13 · Probar las correcciones del preprocesamiento

| Campo | Valor |
|---|---|
| **ID** | T13 |
| **Estado** | ✅ Terminada |
| **Requisitos** | R4.1 |
| **Objetivo** | Que cada corrección del preprocesamiento y de la ruta del segmentador (C02, C03, C04, C05, C06, C08) tenga un caso de prueba, como exige R4.1. |
| **Criterios de terminado** | Una prueba por corrección con imágenes sintéticas pequeñas: mano lejos del centro no pierde contenido al rotar (C04); rectángulo ya alineado con ángulo 90 no se gira (C05); los tonos oscuros quedan en 0 y no se reflejan (C06); CLAHE usa el `clipLimit` de `config/preprocessing.py` (C02)<br>Con una carpeta de corridas falsa: `get_segmentation_model_path(run)` devuelve la corrida pedida aunque exista una más nueva (C03), y `HAND_DETECTOR_RUN` es `hand-detector_00` y `SEGMENTATION_MODEL_PATH` apunta a ella (C08)<br>C01 queda fuera: su lógica vive dentro de `main()` de `01_train_hand_detector.py` y probarla exige refactorizar código (ficha aparte)<br>Las pruebas corren en menos de 30 s sin GPU |
| **Pruebas requeridas** | `pytest tests/test_preprocessing.py` pasa<br>Cada prueba falla contra la versión anterior a su corrección (`git show <commit>^:<archivo>` cargado en un módulo temporal); el docstring de cada prueba anota el commit de su corrección y que falló contra el anterior |
| **Presupuesto** | 260 líneas |
| **Archivos** | `tests/test_preprocessing.py`, `tests/conftest.py`, `docs/specs/doctorado/tasks.md` (solo el estado de T13) |

### T14 · Unificar las funciones duplicadas

| Campo | Valor |
|---|---|
| **ID** | T14 |
| **Estado** | ✅ Terminada |
| **Requisitos** | R3.3, R5.2 |
| **Objetivo** | Que `setup_gpu`, `get_optimizer`, `normalize_image`, `segment_spatial` y `load_all_models` existan una sola vez, sin cambiar los resultados del pipeline. |
| **Criterios de terminado** | Cada función definida una sola vez en `src/utils/` e importada desde los scripts<br>Antes de unificar, se comprueba que las copias son equivalentes; si alguna difiere, se documenta y se conserva la variante necesaria<br>`pylint duplicate-code` sin reportes en `src/` |
| **Pruebas requeridas** | `tests/test_common.py`: la función unificada da la misma salida que cada copia anterior con entradas fijas<br>Corrida de humo con `slurm/quicktest.slurm` sin errores<br>Suite completa de `pytest` |
| **Presupuesto** | 1,020 líneas (unas 655 son copias que se borran) |
| **Archivos** | `src/utils/common.py`, `src/06_training.py`, `src/07_validation.py`, `src/08_mex_validation.py`, `src/09_performance_analysis.py`, `src/10_age_range_analysis.py`, `src/preprocessing/00_download_dataset.py`, `src/preprocessing/01_train_hand_detector.py`, `src/preprocessing/04_segment_images.py`, `tests/test_common.py`, `docs/specs/doctorado/tasks.md` (solo el estado de T14) |

### T15 · Formatear el código de una sola vez (opcional)

| Campo | Valor |
|---|---|
| **ID** | T15 |
| **Estado** | ✅ Terminada |
| **Requisitos** | R3.3 |
| **Objetivo** | Dar formato uniforme a todo el código en un solo commit sin cambios de lógica, para que después el formateo se pueda exigir en cada archivo. |
| **Criterios de terminado** | `ruff format --check src scripts config` pasa<br>El commit solo contiene cambios de formato<br>Commit registrado en `.git-blame-ignore-revs` para que `git blame` lo ignore<br>La puerta de calidad (`.claude/hooks/quality.py`, que usan el pre-commit y el hook Stop) y el hook PostToolUse (`.claude/hooks/post_edit_lint.py`) pasan a exigir `ruff format --check` en los archivos cambiados; esa parte va en un commit aparte del de formato |
| **Pruebas requeridas** | Script que compara el AST de cada archivo antes y después (debe ser idéntico)<br>Suite completa de `pytest`<br>Demostración manual: un commit con un archivo sin formato es rechazado |
| **Presupuesto** | 7,000 líneas (todo formato). Antes de `apruebo T15`, medir con `ruff format --diff src scripts config`: el presupuesto cuenta cada línea reformateada dos veces (− y +), y hoy hay 27 archivos por reformatear sobre ≈8,200 líneas |
| **Archivos** | `src/**/*.py`, `scripts/*.py`, `config/*.py`, `.git-blame-ignore-revs`, `.claude/hooks/quality.py`, `.claude/hooks/post_edit_lint.py`, `docs/specs/doctorado/tasks.md` (solo el estado de T15) |

## Fase 6. Correcciones derivadas de la revisión de código

### T16 · Usar el preprocesamiento de producción en la validación

| Campo | Valor |
|---|---|
| **ID** | T16 |
| **Estado** | ✅ Terminada |
| **Requisitos** | R4.1, R5.2 |
| **Objetivo** | Que la validación preprocese las imágenes igual que el entrenamiento, para que la comparación de T6 sea válida. |
| **Criterios de terminado** | Las funciones de recorte y ecualización viven en un solo módulo, `src/preprocessing/transforms.py`, en dos variantes: `actual` (con C02–C06) y `maestria` (la lógica anterior, idéntica a la que usaron los resultados publicados)<br>Los parámetros de la variante `maestria` (p. ej. `clipLimit` 2.0) se definen en `config/preprocessing.py` con prefijo `MAESTRIA_`, junto a los actuales (R4.3)<br>`02_frame_and_zoom.py` y `03_histogram_equalization.py` usan la variante `actual` de ese módulo, sin cambiar sus salidas<br>`07_validation.py`, `08_mex_validation.py` y `10_age_range_analysis.py` ya no definen `frame_and_zoom` ni `clahe_equalize`; aceptan `--preproc {actual,maestria}` (por defecto `actual`) y registran la variante usada en su salida<br>Desaparecen los tres comentarios `# check: ignore[param-preproc] ERROR CONOCIDO` de 07, 08 y 10, sin añadir otros `check: ignore`, y `check_project.py` sigue pasando<br>Fila nueva en `results/cambios.md` |
| **Pruebas requeridas** | `tests/test_transforms.py`: la variante `maestria` da exactamente la misma salida que la copia antigua de `07` (copiada al test desde el commit anterior) con imágenes sintéticas; la variante `actual` da la misma salida que `02`/`03` antes del cambio<br>`08_mex_validation.py --preproc maestria` con el modelo publicado reproduce 16.38 meses en la cohorte mexicana (job SLURM registrado)<br>Suite completa de `pytest` |
| **Presupuesto** | 450 líneas |
| **Archivos** | `src/preprocessing/transforms.py`, `config/preprocessing.py`, `src/preprocessing/02_frame_and_zoom.py`, `src/preprocessing/03_histogram_equalization.py`, `src/07_validation.py`, `src/08_mex_validation.py`, `src/10_age_range_analysis.py`, `slurm/07_validation.slurm`, `slurm/08_mex_validation.slurm`, `tests/test_transforms.py`, `tests/test_preprocessing.py`, `results/cambios.md`, `docs/specs/doctorado/tasks.md` (solo el estado de T16) |

### T17 · Evitar los falsos positivos del task-guard en el shell

| Campo | Valor |
|---|---|
| **ID** | T17 |
| **Estado** | ✅ Terminada |
| **Requisitos** | R3.3 |
| **Objetivo** | Que el task-guard bloquee solo los comandos de shell que de verdad escriben en `tasks.md` o en `.claude/hooks`, sin frenar lecturas ni commits. |
| **Criterios de terminado** | `check_bash` deja de buscar en el comando completo y revisa solo los destinos de escritura: el destino de cada redirección `>`/`>>`, los argumentos de `tee`, `sed -i`, `perl -i`, `truncate` y `dd of=`, el destino de `cp`, `mv` y `ln`, y los argumentos de `rm` y de `git checkout`/`git restore`<br>No cuentan como escritura: `/dev/null`, la duplicación de descriptores (`2>&1`, `>&2`), el cuerpo de un heredoc, el texto entre comillas y los argumentos de `git add` y `git commit`<br>Si el comando no se puede analizar (error de `shlex`, sustitución `$(...)` o comillas invertidas que mencionan una ruta protegida), y si `python -c`, `perl -e` o `bash -c` mencionan una ruta protegida, se sigue bloqueando como hoy<br>Los mensajes de bloqueo no cambian |
| **Pruebas requeridas** | En `tests/test_task_guard.py`, comandos que deben pasar: `grep … .claude/hooks/quality.py 2>/dev/null`, `cmd >/dev/null 2>&1`, `git commit -F - <<'EOF'` con un mensaje que menciona `tasks.md` y contiene `<correo@dominio>`, y `git add docs/specs/doctorado/tasks.md`<br>Comandos que se deben seguir bloqueando: `echo x > docs/specs/doctorado/tasks.md`, `echo x >> …/tasks.md`, `sed -i … tasks.md`, `tee …/tasks.md`, `cp a docs/specs/doctorado/tasks.md`, `mv a .claude/hooks/x.py`, `rm .claude/hooks/guardlib.py`, `git checkout -- …/tasks.md`, `python -c "open('…/tasks.md','w')"` y `cat <<EOF > …/tasks.md`<br>Las 8 pruebas actuales del task-guard siguen pasando<br>Suite completa de `pytest` |
| **Presupuesto** | 180 líneas |
| **Archivos** | `.claude/hooks/guardlib.py`, `tests/test_task_guard.py`, `docs/specs/doctorado/tasks.md` (solo el estado de T17) |

## Fase 7. Herramientas del flujo de trabajo

### T18 · Hacer permanente el panel de fichas y sumarle SLURM y avisos

| Campo | Valor |
|---|---|
| **ID** | T18 |
| **Estado** | ✅ Terminada |
| **Requisitos** | R3.3 |
| **Objetivo** | Que el panel de fichas se cargue en cada sesión del repo, muestre los trabajos de SLURM y avise de los problemas de la ficha activa antes de que el task-guard bloquee. |
| **Criterios de terminado** | El mod vive en `.claude/skills/boneage-fichas/` y se carga solo al abrir una sesión en el repo; se borra la copia de `dev-mods`<br>La instantánea pasa a ser `scripts/estado_fichas.py` (ruff y `check_project` la revisan) y el mod la ejecuta, en vez de llevar el Python incrustado<br>Sección SLURM: trabajos de `squeue -u $USER` y los de los últimos 3 días de `sacct` (id, nombre, estado, duración); un fallido se ve en rojo; cada trabajo se asocia a la ficha cuyos Archivos incluyen `slurm/<nombre>.slurm`; sin SLURM la sección no aparece<br>Barra de estado en una rama de tarea: `T<n> · usadas/presupuesto · aprobada` o `sin apruebo`<br>Aviso encima del prompt solo cuando falta `apruebo`, se pasa del 80 % del presupuesto o hay archivos fuera de Archivos; dice cuál de los tres y qué hacer<br>Sección breve en `README.md` sobre el panel y `/fichas` |
| **Pruebas requeridas** | `tests/test_estado_fichas.py` sobre un repositorio temporal: los campos del JSON, la ficha activa (paso, aprobación, presupuesto), la lectura de salidas de ejemplo de `squeue` y `sacct`, y la asociación de un trabajo con su ficha<br>`claude plugin validate .claude/skills/boneage-fichas` sin errores<br>`.claude/skills/boneage-fichas/hooks/register.test.tsx` con estado sembrado: el aviso aparece al 85 % del presupuesto y no al 50 %; la barra de estado muestra el texto esperado<br>Demostración manual: una sesión nueva en el repo abre el panel |
| **Presupuesto** | 750 líneas |
| **Archivos** | `.claude/skills/boneage-fichas/**`, `scripts/estado_fichas.py`, `tests/test_estado_fichas.py`, `README.md`, `docs/specs/doctorado/tasks.md` (solo el estado de T18) |

### T19 · Limitar las rutas protegidas del task-guard al repositorio

| Campo | Valor |
|---|---|
| **ID** | T19 |
| **Estado** | ✅ Terminada |
| **Requisitos** | R3.3 |
| **Objetivo** | Que el task-guard proteja solo `.claude/hooks` y `docs/specs/*/tasks.md` de este repositorio, y no cualquier ruta que contenga `.claude`, `hooks` o `tasks.md`. |
| **Criterios de terminado** | `task_guard.py` pasa a `check_bash` el directorio de trabajo del evento y la raíz del repositorio<br>Cada destino de escritura se resuelve contra ese directorio (rutas relativas, `~`, `..` y enlaces simbólicos con `realpath`) y solo se bloquea si cae dentro de `<raíz>/.claude/hooks` o es `<raíz>/docs/specs/*/tasks.md`, o si es un directorio que los contiene (`rm -r .claude`, `rm -r docs/specs`)<br>Un `cd` cambia el directorio contra el que se resuelven los destinos siguientes del mismo comando, en lugar de marcar todo como protegido<br>Se mantiene lo conservador de T17 cuando no se puede resolver el destino: comodines o variables en un destino que puede caer en una ruta protegida, `$(...)`, comillas invertidas e intérpretes (`python -c`, `bash -c`, etc.) que mencionan una ruta protegida<br>Los mensajes de bloqueo no cambian |
| **Pruebas requeridas** | En `tests/test_task_guard.py`, comandos que deben pasar: escribir en `~/.claude/dev-mods/x/hooks/a.ts`, `rm -r /tmp/otro/.claude/hooks`, `echo x > /tmp/tasks.md`, y `cd /tmp && echo x > hooks/a` aunque el repo tenga `.claude/hooks`<br>Comandos que se deben seguir bloqueando: `echo x > .claude/hooks/a.py` desde la raíz, `rm ../.claude/hooks/guardlib.py` desde `src/`, la ruta absoluta del repo a `.claude/hooks/x.py`, `cd .claude && rm -r hooks`, `rm -r .claude`, `rm -r docs/specs` y `cp a.md docs/specs/x/tasks.md`<br>Las pruebas actuales del task-guard (T12 y T17) siguen pasando<br>Suite completa de `pytest` |
| **Presupuesto** | 150 líneas |
| **Archivos** | `.claude/hooks/guardlib.py`, `.claude/hooks/task_guard.py`, `tests/test_task_guard.py`, `docs/specs/doctorado/tasks.md` (solo el estado de T19) |

### T20 · Skill para mantener la documentación al día

| Campo | Valor |
|---|---|
| **ID** | T20 |
| **Estado** | ✅ Terminada |
| **Requisitos** | R3.2, R3.3 |
| **Objetivo** | Que la documentación de lectura (`docs/README.md`, `experimentos.md`, `cambios.md`) se mantenga al día después de cada ficha, con una revisión automática que diga qué falta y una skill que lo corrija. |
| **Criterios de terminado** | `scripts/revisar_docs.py` informa, sin escribir nada: enlaces Markdown relativos rotos en `docs/**/*.md` y `README.md`; `docs/README.md` de más de 40 líneas, `experimentos.md` de más de 80 y `cambios.md` de más de 30; commits desde 2026-10-11 que tocan `src/` o `config/` sin fila `C##` con su hash en `cambios.md`; carpetas de `docs/results/doctorado/` sin enlace desde `experimentos.md`; fichas terminadas que siguen en "Siguientes pasos" del README y fichas citadas en el README que no existen. Sale con 1 si hay avisos; `--json` para el panel<br>Skill `.claude/skills/actualizar-docs/SKILL.md`: corre el script, corrige cada aviso respetando las reglas de T10 (columnas, límites de líneas, `C##`/`D##`), actualiza la fecha y el estado del README, busca menciones viejas del estado de las fichas terminadas desde la última corrida, y nunca toca `tasks.md` salvo líneas de Estado<br>Integración: el panel `boneage-fichas` muestra el número de avisos de documentación; la secuencia de cierre de una ficha corre la skill en la rama base después de integrar (en la rama de tarea el task-guard no deja tocar docs fuera de Archivos) y hace un commit `docs:` aparte; `README.md` lo explica en la sección de hooks<br>Tras integrar, una primera corrida en `master` deja `revisar_docs.py` sin avisos |
| **Pruebas requeridas** | `tests/test_revisar_docs.py` sobre un repositorio temporal: un caso por cada aviso (debe aparecer) y un repositorio limpio sin avisos<br>`python scripts/revisar_docs.py` corre en menos de 5 s<br>`claude plugin test` del panel sigue pasando<br>Suite completa de `pytest` |
| **Presupuesto** | 400 líneas |
| **Archivos** | `.claude/skills/actualizar-docs/SKILL.md`, `scripts/revisar_docs.py`, `tests/test_revisar_docs.py`, `scripts/estado_fichas.py`, `.claude/skills/boneage-fichas/**`, `README.md`, `docs/specs/doctorado/tasks.md` (solo el estado de T20) |

### T21 · Avisar de rutas inexistentes en la documentación y corregir los docstrings de 02–04

| Campo | Valor |
|---|---|
| **ID** | T21 |
| **Estado** | ✅ Terminada |
| **Requisitos** | R3.2, R3.3 |
| **Objetivo** | Que la documentación y los docstrings de los scripts no citen archivos o carpetas que ya no existen. |
| **Criterios de terminado** | `scripts/revisar_docs.py` agrega el aviso "ruta inexistente" para: rutas en comillas invertidas de `docs/**/*.md` y `README.md` que empiezan por `src/`, `config/`, `scripts/`, `slurm/`, `tests/`, `docs/`, `experiments/`, `.claude/`, `.githooks/`, `data/` o `models/`; y rutas en las líneas `Entrada:`/`Salida:` de los docstrings de `src/**/*.py`. Se saltan `docs/results/**`, `docs/specs/**` (las fichas citan archivos por crear) y los marcadores (`<…>`, `{…}`, `*`, `N`, `NN`, `_NN`). Las rutas de código se comparan con `git ls-files`; las de `data/` y `models/`, con el disco, solo si esa carpeta existe<br>Los docstrings de `02_frame_and_zoom.py`, `03_histogram_equalization.py` y `04_segment_images.py` citan las rutas reales (`data/images/raw`, `cropped`, `equalized`, `segmented`, `segmented_cropped`, `masks`); el de 04 dice además que una región vacía se guarda como 1×1 en modo `cropped` y que la corrida sale de `HAND_DETECTOR_RUN`<br>Tras integrar, `revisar_docs.py` en `master` sin avisos |
| **Pruebas requeridas** | `tests/test_revisar_docs.py`: una ruta inexistente en un `.md` da aviso; un marcador y una ruta en `docs/specs/` no; un docstring con una salida inexistente da aviso<br>`python scripts/revisar_docs.py` corre en menos de 5 s<br>Suite completa de `pytest` |
| **Presupuesto** | 150 líneas |
| **Archivos** | `scripts/revisar_docs.py`, `tests/test_revisar_docs.py`, `src/preprocessing/02_frame_and_zoom.py`, `src/preprocessing/03_histogram_equalization.py`, `src/preprocessing/04_segment_images.py`, `docs/specs/doctorado/tasks.md` (solo el estado de T21) |

### T22 · Reorganizar la documentación y los resultados en una sola secuencia

| Campo | Valor |
|---|---|
| **ID** | T22 |
| **Estado** | ✅ Terminada |
| **Requisitos** | R3.2, R3.3 |
| **Objetivo** | Que `docs/` sea solo lo necesario para entender qué es el proyecto, qué usa y su plan (hecho, en curso y por hacer, con objetivo, método y justificación), y que los resultados se recorran en el orden en que se hizo el trabajo, sin divisiones artificiales. |
| **Criterios de terminado** | **docs/** con tres documentos de lectura: `README.md` (≤ 40 líneas: qué es, estado en 3 líneas, índice), `proyecto.md` (≤ 60: problema, datos, procesamiento en 5 pasos, modelo publicado, herramientas; sin rutas, comandos ni parámetros) y `plan.md` (≤ 80: hecho / en curso / por hacer en orden, cada punto con objetivo, método, justificación y enlace a su etapa en `results/`; incluye la tabla de requisitos A–K); más `specs/doctorado/` con `requirements.md` y `design.md` (desde `planning/`), `tasks.md` e `historico.md` (el `tasks.md` de `planning/`)<br>**results/** por etapas consecutivas: `README.md` con una sola tabla cronológica `E01`–`E20` (M01–M09 → E01–E09, D01–D10 → E10–E19, T4 → E20); `01_eleccion_del_modelo/` → `02_articulo/` → `03_diagnostico_segmentacion/` → `04_correccion_preprocesamiento/` → `05_segmentacion_regenerada/`, cada una con `informe.md`, `figuras/`, `datos/` y `scripts/` (los `diagnostico.md`/`analisis.md` se renombran a `informe.md`; 01 y 05 reciben un informe corto nuevo; el PDF del artículo va a `02_articulo/` y `dataset_report.md` a `01_eleccion_del_modelo/`); `cambios.md` pasa a `results/cambios.md` con la columna Motivo en `E##`<br>**Fuera de docs/:** `pipeline.md` → `src/README.md`, `arquitecturas.md` → `src/ARQUITECTURAS.md`, el script del PDF de referencias → `scripts/`, `referencias.md` y sus PDF → `bibliografia/`, la presentación (`.pptx` y guion) → `presentaciones/`<br>Los scripts movidos y los comentarios de `config/preprocessing.py` y de 01 citan las rutas nuevas (los scripts no se vuelven a correr)<br>`revisar_docs.py`: límites README 40, `proyecto.md` 60, `plan.md` 80, `results/README.md` 80; "resultado sin enlace" sobre `results/0*/`; revisión de rutas incluye `results/`. La skill `actualizar-docs` y la sección de hooks del README raíz usan la estructura nueva<br>Las fichas terminadas de este archivo no se tocan (historial)<br>Tras integrar, `revisar_docs.py` en `master` sin avisos |
| **Pruebas requeridas** | `tests/test_revisar_docs.py` actualizado y pasando<br>`grep -rn "docs/results\|experimentos_adicionales\|docs/experimentos"` vacío fuera de las fichas terminadas y de `historico.md`<br>`py_compile` de los scripts movidos<br>Suite completa de `pytest` |
| **Presupuesto** | 1000 líneas |
| **Archivos** | `docs/**`, `results/**`, `bibliografia/**`, `presentaciones/**`, `src/README.md`, `src/ARQUITECTURAS.md`, `scripts/generar_pdf_referencias.py`, `scripts/revisar_docs.py`, `tests/test_revisar_docs.py`, `config/preprocessing.py`, `src/preprocessing/01_train_hand_detector.py`, `.claude/skills/actualizar-docs/SKILL.md`, `README.md`, `.gitignore`, `pyproject.toml`, `scripts/check_project.py`, `tests/test_check_project.py`, `docs/specs/doctorado/tasks.md` (solo el estado de T22) |

### T23 · Contar los archivos movidos por lo que cambió en ellos

| Campo | Valor |
|---|---|
| **ID** | T23 |
| **Estado** | ✅ Terminada |
| **Requisitos** | R3.2, R3.3 |
| **Objetivo** | Que el presupuesto de una ficha mida el cambio real cuando se mueven archivos. Hoy un archivo movido cuenta como nuevo completo (en T22: 195,747 líneas contra unas 324 reales). |
| **Criterios de terminado** | `used_lines` compara un archivo que git reconoce como movido (`git mv` o ya agregado al índice) contra su contenido en la ruta de origen, también al proyectar una escritura sobre él<br>Un movimiento que git no reconoce (archivo sin agregar o contenido muy distinto) se sigue contando completo<br>`changed_files` incluye la ruta de origen y la de destino, para que mover un archivo desde o hacia una ruta fuera de los Archivos de la ficha se siga detectando<br>No cambian las demás reglas del task-guard |
| **Pruebas requeridas** | `tests/test_task_guard.py`: mover un archivo sin cambios cuenta 0 líneas; moverlo y cambiar una línea cuenta 2; escribir sobre un archivo movido respeta el presupuesto; un archivo nuevo cuenta completo; mover desde una ruta fuera de Archivos se detecta<br>Suite completa de `pytest` |
| **Presupuesto** | 80 líneas |
| **Archivos** | `.claude/hooks/guardlib.py`, `tests/test_task_guard.py`, `docs/specs/doctorado/tasks.md` (solo el estado de T23) |

### T24 · Respaldar automáticamente en Drive lo que no está en GitHub

| Campo | Valor |
|---|---|
| **ID** | T24 |
| **Estado** | ✅ Terminada |
| **Requisitos** | R3.3 |
| **Objetivo** | Poder consultar los resultados, volver a evaluar los modelos principales y reconstruir el procesamiento si un día no hay acceso al clúster. |
| **Criterios de terminado** | `scripts/respaldo.py` arma tres paquetes `.zip`, definidos en un solo lugar: `resultados` (todo `experiments/` sin pesos, los exps 27 y 57 completos, el segmentador `hand-detector_00`, `data/training`, `data/validation`, `data/hand-detector`, `presentaciones/` y `bibliografia/`), `cohorte_mexicana` (`data/mex-validation`) y `base` (`data/images/raw` y `data/images/maestria_2026-06`; solo cuando se pide)<br>Cada paquete lleva su suma SHA-256 y un manifiesto con fecha, commit y archivos; se comprueba al terminar, y uno a medias nunca reemplaza al anterior<br>Se guardan en `respaldo/` (fuera de git), con las dos últimas versiones de cada uno<br>Copia semanal automática (`crontab`) directa del clúster a Drive, sin pasar por la PC: arma, comprueba, sube y vuelve a comprobar en Drive; si nada cambió, no crea un paquete nuevo. Los paquetes se suben sin cifrar, también la cohorte mexicana (decisión del usuario, 2026-12-16)<br>En Drive quedan las dos últimas versiones de cada paquete: solo se borran paquetes anteriores que subió el propio script, y solo después de comprobar el nuevo<br>El panel de fichas avisa si la última copia falló o si lleva más de 9 días sin completarse<br>`README.md` explica cómo renovar el permiso de Drive, programar la copia, comprobar un paquete y restaurarlo en otra computadora. `sync_to_drive.sh` se elimina, porque borra en Drive lo que falte en el clúster |
| **Pruebas requeridas** | `tests/test_respaldo.py` sobre un proyecto temporal: cada paquete contiene lo que debe y nada más; la cohorte mexicana solo aparece en el suyo; un archivo alterado no pasa la comprobación; un fallo a medias conserva el paquete anterior; sin cambios no se crea otro; en Drive (simulado) no se borra nada ajeno al script ni nada si falla la comprobación; el aviso aparece al fallar y al pasar 9 días<br>Paquetes `resultados` y `cohorte_mexicana` reales armados y comprobados (tamaño registrado)<br>Restauración de prueba: del paquete `resultados`, recalcular el MAE del exp 27 en México (16.38)<br>Manual, por la persona: renovar el permiso de Drive; después, una subida real comprobada<br>Suite completa de `pytest` |
| **Presupuesto** | 500 líneas |
| **Archivos** | `scripts/respaldo.py`, `scripts/sync_to_drive.sh`, `scripts/estado_fichas.py`, `.claude/skills/boneage-fichas/**`, `tests/test_respaldo.py`, `README.md`, `.gitignore`, `docs/specs/doctorado/tasks.md` (solo el estado de T24) |

### T25 · Identificar el segmentador del artículo y corregir los informes

| Campo | Valor |
|---|---|
| **ID** | T25 |
| **Estado** | ✅ Terminada |
| **Requisitos** | R4.1 |
| **Objetivo** | Saber qué segmentador produjo las cifras del artículo, conservarlo y que cada informe nombre el que de verdad usó. En el clúster, el archivo de `hand-detector_00` es idéntico al de `hand-detector_34` (2026-10-11); con él, el exp 27 da 15.58 meses en México (n = 100) y no los 16.38 publicados (n = 99). Causa del reemplazo: `01_train_hand_detector.py` (línea 895) guarda cada modelo nuevo también encima del segmentador activo; lo confirma el log de la corrida 34. Debe quedar resuelto antes de T3. |
| **Criterios de terminado** | Los dos segmentadores que hay en Drive, `segmentation_model.h5` (2026-03-20, la hora en que terminó la corrida 00) y `modelo_segmentacion.h5` (2026-04-22), se descargan a una carpeta aparte, con su suma SHA-256 anotada; no se pierde el contenido de ningún segmentador, ni en el clúster ni en Drive<br>El exp 27 se vuelve a evaluar en México con cada uno, en una copia aparte que no toca `experiments/27/`, y se compara imagen por imagen con las predicciones guardadas<br>**Si alguno coincide** (99 imágenes, MAE 16.38): vuelve a `hand-detector_00`, y `HAND_DETECTOR_RUN` pasa a `hand-detector_34`, los pesos con los que se hizo la segmentación actual; así no cambia ningún dato. **Si ninguno coincide:** no se mueve nada y se documenta que el original no está localizado<br>Dice por región de los dos de Drive y del 34 sobre las mismas 76 imágenes, para que la persona decida cuál usar en el reentrenamiento. Si elige uno distinto al 34, volver a segmentar va en otra ficha<br>Se determina qué pesos usaron E09, E10 y E20, y se corrige cada informe que nombre otro; lo que no se pueda comprobar se dice así<br>`config/segmentation.py` guarda la suma SHA-256 del segmentador elegido; si el archivo falta o no coincide, los pasos que segmentan se detienen con un error claro, en vez de usar otro en silencio<br>`01_train_hand_detector.py` solo guarda el modelo en la carpeta de su propia corrida<br>Se comprueba, rehaciendo una muestra, qué segmentador generó las regiones con que se entrenó el exp 27<br>La copia en Drive incluye el segmentador activo, además de `hand-detector_00` |
| **Pruebas requeridas** | `tests/test_paths.py`: el entrenador no escribe en la ruta del segmentador activo; la corrida pedida se respeta; si falta, hay error y no se elige otra; una suma distinta detiene el proceso<br>Comparación del exp 27 registrada (n, MAE y diferencia máxima por imagen)<br>SHA-256 de todos los segmentadores anotada antes y después, para mostrar que no se perdió ninguno<br>Revisión del informe por la persona<br>Suite completa de `pytest` |
| **Presupuesto** | 480 líneas |
| **Archivos** | `config/paths.py`, `config/segmentation.py`, `scripts/respaldo.py`, `tests/test_respaldo.py`, `README.md`, `src/preprocessing/01_train_hand_detector.py`, `src/preprocessing/04_segment_images.py`, `src/07_validation.py`, `src/08_mex_validation.py`, `src/10_age_range_analysis.py`, `tests/test_paths.py`, `tests/test_preprocessing.py` y `tests/conftest.py` (la prueba de C03 y C08 pasa a `test_paths.py`), `results/06_segmentador_del_articulo/**`, `results/02_articulo/informe.md`, `results/03_diagnostico_segmentacion/informe.md`, `results/05_segmentacion_regenerada/informe.md`, `results/README.md`, `results/cambios.md`, `src/README.md`, `src/ARQUITECTURAS.md`, `docs/specs/doctorado/tasks.md` (solo el estado de T25) |

### T27 · Que la limpieza del respaldo en Drive se recupere de un fallo a medias

| Campo | Valor |
|---|---|
| **ID** | T27 |
| **Estado** | ⬜ Pendiente |
| **Requisitos** | R3.3 |
| **Objetivo** | Que la copia semanal vuelva a completarse. El 2026-12-20 se cortó la red mientras se borraba en Drive la versión del 16: se borró su `.sha256`, pero no el `.zip`. Desde el 2026-12-27, cada domingo el script vuelve a pedir que se borre ese `.sha256`, rclone responde "no existe" y la copia se marca como fallida, aunque el paquete nuevo ya subió y se comprobó. En Drive quedan 4 versiones de `resultados` en vez de 2. |
| **Criterios de terminado** | Al borrar en Drive una versión vieja, un archivo que ya no existe cuenta como borrado; cualquier otro error de rclone sigue siendo un fallo<br>Una limpieza que falló a medias se completa en la siguiente corrida, sin volver a subir nada<br>Siguen sin borrarse paquetes ajenos al script, y nada si falla la comprobación del nuevo<br>Corrida real: el panel deja de avisar del fallo y en Drive quedan las dos últimas versiones de `resultados` (las demás van a la papelera de Drive, 30 días) |
| **Pruebas requeridas** | En `tests/test_respaldo.py`, con Drive simulado: se corta la red tras borrar el `.sha256` de la versión vieja y antes de borrar su `.zip`; la corrida siguiente termina sin error y deja solo dos versiones<br>Un error de rclone distinto de "no existe" sigue marcando la copia como fallida<br>Las pruebas actuales del respaldo siguen pasando<br>Listado de Drive antes y después de la corrida real<br>Suite completa de `pytest` |
| **Presupuesto** | 120 líneas |
| **Archivos** | `scripts/respaldo.py`, `tests/test_respaldo.py`, `docs/specs/doctorado/tasks.md` (solo el estado de T27) |
