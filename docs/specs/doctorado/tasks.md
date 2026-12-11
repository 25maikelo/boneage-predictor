# Doctorado: siguiente etapa — Tareas

**Requisitos:** [requirements.md](../../planning/doctorado/requirements.md) · **Diseño:** [design.md](../../planning/doctorado/design.md)

> Los requisitos se citan como `R<n>.<m>` = *Requirement n, criterio de aceptación m* del
> `requirements.md` del doctorado. Estas fichas cubren solo las tareas abiertas de corto plazo
> (próximos pasos del avance 2026B). Las tareas ya terminadas y las de largo plazo (Requirements 7–11)
> siguen como historial y plan en [`docs/planning/doctorado/tasks.md`](../../planning/doctorado/tasks.md).
>
> **Pendiente de `autorizo especificación`:** esta carpeta aún no tiene su propio
> `requirements.md` (con las líneas `**Rama:**` y `**Estado:**`) ni `design.md`; por ahora enlaza a
> los del plan del doctorado. Hasta definir la rama principal, las ramas de tarea se crean desde
> `master` como `master-T<n>`.

## Fase 1. Trámites y datos

### T1 · Obtener la aprobación del protocolo

| Campo | Valor |
|---|---|
| **ID** | T1 |
| **Estado** | ⛔ Bloqueada: espera el dictamen del comité (acuse de recibo ya entregado) |
| **Requisitos** | R2.1, R2.2 |
| **Objetivo** | Tener el protocolo de investigación aprobado formalmente, que es la base de todo el plan doctoral. |
| **Criterios de terminado** | Dictamen de aprobación recibido y archivado<br>Si el comité pide ajustes, el cambio y su justificación quedan registrados en el plan |
| **Pruebas requeridas** | Ninguna (trámite administrativo). |
| **Presupuesto** | 0 líneas |
| **Archivos** | — |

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
| **Archivos** | `docs/planning/doctorado/datos_mexicanos.md` |

## Fase 2. Reentrenamiento con el preprocesamiento corregido

### T3 · Definir el protocolo de comparación

| Campo | Valor |
|---|---|
| **ID** | T3 |
| **Estado** | ⬜ Pendiente |
| **Requisitos** | R5.1, R5.2, R5.3 |
| **Objetivo** | Fijar antes de reentrenar contra qué, con qué datos y con qué prueba estadística se medirá el impacto de las correcciones. |
| **Criterios de terminado** | Documento que fija el modelo baseline exacto (experimento y pesos)<br>Fija los conjuntos de evaluación: validación interna (n = 2,357), prueba independiente RSNA 10.8% (n = 1,393) y cohorte mexicana (n = 99)<br>Fija la semilla y el split, idénticos a los del baseline<br>Fija las métricas (MAE, sesgo, % dentro de ±6 y ±12 meses) y la prueba pareada (Wilcoxon con IC por bootstrap)<br>Fija el criterio de decisión, incluido cómo se reporta una mejora no significativa |
| **Pruebas requeridas** | Ninguna (tarea sin código). |
| **Presupuesto** | 120 líneas |
| **Archivos** | `docs/planning/doctorado/protocolo_comparacion.md` |

### T4 · Regenerar la segmentación sobre la base corregida

| Campo | Valor |
|---|---|
| **ID** | T4 |
| **Estado** | ⬜ Pendiente |
| **Requisitos** | R4.2 |
| **Objetivo** | Que las regiones segmentadas que usa el predictor salgan de las 12,811 imágenes ya recortadas y ecualizadas con las correcciones, no de las anteriores. |
| **Criterios de terminado** | `04_segment_images.py` corrido sobre `data/images/equalized/` (job SLURM registrado)<br>`data/images/segmented/` y `segmented_cropped/` tienen las 4 regiones para cada imagen procesada, con fecha posterior a la ecualización (25 oct 2026)<br>Conteo de imágenes por región y de fallos registrado en la bitácora de `fase_segmentacion.md` |
| **Pruebas requeridas** | Revisión visual de al menos 20 imágenes al azar (semilla 42) antes de dar por buena la corrida. |
| **Presupuesto** | 20 líneas |
| **Archivos** | `docs/planning/doctorado/fase_segmentacion.md` |

### T5 · Reentrenar el modelo de partida

| Campo | Valor |
|---|---|
| **ID** | T5 |
| **Estado** | ⛔ Bloqueada: espera T3 y T4 |
| **Requisitos** | R4.2, R5.2 |
| **Objetivo** | Entrenar el mismo modelo que el baseline, cambiando solo los datos de entrada por los corregidos, para aislar el efecto de las correcciones. |
| **Criterios de terminado** | `experiments/100/config.py` idéntico al del baseline salvo la ruta de datos (diff revisado)<br>Entrenamiento completo con `metrics.json` y curvas guardadas en `experiments/100/`<br>Job SLURM registrado |
| **Pruebas requeridas** | Corrida de humo de 1 época con `slurm/quicktest.slurm` antes de la corrida completa. |
| **Presupuesto** | 80 líneas |
| **Archivos** | `experiments/100/config.py`, `slurm/06_training.slurm` |

### T6 · Medir el impacto de las correcciones

| Campo | Valor |
|---|---|
| **ID** | T6 |
| **Estado** | ⛔ Bloqueada: espera T5 |
| **Requisitos** | R5.1, R5.2, R5.3, R5.4 |
| **Objetivo** | Saber si las correcciones de preprocesamiento mejoran la estimación de edad ósea, con la prueba fijada en T3. |
| **Criterios de terminado** | MAE, sesgo y % dentro de ±6/±12 meses del modelo nuevo y del baseline en los tres conjuntos de T3<br>Prueba pareada con p-valor e IC 95% por conjunto<br>Conclusión explícita por conjunto, incluida la frase "no significativa" cuando corresponda<br>Reporte por imagen con mejores y peores casos por grupo de edad |
| **Pruebas requeridas** | Reproducir con el script de evaluación la cifra publicada del baseline (13.70 meses en la prueba RSNA, 16.38 en la cohorte mexicana) antes de comparar. |
| **Presupuesto** | 250 líneas |
| **Archivos** | `docs/results/doctorado/reentrenamiento/**`, `slurm/07_validation.slurm`, `slurm/08_mex_validation.slurm`, `slurm/11_paired_validation.slurm` |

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
| **Archivos** | `docs/planning/doctorado/design.md` |

### T8 · Implementar y comparar las estrategias de fusión

| Campo | Valor |
|---|---|
| **ID** | T8 |
| **Estado** | ⛔ Bloqueada: espera T6 y T7 |
| **Requisitos** | R4.4, R4.5, R5.1 |
| **Objetivo** | Tener al menos dos de las tres estrategias de fusión implementadas y comparadas con evidencia cuantitativa. |
| **Criterios de terminado** | Al menos dos estrategias entrenadas con el mismo split y semilla<br>Comparación con el protocolo de T3 contra el modelo reentrenado de T5 |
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
| **Archivos** | `docs/planning/doctorado/design.md` |

## Fase 4. Documentación

### T10 · Reestructurar la documentación en tres tablas

| Campo | Valor |
|---|---|
| **ID** | T10 |
| **Estado** | ⬜ Pendiente |
| **Requisitos** | R3.2, R3.3, R4.1 |
| **Objetivo** | Reducir la documentación a cuatro archivos de lectura (índice, experimentos, cambios y fichas) y dejar el resto solo como evidencia enlazada. |
| **Criterios de terminado** | `docs/README.md` de 40 líneas o menos con: estado en 3 líneas, tabla de requisitos A–K (estado, evidencia `D##`/`C##`, fichas `T<n>`) y siguientes pasos enlazados a este `tasks.md`<br>`docs/experimentos.md` de 80 líneas o menos con columnas ID, fecha, pregunta, datos (n), resultado, conclusión y enlace a la evidencia; maestría como `M##` resumida por fase (mejor experimento de cada fase, enlazando a `experiments_master.md`) y doctorado como `D##`, uno por análisis (D01 diagnóstico de segmentación … D09 afectación en la base completa)<br>`docs/cambios.md` de 30 líneas o menos con una fila `C##` por cada commit `fix:`/`feat:` de código desde 2026-10-11: fecha, commit, archivo, cambio, `D##` que lo motivó, requisito y efecto medido<br>Eliminados (22 archivos, ≈1,800 líneas; quedan en el historial de git): `docs/scripts/*.md`, `fase_segmentacion.md`, `avance_presentacion.md`, `planning/doctorado/README.md`, los dos `resumen_avance.md`, `results/maestria/2026-05-28_*.md`, `results/maestria/2026-06-18_optimizacion.md`, `planning/maestria/plan_exploracion.md` y `arquitectura/propuesta_densenet_vector_fusion.md`; cualquier dato único que contengan queda antes en las tablas<br>Se conservan sin mover como evidencia o referencia: `results/doctorado/**`, `experiments_master.md`, `ablacion_backbones/`, `pipeline.md`, `arquitecturas.md`, `dataset_report.md`, `referencias.md`, `requirements.md`, `design.md` y `guion_presentacion.md` |
| **Pruebas requeridas** | Verificación de enlaces: todos los enlaces Markdown relativos de `docs/**/*.md` apuntan a archivos existentes (falla si se borran los archivos sin corregir sus referencias)<br>`grep` sin coincidencias de los nombres de los archivos eliminados en `docs/`, `src/` y `config/`<br>Cada cifra de `experimentos.md` y `cambios.md` coincide con su documento de evidencia (revisión fila por fila) |
| **Presupuesto** | 2,100 líneas (≈1,800 son eliminaciones) |
| **Archivos** | `docs/README.md`, `docs/experimentos.md`, `docs/cambios.md`, `docs/scripts/*.md`, `docs/planning/doctorado/README.md`, `docs/planning/doctorado/avance_presentacion.md`, `docs/planning/doctorado/fase_segmentacion.md`, `docs/planning/doctorado/tasks.md`, `docs/planning/doctorado/referencias.md`, `docs/planning/doctorado/design.md`, `docs/planning/pipeline.md`, `docs/planning/maestria/plan_exploracion.md`, `docs/results/maestria/2026-05-28_*.md`, `docs/results/maestria/2026-06-18_optimizacion.md`, `docs/arquitectura/propuesta_densenet_vector_fusion.md`, `docs/results/doctorado/*/resumen_avance.md`, `docs/results/doctorado/*/diagnostico.md`, `src/preprocessing/01_train_hand_detector.py`, `docs/specs/doctorado/tasks.md`<br>(en `design.md` y en `01_train_hand_detector.py` solo se corrigen enlaces o comentarios; editar `design.md` requiere además `autorizo especificación`) |
