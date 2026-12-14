# Tasks: Doctorado (histórico)

> **Documento histórico.** Las tareas vigentes son las fichas `T<n>` de
> [`docs/specs/doctorado/tasks.md`](../../specs/doctorado/tasks.md); aquí solo se marca qué tarea
> cerró cada ficha. Las tareas de largo plazo (Requirements 7–11) siguen planeándose aquí.

> Checklist accionable. Cada tarea referencia el requirement de
> [requirements.md](requirements.md) que satisface. Marcar `[x]` al cerrar una tarea y añadir
> una nota breve de evidencia (commit, documento, resultado) en vez de solo tachar. No reordenar
> ni borrar tareas cerradas; si una tarea deja de ser necesaria, tachar el texto y anotar por
> qué, no eliminarla (mismo criterio que la bitácora).
>
> **Desde 2026-12-11**, las tareas abiertas de corto plazo se trabajan como fichas en
> [`docs/specs/doctorado/tasks.md`](../../specs/doctorado/tasks.md): 2.1 → T1, 6.1 → T2,
> 5.1 → T3, 4.1.11 → T4–T6, 5.2–5.3 → T6, 4.2.1–4.2.3 → T7–T9. Al cerrar una ficha, marcar aquí
> la tarea correspondiente con la referencia `T<n>`.

## 1. Revisión de la literatura (Requirement 1)

- [x] 1.1 Revisión general para el protocolo doctoral (bibliografía de `Protocolo.pdf`)
- [x] 1.2 Revisión de literatura de preprocesamiento: Otsu, CLAHE, BoneXpert (sección "Revisión
      de literatura" dentro de
      `docs/results/doctorado/preprocesamiento_diagnostico/diagnostico.md`)
- [ ] 1.3 Revisión de literatura de fusión multimodal (imagen + variables clínicas tabulares). 5
      candidatas encontradas por búsqueda (2024-2025), `referencias.md` R1-R5, **por leer
      completas y citar formalmente**; la más relevante es R4 (edad ósea + sexo como variable,
      población brasileña, MAD 15→10 meses)
- [ ] 1.4 Revisión de literatura de pruebas estadísticas no paramétricas aplicadas a BAA. 1
      candidata encontrada (`referencias.md` R10, MIDL 2023), **por leer completa**: reporta
      significancia espuria en ~15% de comparaciones entre corridas idénticas, consistente con
      la varianza de 5.77 vs. 13.13 meses ya observada en este proyecto (comentario #15 de
      `experimentos_adicionales/analisis.md`)
- [ ] 1.5 Revisión de literatura de segmentación de mano en poblaciones no occidentales/no-RSNA.
      4 candidatas encontradas (`referencias.md` R6-R9), **por leer completas**; R7 es el
      precedente metodológico más cercano a lo que pide el objetivo F (entrenar/validar y probar
      en cohorte externa geográficamente distinta)

## 2. Registro de Protocolo de Investigación (Requirement 2)

- [x] 2.1 Protocolo aprobado formalmente ante el comité/institución (trámite administrativo, no
      requiere trabajo de código en este repositorio). Cerrada con T1.

## 3. Análisis de Procedimiento Existente (Requirement 3)

- [x] 3.1 Diagnóstico de fallos de segmentación de `hand-detector_00` con matriz de confusión
      por píxel y peores casos por clase
      (`docs/results/doctorado/segmentacion_diagnostico/diagnostico.md`)
- [x] 3.2 Diagnóstico de preprocesamiento con métricas propias (fill ratio, contraste,
      saturación), sin depender del segmentador
      (`docs/results/doctorado/preprocesamiento_diagnostico/diagnostico.md`)
- [x] 3.3 Revisión de `04_segment_images.py` con el mismo nivel de rigor que `02`/`03` (sin bugs
      equivalentes encontrados)
- [ ] 3.4 Cuantificar con metodología propia la pérdida de información de la estrategia de
      fusión actual (concatenación + sexo), más allá de lo ya reconocido en la tesis de maestría

## 4. Corrección y mejora del flujo de procesamiento (Requirement 4)

### 4.1 Preprocesamiento y segmentación (sub-hilo D1 de `design.md`)

- [x] 4.1.1 Bug de desincronización imagen/máscara en augmentation de
      `01_train_hand_detector.py` (dice 0.1867 → 0.9073)
- [x] 4.1.2 Bug de `ENCODER_WEIGHTS=None` que colapsaba el entrenamiento
- [x] 4.1.3 Bug de corrimiento de píxeles / canvas recortado en la rotación de
      `02_frame_and_zoom.py` (descartes 5.6% → 2.1%)
- [x] 4.1.4 Bug de rotación espuria de 90° en manos ya alineadas (`02_frame_and_zoom.py`)
- [x] 4.1.5 Bug de `convertScaleAbs` reflejando tonos oscuros (`03_histogram_equalization.py`)
- [x] 4.1.6 Parámetros de preprocesamiento centralizados en `config/preprocessing.py` (10
      parámetros documentados; centralizarlos no es lo mismo que ablacionarlos, ver 4.1.10)
- [x] 4.1.7 Dataset completo (12,811 imágenes) regenerado en disco con los fixes aplicados
- [ ] 4.1.8 Rehacer la grilla de segmentación (condicional):
      agregar `spatial`/`cropped` como eje adicional y evaluar por Dice/IoU por clase + MAE
      downstream + Dice en subconjunto mexicano anotado. **Pausada**: el diagnóstico de fallos de
      la Etapa 2 (`segmentacion_diagnostico/diagnostico.md`) no dio evidencia clara de que el
      problema sea de arquitectura, así que por diseño del plan esta etapa no se ejecuta todavía
      sin esa justificación. Ejecutar solo si aparece nueva evidencia que la justifique.
- [x] 4.1.9 Investigada la causa de fondo del 1.7% (220/12,811) que sigue fallando el recorte,
      sobre la lista real y completa de la corrida de producción, no una muestra (hallazgo 7 de
      `preprocesamiento_diagnostico/diagnostico.md`). Dos causas, no una: 71% bajo contraste
      global (hallazgo 2, ya conocido) y **36% un bug nuevo**, el contorno más grande
      seleccionado a veces es una franja de borde negro de la placa en vez de la mano (se
      solapan en 35 casos). Juntas explican 90.9%; 9.1% (20 imágenes) sin causa identificada.
      **Cerrado sin fix**: se probaron y descartaron 4 vías con evidencia (regla de mayoría y
      muestreo de esquinas en `verificar_inversion()`, recorte previo de bordes con barrido de 8
      umbrales, filtro de contornos por forma). Ninguna da una mejora clara y confiable; la mejor
      es un empate estadísticamente ruidoso. Causa de fondo confirmada: tras la inversión, la
      mano deja de existir como contorno (queda fusionada con el fondo), así que nada posterior
      a la inversión puede recuperarla. Documentado como causa conocida sin solución barata
      (mismo criterio que el hallazgo 2/BoneXpert), no como pendiente. Detalle completo en
      `preprocesamiento_diagnostico/diagnostico.md`, hallazgo 7
- [x] 4.1.10 Ablacionados los 8 parámetros restantes de `config/preprocessing.py`, barrido
      uno-a-la-vez sobre la muestra de 800 (hallazgo 8 de `preprocesamiento_diagnostico/
      diagnostico.md`). Resultado: `GAUSSIAN_BLUR_KERNEL` tiene una mejora modesta disponible
      (kernel más grande → menos descarte); `DILATION_KERNEL_SIZE`/`DILATION_ITERATIONS`
      insensibles en el rango probado; `MIN_CROP_AREA_RATIO` confirmado seguro;
      `ANGLE_BOUNDARY_TOLERANCE` no bien evaluado por esta muestra puntual (0 casos de frontera
      capturados); `BLEND_CLAHE_WEIGHT`/`FINAL_CONTRAST_ALPHA`/`FINAL_CONTRAST_BETA` mejoran en
      las 3 métricas cuantitativas con valores más extremos, pero **requieren validación visual
      antes de adoptar** porque su diseño original era por criterio cualitativo (evitar
      sobre-realce/sobreexposición), no capturado por estas métricas. Sin cambios aplicados a
      `config/preprocessing.py`
- [ ] 4.1.11 Síntesis y adopción. Experimentos de fusión
      end-to-end (mismo split/seed que experimentos previos) confirmando la mejora acumulada de
      los fixes de preprocesamiento en RSNA y MEX; actualizar `config/segmentation.py` y la
      documentación del pipeline con la configuración ganadora. Avance: segmentación regenerada
      sobre la base corregida (T4, job 566737); faltan T5 y T6.

### 4.2 Fusión multimodal (sub-hilo D2 de `design.md`, no iniciado)

- [ ] 4.2.1 Resolver las preguntas abiertas de `design.md` sección 2 (variables clínicas
      disponibles, entrenamiento end-to-end vs. por etapas, tratamiento del género)
- [ ] 4.2.2 Implementar y comparar al menos 2 de las 3 estrategias de fusión (temprana,
      intermedia, tardía) con evidencia cuantitativa
- [ ] 4.2.3 Elegir la estrategia ganadora con justificación documentada

## 5. Evaluación del modelo con nuevos criterios (Requirement 5)

- [ ] 5.1 Definir el protocolo de comparación formal: qué prueba estadística, baseline exacto
      (candidato: Exp 57, ver `docs/results/maestria/2026-07-22_experiments_master.md`), mismo split/seed
- [ ] 5.2 Ejecutar la evaluación no paramétrica del sistema corregido vs. baseline
- [ ] 5.3 Generar el reporte por imagen (mejores/peores escenarios, por grupo de edad)

## 6. Aplicación y validación en población mexicana (Requirement 6)

- [ ] 6.1 Gestionar la obtención de la base de datos mexicana ampliada (múltiples instituciones,
      variables clínicas, anonimización); probablemente requiere trámite de ética propio, a
      confirmar
- [ ] 6.2 Evaluar el sistema sobre la nueva base, desagregado por edad y sexo
- [ ] 6.3 Comparar predicciones contra evaluación clínica de especialistas
- [ ] 6.4 Evaluar segmentación (no solo edad final) en subconjunto mexicano anotado, retomando
      el Comentario #10 de la revisión del artículo de maestría

## 7. Comparación entre poblaciones y análisis final (Requirement 7)

- [ ] 7.1 Comparar MAE/Dice entre RSNA y población mexicana con medida de incertidumbre
- [ ] 7.2 Identificar subgrupos (edad, sexo) con mayor degradación entre poblaciones
- [ ] 7.3 Análisis integral de confiabilidad y aplicabilidad clínica

## 8. Desarrollo del prototipo final (Requirement 8)

- [ ] 8.1 Decidir el formato del prototipo (CLI, servicio web, notebook interactivo)
- [ ] 8.2 Implementar el flujo completo: entrada → preprocesamiento → segmentación → predicción
      multimodal → reporte por imagen
- [ ] 8.3 Documentar el prototipo para uso fuera del proyecto

## 9. Escritura de artículo JCR doctoral (Requirement 9)

- [ ] 9.1 Redactar artículo sobre los resultados del sistema multimodal doctoral (distinto del
      artículo de *Technologies* ya publicado, que es de la maestría)

## 10. Escritura de la Tesis doctoral (Requirement 10)

- [ ] 10.1 Esqueleto de capítulos
- [ ] 10.2 Redacción
- [ ] 10.3 Aprobación del comité

## 11. Defensa de tesis doctoral (Requirement 11)

- [ ] 11.1 Programar fecha
- [ ] 11.2 Defender
