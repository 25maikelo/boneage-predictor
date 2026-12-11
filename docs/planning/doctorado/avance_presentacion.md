# Avance del doctorado: hallazgos clave

> Resumen pensado para copiar/pegar en una presentación: hallazgos con datos, tablas, imágenes y
> referencias. Cada sección corresponde a un objetivo del cronograma oficial (ver
> [`requirements.md`](requirements.md)). Detalle técnico completo en los documentos enlazados al
> inicio de cada sección.
>
> Última actualización: 2026-11-09 (ablación completa de parámetros, desglose exacto de los 220
> fallos de recorte, bugs del entrenamiento del segmentador, referencias corregidas). Presentación
> del avance del 2º semestre (jul-dic 2026) construida a partir de este documento con la misma
> estructura que `1er Semestre.pptx`.

## Contexto

El doctorado continúa un sistema de maestría ya publicado (*A Multi-Segment Fusion Architecture
for Bone Age Estimation*, revista *Technologies*, MDPI, 14, 520, 2026; PDF en
[`docs/publicaciones/`](../../publicaciones/2026_Lozano-Lopez_Technologies_14_520.pdf)): pipeline de preprocesamiento +
segmentación U-Net + 4 CNN por segmento + fusión, MAE = 5.77 meses (validación interna) / 13.70
meses (prueba independiente RSNA, 10.8% reservado; la validación externa es la cohorte mexicana). La propia tesis reconoció tres limitaciones a resolver: un
preprocesamiento sin explorar alternativas, fallos de segmentación sin analizar, y pérdida de
información al fusionar las 4 salidas de segmento de forma simple. Las dos primeras ya tienen
diagnóstico y, en el caso del preprocesamiento, corrección completa.

---

## 1. Diagnóstico de segmentación (Etapa 2)

> Detalle: [`results/doctorado/segmentacion_diagnostico/diagnostico.md`](../../results/doctorado/segmentacion_diagnostico/diagnostico.md)

**Pregunta**: ¿por qué falla el modelo de segmentación en producción (`hand-detector_00`), y el
problema es de arquitectura o de otra cosa?

**Hallazgo clave: el modelo nunca confunde una región con otra, solo pierde borde hacia el
fondo.** La matriz de confusión a nivel de píxel (76 imágenes de validación) muestra confusión
cruzada entre dedos prácticamente nula:

| Real \ Predicha | fondo | pinky | middle | thumb | wrist |
|---|:---:|:---:|:---:|:---:|:---:|
| pinky | 0.152 | **0.848** | 0.000 | 0.000 | 0.000 |
| middle | 0.117 | 0.000 | **0.883** | 0.000 | 0.000 |
| thumb | 0.131 | 0.000 | 0.000 | **0.869** | 0.000 |
| wrist | 0.147 | 0.000 | 0.000 | 0.000 | **0.852** |

![Matriz de confusión a nivel de píxel](../../results/doctorado/segmentacion_diagnostico/figures/matriz_confusion_pixel.png)

Dos causas distintas identificadas, con peso muy distinto:

1. **Recorte/rotación defectuoso** (`02_frame_and_zoom.py`) explica los peores casos (≈4-7% de
   las imágenes revisadas): pérdida completa de clases delgadas o falsos positivos sobre
   artefactos de la placa radiográfica. Esto **sí** justificó auditar el preprocesamiento
   (sección 2).
2. **Erosión de borde en estructuras delgadas** (meñique, muñeca) en imágenes bien encuadradas:
   patrón leve y extendido, no atribuible a la arquitectura del modelo.

**Conclusión operativa**: rehacer la grilla de arquitecturas de segmentación (Etapa 3) queda
**pausada**, sin evidencia que la justifique; en cambio, auditar el preprocesamiento quedó
priorizado con evidencia directa.

**Además, en el entrenamiento del segmentador** (`01_train_hand_detector.py`) se corrigieron dos
bugs (tareas 4.1.1 y 4.1.2 de [`tasks.md`](tasks.md)): la augmentation desincronizaba imagen y
máscara (Dice 0.1867 → 0.9073 tras el fix) y `ENCODER_WEIGHTS=None` colapsaba el entrenamiento.

---

## 2. Auditoría de preprocesamiento (Etapa 4)

> Detalle: [`results/doctorado/preprocesamiento_diagnostico/diagnostico.md`](../../results/doctorado/preprocesamiento_diagnostico/diagnostico.md) ·
> [`resumen_avance.md`](../../results/doctorado/preprocesamiento_diagnostico/resumen_avance.md)

**Motivación**: en la defensa de la maestría se pidió justificar los parámetros de CLAHE y Otsu.

| # | Hallazgo | Resultado |
|---|---|---|
| 1 | El recorte dejaba 27% de fondo/borde residual en promedio | Diagnosticado |
| 2 | Bajo contraste global rompe Otsu en ~2-5% de las imágenes | 2 alternativas probadas y descartadas; se documenta en vez de forzar |
| 3 | `clipLimit=2.0` de CLAHE no era el óptimo | Corregido a `clipLimit=4.0` |
| 4 | Bug: la rotación perdía contenido (canvas fijo) | Corregido (canvas expandido). Descartes 5.6% → 2.1% |
| 5 | Bug: rotación espuria de 90° en manos ya alineadas | Corregido (tolerancia de ángulo) |
| 6 | Bug: `convertScaleAbs` reflejaba el fondo oscuro | Corregido (`np.clip`) |

**Caso visual más claro (hallazgo 4)**: la mano se perdía por completo al rotar.

![Antes/después del fix de canvas expandido](../../results/doctorado/preprocesamiento_diagnostico/figures/bug_corrimiento_1748.png)

**Resultado final**: 4 defectos reales corregidos en producción, dataset completo (12,811
imágenes) regenerado. El recorte ahora solo falla en **220/12,811 (1.7%)** (hallazgo 7). Las
causas **se solapan**, por eso los porcentajes suman más de 100%:

| Causa | Imágenes | % de 220 |
|---|---:|---:|
| Bajo contraste global (hallazgo 2) | 156 | 70.9% |
| Bug de selección de contorno: el contorno más grande es una franja de borde negro de la placa, no la mano | 79 | 35.9% |
| Ambas causas a la vez | 35 | — |
| **Explicadas por al menos una** (156 + 79 − 35) | **200** | **90.9%** |
| Sin causa identificada | 20 | 9.1% |

El bug de selección de contorno quedó **cerrado sin fix**: se probaron y descartaron 4 vías con
evidencia (regla de mayoría y muestreo de esquinas en `verificar_inversion()`, recorte previo de
bordes con barrido de 8 umbrales, filtro de contornos por forma). Tras la inversión la mano queda
fusionada con el fondo, así que ningún paso posterior puede recuperarla.

**Ablación de parámetros: 10/10 completa.** Los 10 parámetros del preprocesamiento están
centralizados en [`config/preprocessing.py`](../../../config/preprocessing.py). `clipLimit` de
CLAHE (validado a escala completa) y `tileGridSize` (en muestra) se ablacionaron en la auditoría
inicial (hallazgo 3); los 8 restantes se barrieron uno a la vez sobre la muestra de 800 imágenes
(`random_state=42`), hallazgo 8 / tarea 4.1.10:

| Parámetro | Veredicto | Evidencia |
|---|---|---|
| `GAUSSIAN_BLUR_KERNEL` | Mejora modesta disponible | Descarte 2.12% `(3,3)` → 1.62% `(9,9)`; actual `(5,5)` |
| `DILATION_KERNEL_SIZE`, `DILATION_ITERATIONS` | Insensibles | Descarte constante de 1.88% en todo el rango |
| `MIN_CROP_AREA_RATIO` | Valor actual seguro | 1.75-1.88% de descarte entre 0.1 y 0.3 |
| `ANGLE_BOUNDARY_TOLERANCE` | No concluyente | La muestra no capturó casos de frontera; el hallazgo 5 sigue de referencia |
| `BLEND_CLAHE_WEIGHT`, `FINAL_CONTRAST_ALPHA`, `FINAL_CONTRAST_BETA` | Requieren validación visual | Valores más extremos mejoran contraste, entropía y saturación, pero el criterio de diseño original era visual |

**No se ha cambiado ningún valor** en `config/preprocessing.py` como resultado de esta ablación.

**Referencia clave**: el precedente de BoneXpert (herramienta comercial de referencia) es
rechazar explícitamente imágenes de mala calidad en vez de forzar un recorte. Tasas de rechazo
reportadas: **2.3%** (7/306) en una cohorte clínica de Leipzig con sospecha de falla de
crecimiento (Pape et al. 2025, [`referencias.md#d2`](referencias.md#d2)) y **0.4%** sobre RSNA
por "too few accepted bones", más 80 rechazos por "too sharp" y 4 por "no radius/mature"
contados aparte (Martin et al. 2022, [`referencias.md#d3`](referencias.md#d3)). Nuestro 1.7% es
del mismo orden de magnitud; la comparación más directa es con RSNA, el mismo dataset (ver
también la sección 4 de la revisión de literatura en
[`preprocesamiento_diagnostico/diagnostico.md`](../../results/doctorado/preprocesamiento_diagnostico/diagnostico.md)).

---

## 3. Trabajo adicional para el artículo JCR de la maestría

> Detalle: [`results/doctorado/experimentos_adicionales/analisis.md`](../../results/doctorado/experimentos_adicionales/analisis.md) ·
> [`resumen_avance.md`](../../results/doctorado/experimentos_adicionales/resumen_avance.md)

Respuesta a los 20 comentarios de la segunda ronda de revisión por pares del artículo ya
publicado:

| Estado | Cantidad |
|---|---:|
| ✅ Resuelto | 15 |
| 🗄️ Cerrado sin realizar (trabajo clínico real / sin `.docx` fuente) | 4 |
| 🗄️ Cerrado por publicación | 1 |

**Hallazgo más relevante para la tesis central del artículo**: un baseline nuevo (mano completa
sin segmentar) no difiere significativamente del modelo de fusión en validación interna, pero la
diferencia se vuelve significativa y grande bajo *distribution shift*:

| Evaluación | ΔMAE (whole-hand − fusión) | Significativo |
|---|---:|:---:|
| Interna (n=2,357) | +0.39 m | No (p=0.11) |
| Prueba independiente RSNA (n=1,393) | +0.86 m | Sí (p=0.016) |
| MEX externa (n=99) | +7.67 m | Sí, fuerte (p<0.0001) |

![Figura 8: identidad + regresión + IC 95%](../../results/doctorado/experimentos_adicionales/figures/figura8_mejorada_identidad_regresion.png)

Otros hallazgos notables: DenseNet121 e InceptionV3 son estadísticamente indistinguibles en MAE
pero tienen sesgos opuestos (+5.68m vs. −2.37m); el colapso de VGG16 se explica por ser la única
arquitectura sin BatchNorm/conexiones residuales entrenando desde cero, no por fuga de datos; y
el conteo de parámetros no predice la latencia real (DenseNet121 es el más liviano pero el más
lento en inferencia).

---

## Próximos pasos

- Cerrar la actividad C (tarea 3.4): cuantificar con metodología propia la pérdida de
  información de la fusión actual (concatenación + sexo), más allá de lo reconocido en la tesis.
- Etapa 5 (síntesis y adopción, tarea 4.1.11): experimentos de fusión end-to-end confirmando la
  mejora acumulada de los fixes de preprocesamiento en RSNA y MEX. Antes, validación visual de
  `BLEND_CLAHE_WEIGHT`/`FINAL_CONTRAST_ALPHA`/`FINAL_CONTRAST_BETA` y decisión sobre adoptar un
  `GAUSSIAN_BLUR_KERNEL` mayor.
- Diseño de la fusión multimodal (imagen + variables clínicas no identificativas): el corazón de
  la hipótesis doctoral, sin empezar todavía (depende de la base de datos mexicana ampliada,
  objetivo F). Primero, leer y citar las candidatas de literatura R1-R5 (tarea 1.3).

Ver [`tasks.md`](tasks.md) para el checklist completo.

## Referencias

- Halabi, S.S. et al. (2019). The RSNA Pediatric Bone Age Machine Learning Challenge. *Radiology*
  290(2), 498-503. doi: 10.1148/radiol.2018180736. [`referencias.md#t3--a4`](referencias.md#t3--a4)
- Beheshtian, E. et al. (2023). Generalizability and Bias in a Deep Learning Pediatric Bone Age
  Prediction Model Using Hand Radiographs. *Radiology* 306(2). doi: 10.1148/radiol.220505.
  [`referencias.md#t4--a15`](referencias.md#t4--a15)
- Thodberg, H.H., Kreiborg, S., Juul, A., Pedersen, K.D. (2009). The BoneXpert method for
  automated determination of skeletal maturity. *IEEE Transactions on Medical Imaging* 28(1),
  52-66. doi: 10.1109/TMI.2008.926067. Cita verificada (PubMed, PMID 19116188).
  [`referencias.md#d1`](referencias.md#d1)
- Pape, J. et al. (2025). A critical comparative study of the performance of three AI-assisted
  programs for bone age determination. *European Radiology* 35(3), 1190-1196.
  doi: 10.1007/s00330-024-11169-6. Fuente del 2.3% de rechazo. [`referencias.md#d2`](referencias.md#d2)
- Martin, D.D. et al. (2022). Accuracy and self-validation of automated bone age determination.
  *Scientific Reports* 12, 6388. doi: 10.1038/s41598-022-10292-y. Rechazo sobre RSNA.
  [`referencias.md#d3`](referencias.md#d3)
- Listado completo de referencias citadas en `Tesis.pdf`/`Protocolo.pdf`, con resumen y
  etiquetas por técnica: [`referencias.md`](referencias.md)
