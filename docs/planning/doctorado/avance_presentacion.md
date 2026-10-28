# Avance del doctorado: hallazgos clave

> Resumen pensado para copiar/pegar en una presentación: hallazgos con datos, tablas, imágenes y
> referencias. Cada sección corresponde a un objetivo del cronograma oficial (ver
> [`requirements.md`](requirements.md)). Detalle técnico completo en los documentos enlazados al
> inicio de cada sección.

## Contexto

El doctorado continúa un sistema de maestría ya publicado (*A Multi-Segment Fusion Architecture
for Bone Age Estimation*, revista *Technologies*, MDPI): pipeline de preprocesamiento +
segmentación U-Net + 4 CNN por segmento + fusión, MAE = 5.7 meses (validación interna) / 13.70
meses (validación externa RSNA). La propia tesis reconoció tres limitaciones a resolver: un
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
imágenes) regenerado. El recorte ahora solo falla en **220/12,811 (1.7%)**: 71% por bajo
contraste global, 36% por un bug distinto (contorno de borde elegido en vez de la mano,
investigado y con 4 vías de fix descartadas con evidencia), 9% sin causa identificada. Los 10
parámetros del
preprocesamiento quedaron centralizados en
[`config/preprocessing.py`](../../../config/preprocessing.py), pero por ahora **solo 2 están
ablacionados** (`clipLimit` de CLAHE, validado a escala completa, y `tileGridSize`, solo en
muestra); los otros 8 (kernels de blur/dilatación, área mínima de recorte, tolerancia de ángulo,
mezcla, ajuste final de contraste) quedan listos para ablacionar pero todavía no se barrieron.

**Referencia clave**: el precedente de BoneXpert (herramienta comercial de referencia) es
rechazar explícitamente imágenes de mala calidad en vez de forzar un recorte, con tasas de
rechazo reales de 2.3%, el mismo orden de magnitud que nuestro 1.7-5% (ver
[`referencias.md`](referencias.md#p3)).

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
| RSNA externa (n=1,393) | +0.86 m | Sí (p=0.016) |
| MEX externa (n=99) | +7.67 m | Sí, fuerte (p<0.0001) |

![Figura 8: identidad + regresión + IC 95%](../../results/doctorado/experimentos_adicionales/figures/figura8_mejorada_identidad_regresion.png)

Otros hallazgos notables: DenseNet121 e InceptionV3 son estadísticamente indistinguibles en MAE
pero tienen sesgos opuestos (+5.68m vs. −2.37m); el colapso de VGG16 se explica por ser la única
arquitectura sin BatchNorm/conexiones residuales entrenando desde cero, no por fuga de datos; y
el conteo de parámetros no predice la latencia real (DenseNet121 es el más liviano pero el más
lento en inferencia).

---

## Próximos pasos

- Etapa 5 (síntesis y adopción): experimentos de fusión end-to-end confirmando la mejora
  acumulada de los fixes de preprocesamiento en RSNA y MEX.
- Diseño de la fusión multimodal (imagen + variables clínicas no identificativas): el corazón de
  la hipótesis doctoral, sin empezar todavía (depende de la base de datos mexicana ampliada,
  objetivo F).

Ver [`tasks.md`](tasks.md) para el checklist completo.

## Referencias

- Halabi, S.S. et al. (2019). The RSNA Pediatric Bone Age Machine Learning Challenge. *Radiology*
  290(2). [`referencias.md#t3`](referencias.md#t3)
- Beheshtian, E. et al. (2023). Generalizability and Bias in a Deep Learning Pediatric Bone Age
  Prediction Model Using Hand Radiographs. *Radiology* 306(2). [`referencias.md#t4`](referencias.md#t4)
- The BoneXpert method for automated determination of skeletal maturity.
  [`referencias.md#p3`](referencias.md#p3) (ver también sección 4 de
  [`preprocesamiento_diagnostico/diagnostico.md`](../../results/doctorado/preprocesamiento_diagnostico/diagnostico.md))
- Listado completo de referencias citadas en `Tesis.pdf`/`Protocolo.pdf`, con resumen y
  etiquetas por técnica: [`referencias.md`](referencias.md)
