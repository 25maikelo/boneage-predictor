# Avance: auditoría de preprocesamiento

> Resumen corto para presentar como avance. Detalle técnico completo en
> [`diagnostico.md`](diagnostico.md); versión con figuras para presentación visual en
> [`reporte_resumen_preprocesamiento.pdf`](reporte_resumen_preprocesamiento.pdf).

## Motivación

En la defensa de la maestría se pidió justificar los parámetros de CLAHE y Otsu usados en el
preprocesamiento (`02_frame_and_zoom.py`, `03_histogram_equalization.py`). Esto llevó a una
auditoría sistemática de ambos scripts con métricas propias de la imagen (fill ratio, contraste,
entropía, saturación), sin depender del segmentador ni de ningún modelo entrenado. Corresponde a
la Etapa 4 del plan de segmentación/preprocesamiento del doctorado
(ver [`fase_segmentacion.md`](../../../planning/doctorado/fase_segmentacion.md)).

## Qué se encontró y qué se corrigió

| # | Hallazgo | Resultado |
|---|---|---|
| 1 | El recorte dejaba 27% de fondo/borde residual en promedio | Diagnosticado; causa raíz identificada en los hallazgos 2, 4 y 5 |
| 2 | Bajo contraste global rompe la separación de Otsu en ~2-5% de las imágenes | Dos alternativas (equalizeHist, sustracción de fondo) investigadas y descartadas con evidencia; se documenta y registra en vez de forzar un recorte |
| 3 | `clipLimit=2.0` de CLAHE no era el óptimo | Corregido a `clipLimit=4.0`: más contraste, menos saturación (validado en las 12,811 imágenes completas) |
| 4 | Bug: la rotación perdía contenido (canvas del mismo tamaño que la imagen original) | Corregido con canvas expandido antes de rotar. Descartes 5.6% → 2.1% (n=1,500) |
| 5 | Bug: rotación espuria de 90° en manos ya alineadas | Corregido con tolerancia en el ángulo de frontera que devuelve `cv2.minAreaRect` |
| 6 | Bug: `convertScaleAbs` reflejaba los tonos oscuros del fondo en vez de saturarlos | Corregido con recorte explícito a `[0, 255]` |

4 defectos reales corregidos en producción (2 geométricos, 1 de parámetros, 1 de aritmética), y 2
alternativas a Otsu investigadas y descartadas con evidencia cuantitativa (ninguna supera el ~5%
de casos extremos actual).

## Resultado sobre el dataset completo

Las 12,811 imágenes en `data/images/cropped/` y `data/images/equalized/` ya están regeneradas
con los cuatro fixes aplicados (jobs SLURM 560591 y 561442). El recorte final solo falla en
**220/12,811 imágenes (1.7%)**. Investigado a fondo (hallazgo 7): 71% es bajo contraste global
(hallazgo 2), 36% es un bug distinto (el contorno más grande elegido es una franja de borde
negro de la placa, no la mano; se solapan en 35 casos), y 9% sin causa identificada. Se probaron
y descartaron 4 vías de fix para el bug de franja de borde, ninguna da una mejora confiable;
queda documentado como causa conocida sin solución barata, igual que el bajo contraste.

## Parametrización para ablaciones futuras

Los 10 parámetros que antes estaban fijos dentro de las funciones (sin justificación registrada)
ahora están centralizados y documentados en
[`config/preprocessing.py`](../../../../config/preprocessing.py): kernel de blur, kernel e
iteraciones de dilatación, tolerancia del ángulo, área mínima de recorte, `clipLimit` y
`tileGridSize` de CLAHE, proporción de mezcla, y el ajuste final de contraste/brillo. Cada
parámetro tiene su valor y su razón documentados en el propio archivo, listo para ablacionarse
sin tocar el código del pipeline. **Estado real de la ablación**: de los 10, solo `clipLimit`
(validado a escala completa) y `tileGridSize` (solo en muestra) ya se compararon contra
alternativas (hallazgo 3); los otros 8 quedan centralizados pero sin barrer todavía.

## Siguiente paso

Etapa 5 del plan (síntesis y adopción): experimentos de fusión end-to-end confirmando la mejora
acumulada de estos fixes en RSNA y MEX. Ver
[`fase_segmentacion.md`](../../../planning/doctorado/fase_segmentacion.md) y
[`tasks.md`](../../../planning/doctorado/tasks.md) (tarea 4.1.10).
