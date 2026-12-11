# Experimentos

> Un renglón por experimento o análisis. `M##`: maestría y artículo publicado. `D##`: doctorado.
> MAE en meses. RSNA = prueba independiente RSNA (10.8% reservado); MEX = cohorte mexicana externa (n = 99).
> El detalle y los datos crudos están en la columna Evidencia.

## Maestría y artículo

| ID | Fecha | Pregunta | Datos | Resultado | Conclusión | Evidencia |
|---|---|---|---|---|---|---|
| M01 | 2026-03 | ¿Qué red base usar? (exps 23–28) | RSNA, MEX | InceptionV3 13.6 RSNA; DenseNet121 16.4 MEX; VGG16 no aprende | DenseNet121 e InceptionV3 empatan | [ablación](results/maestria/ablacion_backbones/2026-07-22_ablacion_backbones.md) |
| M02 | 2026-04 | ¿CNN simple o red preentrenada? (exps 33–34) | RSNA, MEX | 39.2 / 38.2 vs. 14.6 / 16.8 | Red preentrenada | [tabla maestra](results/maestria/2026-07-22_experiments_master.md) |
| M03 | 2026-04 | ¿Fusionar vectores en vez de predicciones? (exps 35–43) | RSNA, MEX | Mejor 23.0 / 21.0 (exp 43) | Peor que fusionar predicciones | [tabla maestra](results/maestria/2026-07-22_experiments_master.md) |
| M04 | 2026-04 | ¿Una sola CNN para las 4 regiones? (exps 44–46) | RSNA, MEX | Mejor 19.0 / 20.0 (exp 44) | Peor que una CNN por región | [tabla maestra](results/maestria/2026-07-22_experiments_master.md) |
| M05 | 2026-06 | ¿Género, LR, épocas, tamaño de imagen? (exps 47–56) | RSNA, MEX | Mejor 13.4 / 15.0 (exp 55, 224 px) | 224 px ayuda; lo demás, poco | [tabla maestra](results/maestria/2026-07-22_experiments_master.md) |
| M06 | 2026-07 | ¿Recortar cada región a su caja? (exps 57–58) | RSNA, MEX | 10.7 / 13.5 (exp 57) | Mejor configuración de la maestría | [tabla maestra](results/maestria/2026-07-22_experiments_master.md) |
| M07 | 2026-08 | Resultado publicado (F-DenseNet121) | interna 2,357 · RSNA 1,393 · MEX 99 | 5.77 / 13.70 / 16.38 | Gran brecha entre validación interna y datos nuevos | [artículo](publicaciones/2026_Lozano-Lopez_Technologies_14_520.pdf) |
| M08 | 2026-08 | ¿Sirve segmentar en 4 regiones? (exp 60, revisión) | interna · RSNA · MEX | Mano completa peor: +0.39 (n.s.) / +0.86 (p = 0.016) / +7.67 (p < 0.0001) | Segmentar sostiene la precisión en otra población | [análisis](results/doctorado/experimentos_adicionales/analisis.md) |
| M09 | 2026-10 | ¿Qué tan bien segmenta, por región? (revisión) | 76 de 379 anotadas | Dice meñique 0.78, medio 0.89, pulgar 0.86, muñeca 0.77 | Meñique y muñeca, las más débiles | [análisis](results/doctorado/experimentos_adicionales/analisis.md) |

## Doctorado

| ID | Fecha | Pregunta | Datos | Resultado | Conclusión | Evidencia |
|---|---|---|---|---|---|---|
| D01 | 2026-10-11 | ¿Dónde falla la segmentación? | 76 anotadas | 0% de confusión entre regiones; los 3 peores casos tienen el recorte defectuoso | El problema está en el preprocesamiento, no en la arquitectura | [diagnóstico](results/doctorado/segmentacion_diagnostico/diagnostico.md) |
| D02 | 2026-10-11 | ¿Por qué colapsa el segmentador sin pesos preentrenados? | runs 04 y 06 | Inestabilidad de optimización, no bug de código | Sin corrección; limitación conocida | [diagnóstico](results/doctorado/segmentacion_diagnostico/diagnostico.md#nota-colapso-con-encoder_weightsnone) |
| D03 | 2026-10-11 | ¿Qué tan bueno es el recorte y la ecualización? | muestra de 800 | 27% de fondo residual; 5.25% de descartes; CLAHE 2.0 no óptimo | Auditar el recorte | [diagnóstico](results/doctorado/preprocesamiento_diagnostico/diagnostico.md) |
| D04 | 2026-10-12 | ¿Mejoran CLAHE 4.0, `equalizeHist` antes de Otsu o restar el fondo? | 12,811 | CLAHE 4.0: 85.4% con más contraste; las otras dos dañan otras imágenes | Adoptar CLAHE 4.0; descartar las otras dos | [diagnóstico](results/doctorado/preprocesamiento_diagnostico/diagnostico.md) |
| D05 | 2026-10-14 | ¿La rotación pierde parte de la mano? | muestra de 1,500 | Descartes 5.6% → 2.1% con lienzo ampliado | Bug real; corregido (C04) | [diagnóstico](results/doctorado/preprocesamiento_diagnostico/diagnostico.md) |
| D06 | 2026-10-14 | ¿Hay giros de 90° innecesarios? | muestra de 800 | 3.0% cambian de ángulo | Bug real; corregido (C05) | [diagnóstico](results/doctorado/preprocesamiento_diagnostico/diagnostico.md) |
| D07 | 2026-10-14 | ¿La ecualización final altera los negros? | 1 imagen | Refleja los tonos más oscuros en vez de saturarlos | Bug real; corregido (C06) | [diagnóstico](results/doctorado/preprocesamiento_diagnostico/diagnostico.md) |
| D08 | 2026-10-27 | ¿Por qué siguen fallando 220 recortes? | 220 + 3,000 control | 121 solo contraste, 44 solo franja negra, 35 ambas, 20 sin causa; 4 soluciones probadas, todas dañan otras imágenes | Se registran, no se fuerzan | [diagnóstico](results/doctorado/preprocesamiento_diagnostico/diagnostico.md), [catálogo](results/doctorado/preprocesamiento_diagnostico/fallos_recorte_220.pdf) |
| D09 | 2026-11-04 | ¿Importan los otros 8 parámetros del preprocesamiento? | muestra de 800 | Blur mayor: mejora modesta; dilatación insensible; 3 parámetros mejoran métricas pero sin revisión visual | Sin cambios a la configuración | [diagnóstico](results/doctorado/preprocesamiento_diagnostico/diagnostico.md) |
| D10 | 2026-11-23 | ¿Cuántas imágenes afectaba cada causa? | 12,811 | Rotación 817, giro 90° 362, negros 12,722, CLAHE 10,717; descartes 641 → 220 | Las correcciones cubren toda la base | [diagnóstico](results/doctorado/preprocesamiento_diagnostico/diagnostico.md) |
