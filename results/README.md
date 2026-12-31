# Resultados

> Un renglón por experimento o análisis, en el orden en que se hicieron. MAE en meses.
> RSNA = prueba independiente RSNA (10.8 % reservado); MEX = cohorte mexicana externa (n = 99).
> Los cambios de código que salieron de aquí están en [cambios.md](cambios.md) (`C##`).

| Etapa | Qué se buscó |
|---|---|
| [01_eleccion_del_modelo/](01_eleccion_del_modelo/informe.md) | Red base y configuración del sistema |
| [02_articulo/](02_articulo/informe.md) | Resultado publicado y análisis pedidos en la revisión |
| [03_diagnostico_segmentacion/](03_diagnostico_segmentacion/informe.md) | Dónde y por qué falla la segmentación |
| [04_correccion_preprocesamiento/](04_correccion_preprocesamiento/informe.md) | Auditoría y corrección del recorte y la ecualización |
| [05_segmentacion_regenerada/](05_segmentacion_regenerada/informe.md) | Segmentación rehecha sobre la base corregida |
| [06_segmentador_del_articulo/](06_segmentador_del_articulo/informe.md) | Qué segmentador dio las cifras publicadas |

| ID | Fecha | Pregunta | Datos | Resultado | Conclusión | Evidencia |
|---|---|---|---|---|---|---|
| E01 | 2026-03 | ¿Qué red base usar? (exps 23–28) | RSNA, MEX | InceptionV3 13.6 RSNA; DenseNet121 16.4 MEX; VGG16 no aprende | DenseNet121 e InceptionV3 empatan | [ablación](01_eleccion_del_modelo/ablacion_backbones.md) |
| E02 | 2026-04 | ¿CNN simple o una red conocida (DenseNet121)? (exps 33–34) | RSNA, MEX | 39.2 / 38.2 vs. 14.6 / 16.8 | DenseNet121, entrenada desde cero | [tabla maestra](01_eleccion_del_modelo/tabla_maestra.md) |
| E03 | 2026-04 | ¿Fusionar vectores en vez de predicciones? (exps 35–43) | RSNA, MEX | Mejor 23.0 / 21.0 (exp 43) | Peor que fusionar predicciones | [tabla maestra](01_eleccion_del_modelo/tabla_maestra.md) |
| E04 | 2026-04 | ¿Una sola CNN para las 4 regiones? (exps 44–46) | RSNA, MEX | Mejor 19.0 / 20.0 (exp 44) | Peor que una CNN por región | [tabla maestra](01_eleccion_del_modelo/tabla_maestra.md) |
| E05 | 2026-06 | ¿Género, LR, épocas, tamaño de imagen? (exps 47–56) | RSNA, MEX | Mejor 13.4 / 15.0 (exp 55, 224 px) | 224 px ayuda; lo demás, poco | [tabla maestra](01_eleccion_del_modelo/tabla_maestra.md) |
| E06 | 2026-07 | ¿Recortar cada región a su caja? (exps 57–58) | RSNA, MEX | 10.7 / 13.5 (exp 57) | Mejor configuración; no es la publicada | [tabla maestra](01_eleccion_del_modelo/tabla_maestra.md) |
| E07 | 2026-08 | Resultado publicado (F-DenseNet121, exp 27) | interna 2,357 · RSNA 1,393 · MEX 99 | 13.13 / 14.18 / 16.38 con los pesos conservados; el artículo da también 5.77 / 13.70, de un primer entrenamiento perdido | Gran brecha entre validación interna y datos nuevos; sin semilla, dos entrenamientos difieren mucho | [artículo](02_articulo/2026_Lozano-Lopez_Technologies_14_520.pdf) |
| E08 | 2026-08 | ¿Sirve segmentar en 4 regiones? (exp 60) | interna · RSNA · MEX | Mano completa peor: +0.39 (n.s.) / +0.86 (p = 0.016) / +7.67 (p < 0.0001) | Segmentar sostiene la precisión en otra población | [informe](02_articulo/informe.md) |
| E09 | 2026-10 | ¿Qué tan bien segmenta, por región? | 76 de 379 anotadas | Dice meñique 0.78, medio 0.89, pulgar 0.86, muñeca 0.77 | Meñique y muñeca, las más débiles | [informe](02_articulo/informe.md) |
| E10 | 2026-10-11 | ¿Dónde falla la segmentación? | 76 anotadas | 0 % de confusión entre regiones; los 3 peores casos tienen el recorte defectuoso | El problema está en el preprocesamiento, no en la arquitectura | [informe](03_diagnostico_segmentacion/informe.md) |
| E11 | 2026-10-11 | ¿Por qué colapsa el segmentador sin pesos preentrenados? | runs 04 y 06 | Inestabilidad de optimización, no bug de código | Sin corrección; limitación conocida | [informe](03_diagnostico_segmentacion/informe.md#nota-colapso-con-encoder_weightsnone) |
| E12 | 2026-10-11 | ¿Qué tan bueno es el recorte y la ecualización? | muestra de 800 | 27 % de fondo residual; 5.25 % de descartes; CLAHE 2.0 no óptimo | Auditar el recorte | [informe](04_correccion_preprocesamiento/informe.md) |
| E13 | 2026-10-12 | ¿Mejoran CLAHE 4.0, `equalizeHist` antes de Otsu o restar el fondo? | 12,811 | CLAHE 4.0: 85.4 % con más contraste; las otras dos dañan otras imágenes | Adoptar CLAHE 4.0 (C02); descartar las otras dos | [informe](04_correccion_preprocesamiento/informe.md) |
| E14 | 2026-10-14 | ¿La rotación pierde parte de la mano? | muestra de 1,500 | Descartes 5.6 % → 2.1 % con lienzo ampliado | Bug real; corregido (C04) | [informe](04_correccion_preprocesamiento/informe.md) |
| E15 | 2026-10-14 | ¿Hay giros de 90° innecesarios? | muestra de 800 | 3.0 % cambian de ángulo | Bug real; corregido (C05) | [informe](04_correccion_preprocesamiento/informe.md) |
| E16 | 2026-10-14 | ¿La ecualización final altera los negros? | 1 imagen | Refleja los tonos más oscuros en vez de saturarlos | Bug real; corregido (C06) | [informe](04_correccion_preprocesamiento/informe.md) |
| E17 | 2026-10-27 | ¿Por qué siguen fallando 220 recortes? | 220 + 3,000 control | 121 solo contraste, 44 solo franja negra, 35 ambas, 20 sin causa; 4 soluciones probadas, todas dañan otras imágenes | Se registran, no se fuerzan | [informe](04_correccion_preprocesamiento/informe.md), [catálogo](04_correccion_preprocesamiento/fallos_recorte_220.pdf) |
| E18 | 2026-11-04 | ¿Importan los otros 8 parámetros del preprocesamiento? | muestra de 800 | Blur mayor: mejora modesta; dilatación insensible; 3 parámetros mejoran métricas pero sin revisión visual | Sin cambios a la configuración | [informe](04_correccion_preprocesamiento/informe.md) |
| E19 | 2026-11-23 | ¿Cuántas imágenes afectaba cada causa? | 12,811 | Rotación 817, giro 90° 362, negros 12,722, CLAHE 10,717; descartes 641 → 220 | Las correcciones cubren toda la base | [informe](04_correccion_preprocesamiento/informe.md) |
| E20 | 2026-12-14 | ¿Mejora la segmentación con la base corregida? | 12,811 | Imágenes con alguna región vacía: 130 → 38 | Mejora en tres regiones; el dedo medio sigue en 34. También cambió el segmentador (E21) | [informe](05_segmentacion_regenerada/informe.md) |
| E21 | 2026-12-17 | ¿Qué segmentador dio las cifras del artículo? | 99 MEX · 60 de entrenamiento · 76 anotadas | El de Drive del 2026-04-22: predicciones y máscaras idénticas. Dice 0.826; corrida 34, 0.892; el de marzo, 0.902 | Restaurado en `hand-detector_00`; E10 y E20 usaron la 34 | [informe](06_segmentador_del_articulo/informe.md) |
| E22 | 2026-12-18 | Reentrenar de forma repetible la referencia (A, exp 100) y el corregido (B, exp 101) | interna 2,357 | Validación interna, última época (la guardada): A 12.93, B 14.15; en la mejor época, 13.17 y 13.01 | No decide: falta RSNA y MEX (T6). Se guarda la última época, no la mejor | [A](../experiments/100/registro_entrenamiento.json), [B](../experiments/101/registro_entrenamiento.json) |
| E23 | 2026-12-26 | Repetir A y B guardando la mejor época (T26; exps 102 y 103) | interna 2,357 | Validación interna del modelo guardado: A 13.62, B 12.95. Las regiones repiten exactamente el historial de 100 y 101 | Repetibles y listos para T6; no deciden | [A](../experiments/102/registro_entrenamiento.json), [B](../experiments/103/registro_entrenamiento.json) |
| E24 | 2026-12-31 | ¿Mejoran las correcciones la estimación? B (exp 103) frente a A (exp 102) (T6) | interna 2,357 · RSNA 1,392 · MEX 99 | MAE, B − A: RSNA −1.51 (IC −2.11 a −0.92, p < 0.001); México +0.18 (IC −2.90 a +2.98, p = 0.42), no significativa; interna −0.67 | Sin diferencia demostrada: mejora en RSNA, no en México. A no reproduce al publicado en RSNA (15.42 frente a 14.18) | [informe](07_reentrenamiento/informe.md) |
