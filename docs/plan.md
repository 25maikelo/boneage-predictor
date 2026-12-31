# Plan de acción

Las etapas van en el orden en que se hicieron o se harán. `T##` es la ficha de trabajo en
[tasks.md](specs/doctorado/tasks.md).

## Hecho

| Etapa | Objetivo | Método | Justificación | Resultado |
|---|---|---|---|---|
| [1. Elección del modelo](../results/01_eleccion_del_modelo/informe.md) | Elegir red y configuración | Comparar redes, tamaños de imagen y formas de fusión | No había una configuración de referencia para cuatro regiones | Una DenseNet121 por región, con fusión de predicciones |
| [2. Artículo](../results/02_articulo/informe.md) | Publicar y validar el sistema | Prueba RSNA, cohorte mexicana y comparación con la mano completa | Saber si funciona fuera de los datos de entrenamiento | 14.18 meses en RSNA y 16.38 en México, con los pesos conservados; segmentar ayuda |
| [3. Diagnóstico de la segmentación](../results/03_diagnostico_segmentacion/informe.md) | Saber por qué fallan algunas regiones | Analizar los errores en 76 imágenes anotadas | Un fallo de segmentación afecta la predicción | Los peores casos vienen del recorte |
| [4. Corrección del preprocesamiento](../results/04_correccion_preprocesamiento/informe.md) | Corregir recorte y contraste | Auditar, corregir cada defecto y medirlo en las 12,811 imágenes | Es el origen de los peores fallos | Recortes fallidos: 641 → 220 |
| [5. Segmentación regenerada](../results/05_segmentacion_regenerada/informe.md) | Rehacer las regiones con las imágenes corregidas (T4) | Segmentar toda la base y revisar una muestra | El modelo nuevo debe entrenarse con datos corregidos | Imágenes con alguna región vacía: 130 → 38, también con otro segmentador |
| [6. Segmentador del artículo](../results/06_segmentador_del_articulo/informe.md) | Saber qué segmentador dio las cifras publicadas (T25) | Reevaluar el modelo publicado con las copias de Drive | El archivo del clúster se reemplazó en octubre | Identificado y restaurado; se sigue con la corrida 34 |
| [7. Protocolo de comparación](specs/doctorado/protocolo_comparacion.md) | Fijar cómo se medirá la mejora (T3) | Modelo de referencia, datos, métricas, prueba estadística y criterio, antes de entrenar | Decidirlo antes evita ajustar la prueba al resultado | Dos modelos repetibles, misma semilla; mejora solo si baja ≥ 1 mes y es significativa en RSNA y en México |
| [8. Reentrenamiento](../results/README.md) | Obtener el modelo con datos corregidos (T5) | Entrenar de forma repetible la referencia y el corregido; solo cambian los datos y el segmentador | Aísla el efecto de las correcciones | Modelos A (exp 100) y B (exp 101) entrenados; los reemplazó la etapa 10 |
| [9. Validación coherente](../results/cambios.md) | Evaluar con el mismo preprocesamiento del entrenamiento (T16) | Unificar el código de recorte y ecualización | La validación usaba la versión anterior | Un solo módulo; el modelo publicado repite sus cifras exactas |
| [10. Guardado de la mejor época](../results/README.md) | Que cada modelo quede con sus mejores pesos (T26) | Corregir el guardado y repetir los dos entrenamientos | Se guardaba la última época, y la diferencia superaba el umbral de 1 mes | A (exp 102) y B (exp 103) entrenados con su mejor época |
| [11. Medición del impacto](../results/07_reentrenamiento/informe.md) | Saber si las correcciones bajan el error (T6) | Comparación pareada de B contra A en los tres conjuntos | Menos recortes fallidos no garantiza menos error | Sin diferencia demostrada: B baja 1.51 meses en RSNA, pero en México la diferencia no es significativa |

## En curso

Revisión de la literatura, continua durante todo el doctorado
([referencias](../bibliografia/referencias.md)).

## Por hacer

| Etapa | Objetivo | Método | Justificación | Ficha |
|---|---|---|---|---|
| 12. Base mexicana ampliada | Conseguir más pacientes y variables clínicas | Convenio, dictamen de ética y anonimización | Sin esos datos no hay fusión multimodal | T2 |
| 13. Fusión multimodal | Integrar imagen y datos clínicos | Comparar al menos dos de tres estrategias: temprana, intermedia y tardía | Es la hipótesis del doctorado | T7, T8, T9 |
| 14. Validación y comparación de poblaciones | Medir el error en México y frente a RSNA | Evaluar por edad y sexo, y contra especialistas | El uso clínico exige conocer dónde falla | Por crear |
| 15. Prototipo, artículo y tesis | Entregar el sistema y sus resultados | Flujo completo, artículo JCR, tesis y defensa | Requisitos del programa | Por crear |

La etapa 12 es un trámite; las etapas 13 y 14 la esperan.

## Requisitos del doctorado

| Req | Requisito | Periodo oficial | Estado | Etapas |
|---|---|---|---|---|
| A | Revisión de la literatura | 2026–2029 | 🔄 Continua | — |
| B | Registro del protocolo | 2026 ene–jun | ✅ Aprobado | — |
| C | Análisis del procedimiento existente | 2026 jul–dic | 🔄 Falta medir la pérdida de la fusión | 3, 4 |
| D | Corrección y mejora del procesamiento | 2027 ene–2028 jun | 🔄 Falta la fusión | 4, 5, 6, 8, 9, 10, 13 |
| E | Evaluación con nuevos criterios | 2028 ene–jun | 🔄 Protocolo fijado y medición A/B hecha (T6) | 7, 11 |
| F | Validación en población mexicana | 2028 jul–dic | ⬜ | 12, 14 |
| G | Comparación entre poblaciones | 2028 jul–dic | ⬜ | 14 |
| H | Prototipo final | 2028 jul–dic | ⬜ | 15 |
| I | Artículo JCR | 2028 jul–dic | ⬜ | 15 |
| J | Tesis | 2029 ene–dic | ⬜ | 15 |
| K | Defensa | 2029 jul–dic | ⬜ | 15 |
