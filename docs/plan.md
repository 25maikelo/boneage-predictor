# Plan de acción

Las etapas van en el orden en que se hicieron o se harán. `T##` es la ficha de trabajo en
[tasks.md](specs/doctorado/tasks.md).

## Hecho

| Etapa | Objetivo | Método | Justificación | Resultado |
|---|---|---|---|---|
| [1. Elección del modelo](../results/01_eleccion_del_modelo/informe.md) | Elegir red y configuración | Comparar redes, tamaños de imagen y formas de fusión | No había una configuración de referencia para cuatro regiones | Una DenseNet121 por región, con fusión de predicciones |
| [2. Artículo](../results/02_articulo/informe.md) | Publicar y validar el sistema | Prueba RSNA, cohorte mexicana y comparación con la mano completa | Saber si funciona fuera de los datos de entrenamiento | 13.70 meses en RSNA y 16.38 en México; segmentar ayuda |
| [3. Diagnóstico de la segmentación](../results/03_diagnostico_segmentacion/informe.md) | Saber por qué fallan algunas regiones | Analizar los errores en 76 imágenes anotadas | Un fallo de segmentación afecta la predicción | Los peores casos vienen del recorte |
| [4. Corrección del preprocesamiento](../results/04_correccion_preprocesamiento/informe.md) | Corregir recorte y contraste | Auditar, corregir cada defecto y medirlo en las 12,811 imágenes | Es el origen de los peores fallos | Recortes fallidos: 641 → 220 |
| [5. Segmentación regenerada](../results/05_segmentacion_regenerada/informe.md) | Rehacer las regiones con las imágenes corregidas (T4) | Segmentar toda la base y revisar una muestra | El modelo nuevo debe entrenarse con datos corregidos | Imágenes con alguna región vacía: 130 → 38, también con otro segmentador |
| [6. Segmentador del artículo](../results/06_segmentador_del_articulo/informe.md) | Saber qué segmentador dio las cifras publicadas (T25) | Reevaluar el modelo publicado con las copias de Drive | El archivo del clúster se reemplazó en octubre | Identificado y restaurado; se sigue con la corrida 34 |

## En curso

Revisión de la literatura, continua durante todo el doctorado
([referencias](../bibliografia/referencias.md)).

## Por hacer

| Etapa | Objetivo | Método | Justificación | Ficha |
|---|---|---|---|---|
| 6. Protocolo de comparación | Fijar cómo se medirá la mejora | Elegir modelo de referencia, datos, métricas y prueba estadística | Decidirlo antes evita ajustar la prueba al resultado | T3 |
| 7. Validación coherente | Evaluar con el mismo preprocesamiento del entrenamiento | Unificar el código de recorte y ecualización | Hoy la validación usa la versión anterior | T16 |
| 8. Reentrenamiento | Obtener el modelo con datos corregidos | Misma configuración que la referencia; solo cambian los datos | Aísla el efecto de las correcciones | T5 |
| 9. Medición del impacto | Saber si las correcciones bajan el error | Comparación pareada en los tres conjuntos | Menos recortes fallidos no garantiza menos error | T6 |
| 10. Base mexicana ampliada | Conseguir más pacientes y variables clínicas | Convenio, dictamen de ética y anonimización | Sin esos datos no hay fusión multimodal | T2 |
| 11. Fusión multimodal | Integrar imagen y datos clínicos | Comparar al menos dos de tres estrategias: temprana, intermedia y tardía | Es la hipótesis del doctorado | T7, T8, T9 |
| 12. Validación y comparación de poblaciones | Medir el error en México y frente a RSNA | Evaluar por edad y sexo, y contra especialistas | El uso clínico exige conocer dónde falla | Por crear |
| 13. Prototipo, artículo y tesis | Entregar el sistema y sus resultados | Flujo completo, artículo JCR, tesis y defensa | Requisitos del programa | Por crear |

La etapa 10 es un trámite y puede avanzar en paralelo con las etapas 6 a 9.

## Requisitos del doctorado

| Req | Requisito | Periodo oficial | Estado | Etapas |
|---|---|---|---|---|
| A | Revisión de la literatura | 2026–2029 | 🔄 Continua | — |
| B | Registro del protocolo | 2026 ene–jun | ✅ Aprobado | — |
| C | Análisis del procedimiento existente | 2026 jul–dic | 🔄 Falta medir la pérdida de la fusión | 3, 4 |
| D | Corrección y mejora del procesamiento | 2027 ene–2028 jun | 🔄 Falta la fusión | 4, 5, 7, 8, 11 |
| E | Evaluación con nuevos criterios | 2028 ene–jun | ⬜ | 6, 9 |
| F | Validación en población mexicana | 2028 jul–dic | ⬜ | 10, 12 |
| G | Comparación entre poblaciones | 2028 jul–dic | ⬜ | 12 |
| H | Prototipo final | 2028 jul–dic | ⬜ | 13 |
| I | Artículo JCR | 2028 jul–dic | ⬜ | 13 |
| J | Tesis | 2029 ene–dic | ⬜ | 13 |
| K | Defensa | 2029 jul–dic | ⬜ | 13 |
