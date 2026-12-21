# Protocolo de comparación (T3)

Fijado el 2026-12-17, antes de reentrenar. Responde a una pregunta: **¿las correcciones del
preprocesamiento bajan el error de edad ósea?** Si algo de aquí cambia, se cambia antes de ver resultados
y queda anotado al final, con fecha y motivo.

## Lo que faltó antes

- **Repetibilidad.** El entrenamiento no fijaba semillas. Dos entrenamientos idénticos del modelo del
  artículo (exp 27) dieron 5.77 y 13.13 meses en validación interna.
- **Pesos.** Del primer entrenamiento solo quedaron archivos truncados; sus cifras (5.77 y 13.70 en RSNA)
  ya no se pueden reproducir. El artículo mezcla cifras de los dos entrenamientos.
- **Segmentador.** Un entrenamiento posterior lo sobrescribió (E21, T25).

## Modelos

| Modelo | Regiones de entrada | Para qué |
|---|---|---|
| **A · referencia** | Maestría (`data/images/maestria_2026-06/segmented/`, segmentador `hand-detector_00`) | Base de la comparación |
| **B · corregido** | Doctorado (`data/images/segmented/`, corrida 34, T4) | Versión evaluada |
| Publicado | Pesos en `experiments/27/models/`, el segundo entrenamiento | Solo como referencia; no decide |

A y B usan la configuración del exp 27 sin otro cambio: DenseNet121 desde cero, 112×112, modo `spatial`,
`balanced_dataset.csv` (24–216 meses), género como entrada, `attention_loss`, sin validación cruzada. Se
entrenan una vez cada uno, con la misma semilla (42).

Entre A y B cambian dos cosas a la vez: el preprocesamiento corregido (C02, C04–C06) y el segmentador. La
comparación mide su efecto conjunto; no las separa.

El publicado no decide porque no es repetible: se entrenó sin semilla. Sus cifras con los pesos
guardados son 13.13 (interna), 14.18 (RSNA, n = 1,393) y 16.38 (México, n = 99).

## Repetibilidad (requisito para entrenar)

1. Semillas fijas en 42: `PYTHONHASHSEED`, `random`, NumPy y TensorFlow, y
   `tf.config.experimental.enable_op_determinism()`. El split ya usa `random_state=42`.
2. **Prueba antes de entrenar:** dos corridas cortas (1 época) con la misma semilla deben dar los mismos
   pesos. Si no, se busca la fuente y se documenta; no se entrena hasta resolverlo o aceptarlo por escrito.
3. Cada entrenamiento registra: commit, `config.py`, SHA-256 del CSV y del segmentador, SHA-256 de la lista
   de imágenes de entrada, versiones de TensorFlow y CUDA, nodo de GPU y job de SLURM.
4. Los pesos de A y B entran en la copia semanal de Drive (`scripts/respaldo.py`) en cuanto existen.

## Datos de evaluación

| Conjunto | n | Uso |
|---|---|---|
| Validación interna | 2,357 (20 % de 11,783, `random_state=42`) | Se reporta; no decide, porque eligió la mejor época |
| Prueba RSNA | 1,425 (10.8 % reservado) | **Decide** |
| Cohorte mexicana | 100 | **Decide** |

- Cada modelo se evalúa con el preprocesamiento con el que se entrenó: A con el de la maestría y B con el
  corregido (T16).
- La comparación es pareada sobre las imágenes que procesan los dos modelos. Las que no se pueden
  segmentar se reportan aparte, por modelo, y no se cuentan como acierto ni como error.

## Métricas

- **Principal:** error absoluto medio (MAE), en meses.
- **Secundarias:** sesgo (error con signo), desviación estándar del error, y % de imágenes dentro de ±6 y
  ±12 meses. Por sexo y por grupo de edad, solo descriptivas.

## Prueba estadística

- Wilcoxon pareado de dos colas sobre el error absoluto por imagen, α = 0.05.
- Intervalo de confianza del 95 % de la diferencia de MAE (B − A) por bootstrap pareado, con 10,000
  remuestreos y semilla 42.
- Como se exige mejora en RSNA **y** en México, no se corrige por comparaciones múltiples: cada conjunto
  debe pasar por su cuenta.

## Criterio de decisión

| Resultado | Condición |
|---|---|
| **Mejora** | En RSNA y en México: p < 0.05, intervalo por completo debajo de 0 y MAE al menos 1 mes menor |
| **Empeora** | En cualquiera de los dos: p < 0.05, intervalo por completo arriba de 0 y MAE al menos 1 mes mayor |
| **Sin diferencia demostrada** | Cualquier otro caso |

Siempre se reportan las cifras de cada conjunto, también las no significativas, con esas palabras: "la
diferencia no es significativa". Una mejora solo en RSNA o solo en México se describe, pero la conclusión
es "sin diferencia demostrada".

## Límites conocidos

- **Una sola semilla por modelo.** El resultado es repetible, pero refleja esa semilla. La diferencia entre
  5.77 y 13.13 muestra que otra semilla puede cambiarlo mucho.
- **Cohorte mexicana pequeña.** Con 99 imágenes, una mejora real de 1 mes puede no salir significativa.
- **Efecto conjunto.** No se sabe cuánto aporta el preprocesamiento y cuánto el segmentador.

## Cambios a este protocolo

- **2026-12-21 (T26), antes de evaluar ningún modelo nuevo en RSNA o México.** A y B pasan de los exps 100 y
  101 a los exps 102 y 103: misma configuración y semilla, pero se guarda la época con menor `val_loss` y no la
  última. Motivo: en los exps 100 y 101 se guardaba la última, y en validación interna la diferencia con la mejor
  superaba el umbral de 1 mes (B: 14.15 frente a 13.01). El modelo publicado se guardó con la última época, así
  que A ya no lo repite en ese punto; el publicado sigue sin decidir.
