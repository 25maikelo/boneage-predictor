# 06 · Segmentador del artículo (E21)

**Pregunta.** ¿Qué segmentador produjo las cifras del artículo? El 2026-10-11, el entrenamiento de la
corrida 34 sobrescribió el archivo de `hand-detector_00`, porque el entrenador guardaba cada modelo
también encima del activo.

**Método.** Se bajaron los dos archivos que había en Drive y se compararon con la corrida 34 en tres
pruebas: reevaluar el exp 27 en México, rehacer las regiones de 60 imágenes al azar (semilla 42) con el
código de entonces, y medir el Dice en las 76 imágenes de validación.

**Resultado.** El del artículo es el archivo del **2026-04-22**: coincide exactamente en todo.

| Prueba | Drive 2026-03-20 | Drive 2026-04-22 | Corrida 34 |
|---|---|---|---|
| Exp 27 en México: MAE (n) | no se midió | **16.38 (99)**, idéntico | 15.58 (100) |
| Regiones de entrenamiento idénticas | 0 de 240 | **240 de 240** | 0 de 240 |
| Máscaras de junio idénticas | 0 de 60 | **60 de 60** | 0 de 60 |
| Dice meñique / medio / pulgar / muñeca | 0.89 / 0.91 / 0.91 / 0.90 | 0.78 / 0.89 / 0.86 / 0.77 | 0.87 / 0.91 / 0.90 / 0.89 |
| Dice de las cuatro regiones | **0.902** | 0.826 | 0.892 |
| Dice agregado, con el fondo | 0.919 | 0.857 | 0.911 |

**Qué segmentador usó cada resultado**

| Resultado | Segmentador |
|---|---|
| Exp 27 (E07) y Dice por región (E09) | Drive 2026-04-22 |
| Diagnóstico de fallos (E10) y segmentación regenerada (E20) | Corrida 34 |

**Consecuencias**

1. **En el artículo.** El Dice de 0.9168 y el "codificador congelado" describen el modelo del 2026-03-20
   (agregado recalculado: 0.919). El que se usó tiene el codificador entrenable y un agregado de 0.857. La
   tabla por región sí es del modelo usado. El texto atribuye la diferencia entre 0.9168 y 0.83 a un cálculo
   "suave"; en realidad son dos modelos, y el agregado incluye el fondo. Los errores de edad no cambian.
2. **En E20.** La mejora de 130 a 38 imágenes con regiones vacías mezcla dos cambios: las imágenes
   corregidas y otro segmentador. No se puede atribuir solo a las correcciones.
3. **En E10.** Sus peores casos son de la corrida 34, no del segmentador del artículo.

**Estado de los archivos.** `hand-detector_00` tiene de nuevo el del artículo, y junto a él, como
`segmentation_model.h5`, el de marzo. Su `config.json` y su log son los de marzo; no se encontró registro
del entrenamiento del archivo de abril. No se perdió ningún segmentador (SHA-256 antes y después). El
activo es la corrida 34, la que generó la segmentación actual.

**Límites.** Las 76 imágenes sirvieron para elegir la mejor época de cada modelo, así que su Dice es
optimista. La diferencia entre el de marzo y la corrida 34 (0.902 y 0.892) es pequeña y no se probó si es
significativa. El de marzo es de Keras 3: para medirlo en TensorFlow 2.10 se trasladaron sus pesos.

**Decisión (2026-12-17).** El reentrenamiento usa la corrida 34, con la segmentación ya hecha en T4. La
comparación con el artículo medirá juntos el preprocesamiento corregido y el cambio de segmentador.

Evidencia: [comparación](datos/comparacion.json), [origen de las máscaras](datos/origen_de_las_mascaras.json)
y [scripts](scripts/).
