# 01 · Elección del modelo (E01–E06)

**Pregunta.** ¿Qué red y qué configuración estiman mejor la edad ósea a partir de cuatro regiones de
la mano?

**Método.** Experimentos 23 a 58, cambiando en lo posible una variable a la vez. Cada uno se evaluó
en la prueba independiente RSNA (n = 1,393) y en la cohorte mexicana (n = 99).

**Resultado.**

| Decisión | Evidencia (MAE RSNA / MEX, meses) |
|---|---|
| DenseNet121 entrenada desde cero, no una CNN simple | 14.6 / 16.8 contra 39.2 / 38.2 |
| DenseNet121 o InceptionV3 como red base | 14.2 / 16.4 y 13.6 / 17.3; VGG16 no aprende |
| Una red por región y fusionar sus predicciones | Fusionar vectores o usar una sola red da peor error |
| Imágenes de 224 px | 13.4 RSNA (exp 55) |
| Regiones recortadas a su caja | 10.7 / 13.5 (exp 57), el menor error obtenido |

**Conclusión.** El artículo publicó el exp 27: DenseNet121 a 112 px, con cada región en su posición
original. El exp 57 tiene menor error, pero no es el publicado y también cambia el tamaño de imagen, el
conjunto de entrenamiento y el rango de edad, así que la mejora no se debe a un solo factor.

**Detalle.** [Ablación de redes base](ablacion_backbones.md) · [tabla de todos los experimentos](tabla_maestra.md) ·
[conjuntos de datos](dataset.md)
