# El proyecto

## Qué es

Un sistema que estima la edad ósea a partir de una radiografía de la mano. La edad ósea indica la
madurez del esqueleto y se usa para valorar el crecimiento de niños y adolescentes.

**Hipótesis.** Combinar la radiografía con variables clínicas no identificativas mejora la precisión, la
robustez y la consistencia frente a usar solo la imagen.

**Objetivo.** Fortalecer el sistema ya publicado: corregir su preprocesamiento, detectar y corregir
fallos de segmentación, y fusionar imagen y datos clínicos.

## Qué usa

**Datos**

| Conjunto | Imágenes | Para qué |
|---|---|---|
| RSNA, entrenamiento | 12,611; 11,783 tras balancear por edad | Entrenar y validar internamente |
| RSNA, prueba independiente | 1,425; 1,393 evaluadas | Medir el error en datos no vistos |
| Cohorte mexicana | 100; 99 evaluadas | Medir el error en otra población |

**Cómo funciona**

1. **Recorte:** endereza la mano y quita el fondo.
2. **Ecualización:** realza el contraste del hueso.
3. **Segmentación:** una U-Net localiza meñique, dedo medio, pulgar y muñeca.
4. **Predicción por región:** una red neuronal por cada región.
5. **Fusión:** combina las cuatro predicciones con el sexo y da la edad en meses.

**Herramientas.** Python, TensorFlow y OpenCV, en un clúster con GPU.

## Dónde está hoy

El modelo publicado usa DenseNet121. Se entrenó dos veces sin semilla fija, y el artículo mezcla cifras de
los dos entrenamientos. Error medio absoluto, en meses:

| Entrenamiento | Validación interna | Prueba RSNA | Cohorte mexicana |
|---|---|---|---|
| Primero (pesos perdidos) | 5.77 | 13.70 | 16.30 |
| Segundo (pesos conservados) | 13.13 | 14.18 | 16.38 |

Desde T3, todo entrenamiento es repetible ([protocolo](specs/doctorado/protocolo_comparacion.md)).
Dos límites motivan el doctorado: el error crece con datos nuevos, y la fusión es una concatenación
simple que no admite variables clínicas más allá del sexo.

**Más detalle:** [plan](plan.md) · [resultados](../results/README.md) ·
[artículo](../results/02_articulo/2026_Lozano-Lopez_Technologies_14_520.pdf)
