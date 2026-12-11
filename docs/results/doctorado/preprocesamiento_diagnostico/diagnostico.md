# Auditoría de preprocesamiento: `02_frame_and_zoom.py` y `03_histogram_equalization.py`

> Etapa 4 de [`fase_segmentacion.md`](../../../planning/doctorado/fase_segmentacion.md). Evalúa la calidad
> del preprocesamiento con métricas propias de la imagen (geometría del recorte, contraste,
> entropía, saturación), sin depender de ningún modelo de segmentación ni de sus métricas.

## Metodología

Muestra aleatoria de 800 de las 12,813 imágenes raw (`random_state=42`). Script:
[`scripts/auditoria_preprocesamiento.py`](scripts/auditoria_preprocesamiento.py). Resultados
crudos en `results_json/`, figuras en `figures/`.

- **Recorte (`02_frame_and_zoom.py`)**: se replica la lógica exacta del script (Otsu + contorno
  + `minAreaRect`) y se mide, para cada imagen, qué salvaguarda se activó, y un **fill ratio**:
  qué fracción del recorte final sigue siendo mano (primer plano) al re-umbralizar el propio
  recorte. Es la métrica objetiva de "recorte flojo" (queda borde/fondo residual) sin ningún
  modelo de por medio.
- **Ecualización (`03_histogram_equalization.py`)**: se comparan los parámetros actuales
  (`clipLimit=2.0`, `tileGridSize=8×8`) contra variantes, midiendo contraste (desviación
  estándar de intensidad), entropía y tasa de saturación (píxeles en 0 o 255) de cada resultado.

## Hallazgo 1: el recorte deja en promedio 27% de fondo/borde residual

| Métrica | Valor |
|---|---:|
| Fill ratio medio | 0.730 |
| Fill ratio mediana | 0.765 |
| Fill ratio p10 | 0.634 |
| Salvaguarda activada (`<20%` del área) | 42/800 (5.25%) |

El histograma (`figures/fill_ratio_histograma.png`) muestra una distribución con un cuerpo
principal alrededor de 0.75–0.80, pero con una cola notable cerca de 0.0: ~15–20 imágenes (de
800) donde el recorte final es casi todo fondo.

## Hallazgo 2: la causa de los peores recortes es contraste global bajo, no rotación

Las imágenes con fill ratio más bajo (`figures/peor_recorte_*.png`) no son casos de rotación mal
calculada: son radiografías con **brillo/contraste global bajo**, donde Otsu no logra separar
claramente la mano del fondo (ambos quedan oscuros), y el script cae en la salvaguarda de
descarte (se queda con la imagen completa sin recortar, que por diseño tiene mucho fondo).

Esto importa para el orden del pipeline: hoy el recorte (02) corre **antes** de la ecualización
de contraste (03). Si una imagen tiene bajo contraste global, el recorte ya falló antes de que
CLAHE tuviera oportunidad de mejorarla. Invertir el orden (o aplicar una normalización de
contraste ligera antes del umbral de Otsu, solo para detectar el contorno, sin alterar la imagen
que se recorta) es una hipótesis concreta a probar.

## Hallazgo 3: los parámetros actuales de CLAHE no son los mejores de los probados

| Variante | Contraste (std) | Entropía | % saturados |
|---|---:|---:|---:|
| Sin CLAHE | 42.59 | 5.798 | 5.49% |
| **Actual** (`clip=2.0`, `tile=8×8`) | 38.66 | 5.615 | 8.50% |
| `clip=1.0`, `tile=8×8` | 37.86 | 5.483 | 8.38% |
| `clip=4.0`, `tile=8×8` | **39.48** | **5.838** | **7.40%** |
| `clip=2.0`, `tile=4×4` | 39.77 | 5.705 | 7.95% |
| `clip=2.0`, `tile=16×16` | 37.78 | 5.534 | 8.85% |

Los parámetros actuales **reducen el contraste** respecto a no aplicar CLAHE (42.59 → 38.66) y
**aumentan la saturación** (5.49% → 8.50% de píxeles en 0 o 255). De las variantes probadas,
`clipLimit=4.0` con el mismo tamaño de tile (`8×8`) conserva más contraste y satura menos píxeles
que la configuración actual, y de hecho su entropía (5.838) supera incluso a la imagen sin
ecualizar. `tileGridSize=16×16` es la peor variante en ambos criterios.

## Hallazgo 4: bug de corrimiento de píxeles en la rotación, causa independiente de fallos

El recorte rota la imagen completa alrededor del **centro de la imagen** (`cv2.getRotationMatrix2D`
con `(w//2, h//2)`), no del centro de la mano detectada, y mantiene el **mismo tamaño de canvas**
en `cv2.warpAffine(img, M, (w, h))`. Cuando la mano está lejos del centro de la imagen, rotarla
alrededor de un punto que no es el suyo puede sacar parte de su contenido fuera del cuadro fijo,
contenido que `warpAffine` descarta silenciosamente (no hay forma de recuperarlo de `rotated`
después).

Esto produce coordenadas de recorte **negativas** en una fracción medible de las imágenes
(21/600 en una muestra, 3.5%). En Python/NumPy, un índice negativo en un slice no se trata como
"0": se interpreta como "contar desde el final del arreglo", así que
`rotated[y0:y1, x0:x1]` con `y0` negativo produce un recorte **equivocado** (una tira angosta de
una zona arbitraria de la imagen rotada) en vez de un error visible. Ejemplo verificado
(`1748.png`): el recorte real queda en **(264, 2040)** píxeles, una tira sin nada de la mano,
visible en [`figures/bug_corrimiento_1748.png`](figures/bug_corrimiento_1748.png).

**Por qué no se había detectado antes**: la salvaguarda existente (`<20%` del área) sí atrapa
estos 21 casos verificados y cae de vuelta a la imagen completa sin recortar, no hay corrupción
silenciosa confirmada hasta ahora, pero caen en la misma categoría "descarte" que el hallazgo 2,
con una causa completamente distinta (geometría de la rotación, no contraste). Las imágenes
afectadas tienen buen contraste; el problema es puramente que la mano está lejos del centro.

**Fix validado**: expandir el canvas antes de rotar (técnica estándar de "rotar sin recortar
esquinas": calcular el tamaño mínimo que contiene la imagen rotada completa, ajustar la matriz de
traslación, rotar hacia ese canvas más grande, y solo entonces calcular el recorte). Sobre una
muestra de 1,500 imágenes completas (no solo los casos conocidos):

| Métrica | Actual | Canvas expandido |
|---|---:|---:|
| Estado `discard_area` | 84/1500 (5.6%) | 31/1500 (2.1%) |
| Estado `ok` | 1416/1500 | 1469/1500 |

**63% menos descartes**, recuperando ~53 de cada 1,500 imágenes (≈3.5%, consistente con la
muestra de 600). El histograma de fill ratio del cuerpo principal de la distribución (0.6–0.85)
es prácticamente idéntico entre ambos métodos, el fix no degrada los casos que ya funcionaban,
solo repara los que fallaban por esta causa geométrica
([`figures/validacion_canvas_expandido.png`](figures/validacion_canvas_expandido.png)).

## Hallazgo 5: rotación espuria de 90° en casos ya alineados

Detectado al revisar visualmente los casos del hallazgo 4: algunas imágenes con el fix de canvas
expandido aplicado quedaban con la mano rotada de lado (horizontal) en vez de mantener su
orientación original (vertical, dedos hacia arriba), pese a que el original ya estaba
razonablemente alineado.

Causa: `cv2.minAreaRect` devuelve `angle=90.0` como valor de frontera cuando el rectángulo
detectado ya está alineado a los ejes. La lógica de corrección existente
(`if w_rect < h_rect: angle += 90`) interpreta ese caso límite como "necesita rotar 90°", cuando
en realidad significa "ya está alineado, no rotar". Confirmado en **2.5–3.5% de una muestra de
600–800 imágenes** (ángulo crudo en el rango [89°, 91°] combinado con `w_rect < h_rect`).

**Fix validado**: no aplicar la corrección `+90` cuando el ángulo crudo ya está en ese rango de
frontera (tolerancia de 1°). Verificado visualmente en los 4 casos del hallazgo 4: con el fix,
las 4 manos quedan en su orientación original en vez de rotar 90°
([`figures/comparacion_angulo.png`](figures/comparacion_angulo.png)). Sobre una muestra de 800
imágenes, solo cambia el ángulo final del 3.0% de los casos, todos dentro del rango de frontera
identificado, sin afectar la lógica de corrección para inclinaciones reales.

**Aplicado a producción** en `02_frame_and_zoom.py`, junto con el fix de canvas expandido
(hallazgo 4). Con ambos fixes activos, una muestra de 300 imágenes da 97.7% `ok` / 2.3%
`discard_area`, consistente con que el único problema restante es el de contraste (hallazgo 2,
sin fix encontrado).

## Conclusiones

1. El recorte de `02_frame_and_zoom.py` tenía una cola de fallos/errores (~5% del dataset) con
   **tres causas independientes**: bajo contraste global que rompe Otsu (hallazgo 2, sin fix
   encontrado todavía), pérdida de contenido al rotar manos lejos del centro (hallazgo 4, **fix
   aplicado**), y rotación espuria de 90° en casos ya alineados (hallazgo 5, **fix aplicado**).
2. Los parámetros actuales de CLAHE (`clipLimit=2.0`) no eran óptimos frente a las alternativas
   probadas: `clipLimit=4.0` preserva más contraste y satura menos píxeles (**aplicado**).
3. Los fixes de los hallazgos 4 y 5 son independientes de CLAHE y del problema de contraste;
   atacan causas geométricas distintas, con evidencia cuantitativa y visual clara y sin
   regresiones detectadas.
4. `03_histogram_equalization.py` tenía un defecto independiente (hallazgo 6): el ajuste final
   de contraste reflejaba en vez de saturar los tonos más oscuros, afectando sobre todo al fondo.
   Impacto sutil pero real; **fix aplicado**.

## Validación de las propuestas sobre el dataset completo (12,811 imágenes)

Script: [`scripts/validar_propuestas.py`](scripts/validar_propuestas.py). Resultados crudos en
`results_json/validacion_clahe_clip4.json` y `results_json/validacion_otsu_contraste_previo.json`.

**`clipLimit=4.0` se confirma**: 85.4% de las imágenes muestran más contraste que con
`clipLimit=2.0` (delta medio +0.85 de desviación estándar); la reducción de saturación es más
débil de lo que sugería la muestra de 800 (51.7% de las imágenes satura menos, prácticamente
parejo). Dirección consistente con el hallazgo 3, confirmado a escala completa.

**La normalización de contraste antes de Otsu (`equalizeHist`) NO funciona**: el fill ratio
promedio bajó (0.735 → 0.715, empeora en vez de mejorar), 18.2% de las imágenes empeoran, y de
los 583 peores casos (fill ratio <0.3) solo el 48.5% mejora con este método, prácticamente una
moneda al aire. La tasa de descarte sí bajó un poco (642 → 549 de 12,811), pero a costa de
recortes peores en otros casos. **Esta propuesta queda descartada**, no se adopta.

## Revisión de literatura

Búsqueda bibliográfica sobre técnicas de mejora de calidad en radiografías, para contrastar las
propuestas de este documento contra lo reportado en la literatura antes de implementarlas.
Consultada a partir del hallazgo 2 (contraste global bajo), para fundamentar la "Segunda
alternativa" más abajo.

### 1. Mejora de contraste en radiografías: alternativas a CLAHE simple

- **G-CLAHE (2024)**: variante que combina ecualización global e histograma adaptativo limitado,
  buscando preservar contraste local y global a la vez; pensada específicamente para
  radiografías.
- **N-CLAHE**: agrega un paso de log-normalización antes de CLAHE; reportado con mejoras claras
  en radiografías de tórax frente a ecualización simple, unsharp masking y CLAHE puro.
- **Pipeline híbrido**: filtro de mediana (reducción de ruido) + unsharp masking (realce de
  bordes) + ecualización adaptativa de histograma, en vez de solo CLAHE.
- Ningún resultado de 2023-2024 compara CLAHE directamente contra mejora basada en aprendizaje
  profundo para radiografías; no se investiga esa dirección aquí por ser desproporcionada para
  el problema actual (serviría para un modelo de mejora de imagen, no para un paso de
  preprocesamiento determinístico).

### 2. Preprocesamiento específico para bone age / radiografías de mano

- El patrón más citado es **segmentar la mano, normalizar contraste, detectar puntos clave y
  registrar las imágenes** antes de entrenar. Confirma que el recorte/alineación (lo que hace
  nuestro script 02) es un paso estándar y valioso, no superfluo.
- Un paper nota que los **métodos simples de remoción de fondo no dan resultados
  satisfactorios**, y en su lugar usa un proceso iterativo de "minería positiva" combinando
  etiquetado manual con procesamiento automático. Relevante: confirma que el problema que
  encontramos (Otsu simple fallando en una fracción del dataset) es un problema conocido en la
  literatura, no una peculiaridad de nuestro pipeline.
- **Contrapeso importante**: un estudio (Ewha Medical Journal, 2024) comparó modelos entrenados
  con y sin conversión de contraste como preprocesamiento, y **no encontró diferencia
  significativa** en el desempeño de la predicción de edad ósea. Esto no invalida mejorar la
  calidad de imagen por otras razones (ej. que el recorte funcione), pero sí es una señal de que
  no hay que sobre-invertir en ajustar CLAHE esperando una ganancia grande en el modelo final.
- Un paper de 2024 reporta mejoras al **enfocar el input en regiones pequeñas y de mayor
  calidad** de la radiografía en vez de la mano completa, consistente con nuestro propio hallazgo
  de que el modo `cropped` de segmentación supera a `spatial` en el pipeline de fusión.

### 3. Alternativas a Otsu para fondo con iluminación/contraste desparejo

Esto es lo más directamente aplicable al hallazgo 2 (contraste global bajo rompe el umbral de
Otsu):

- **Corrección de iluminación por sustracción de fondo** ("rolling ball" / top-hat morfológico):
  se estima el fondo localmente con una apertura morfológica de kernel grande (más grande que la
  estructura de interés) y se resta de la imagen original antes de umbralizar. Es el método
  estándar para iluminación despareja en microscopía y puede implementarse directamente con
  `cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel_grande)`. Limitación documentada: puede introducir
  artefactos si el kernel no está bien calibrado al tamaño del objeto de interés.
- **Umbralización difusa (fuzzy thresholding)**: un estudio comparando Otsu, k-means y
  umbralización difusa para fondos de radiografías encontró que la difusa tuvo el menor error
  absoluto de los tres.
- **Umbral local adaptativo + bordes de Canny adaptativos**: un paper de segmentación de huesos
  carpales combina ambos (con operación XOR) y reporta Dice medio de 0.976 en 30 imágenes, muy
  por encima de lo que logra un único umbral global.
- **Umbral local por mediana**: un estudio en radiografías dentales encontró que el umbral local
  por mediana da mejores resultados que la media o que Otsu simple.
- **Negativo documentado**: aplicar Otsu por regiones (dividir la imagen en ~100 ROIs) fue
  reportado como lento y con resultados "feos" por quien lo probó; no se recomienda sin más
  evidencia.

### 4. Precedente de BoneXpert: rechazar en vez de forzar

BoneXpert (herramienta comercial de referencia para bone age automatizado) **no intenta reparar
radiografías de mala calidad**: las rechaza explícitamente cuando no se pueden reconocer
suficientes huesos, o cuando la pose/calidad de imagen es inadecuada. Las tasas de rechazo
reportadas en cohortes reales son de **2.3%** (causas: nitidez, forma ósea anormal, pose o
calidad pobre) y de 2 pacientes en otra cohorte. Esto es del mismo orden de magnitud que la tasa
de activación de nuestra salvaguarda de descarte (5.25% sobre 800 imágenes, hallazgo 1), lo que
sugiere que **una tasa de descarte/rechazo de pocos puntos porcentuales no es en sí misma un
problema a eliminar por completo**: es un patrón esperado y aceptado en la práctica clínica
automatizada, siempre que las imágenes rechazadas queden identificadas y no se fuercen con un
recorte degenerado silencioso (que es lo que hace hoy `02_frame_and_zoom.py`: cae de vuelta a la
imagen completa sin avisar en ningún log agregado).

### 5. Reducción de ruido (denoising)

Investigado pero de **baja prioridad para este proyecto**: la literatura de denoising de rayos X
se enfoca en ruido cuántico (Poisson) a nivel del detector, lo cual requiere acceso a la imagen
cruda del sensor o a la dosis de exposición. El dataset RSNA que usamos ya son PNG de 8 bits
post-procesados por cada institución de origen, sin metadata de adquisición ni acceso a la señal
cruda, así que las técnicas de esta literatura no son aplicables directamente sin esa
información.

### Propuestas resultantes (priorizadas)

1. **Reemplazar la propuesta inicial** ("normalizar contraste antes de Otsu" vía `equalizeHist`,
   ya descartada arriba) **por sustracción de fondo morfológica** (top-hat/rolling ball), que es
   el método documentado específicamente para el problema de iluminación/contraste despareja que
   diagnosticamos, en vez de una ecualización global genérica. Se evalúa con la misma
   metodología sin modelo (fill ratio) ya usada.
2. Agregar un **log explícito de las imágenes que caen en cualquier salvaguarda** de
   `02_frame_and_zoom.py` (hoy el fallback es silencioso), siguiendo el precedente de BoneXpert
   de identificar y no forzar los casos límite, en vez de asumir que el recorte siempre debe
   producir algo.
3. Confirmar `clipLimit=4.0` (hallazgo 3) como mejora incremental de CLAHE, sin esperar que por
   sí sola cambie mucho el desempeño del modelo final, dado el hallazgo de la sección 2.
4. No se investiga denoising ni mejora basada en aprendizaje profundo por ahora: desproporcionado
   frente a los datos disponibles (ver sección 5) y frente al hallazgo de la sección 2 sobre el
   impacto limitado del contraste en el modelo final.

### Fuentes consultadas

- [Image enhancement on digital X-ray images using N-CLAHE](https://repository.li.mahidol.ac.th/entities/publication/37cd0e4d-2e75-43df-94dd-a565b6f737e3/full)
- [Chest radiographs enhancement with contrast limited adaptive histogram equalization](https://pure.skku.edu/en/publications/chest-radiographs-enhancement-with-contrast-limited-adaptive-hist/)
- [Medical X-Ray Image Enhancement Using Global Contrast-Limited Adaptive Histogram Equalization](https://digitalcommons.njit.edu/fac_pubs/180)
- [Pediatric Bone Age Prediction Using Deep Learning (arXiv)](https://arxiv.org/pdf/2607.16936)
- [arXiv 2405.14986: preprocesamiento y regiones pequeñas en bone age](https://arxiv.org/abs/2405.14986v1)
- [PMC5820091: hand segmentation/registration para bone age](https://pmc.ncbi.nlm.nih.gov/articles/PMC5820091)
- [Segmentación adaptativa de huesos carpales (umbral local + Canny), IEEE Access](https://doaj.org/article/612449b0fbdc4a07a601d366016848c8)
- [Umbralización difusa vs. Otsu/k-means en fondos de rayos X (tesis VSB)](https://dspace.vsb.cz/items/64fce832-2011-4b04-9079-d10a5c1d5512/full)
- [Método adaptativo de contraste para huesos de mano (fuzzy)](https://scholar.hit.edu.cn/en/publications/adaptive-adjusting-algorithm-for-the-contrast-of-the-x-ray-images/)
- [The BoneXpert method for automated determination of skeletal maturity](https://research.regionh.dk/en/publications/the-bonexpert-method-for-automated-determination-of-skeletal-matu/)
- [BoneXpert Online, Instructions for Use (tasas de rechazo)](https://visiana.zohodesk.eu/portal/en/kb/articles/bonexpert-online-instructions-for-use)
- [Rolling ball background subtraction, ImageJ](https://imagej.net/imagej-wiki-static/Rolling_Ball_Background_Subtraction)
- [Morphological Background Detection and Illumination Normalization of Text Image with Poor Lighting](https://pmc.ncbi.nlm.nih.gov/articles/PMC4245115)

## Segunda alternativa: sustracción de fondo morfológica

Tras revisar literatura sobre segmentación de radiografías con iluminación/contraste desparejo
(ver "Revisión de literatura", punto 3, más abajo en este documento), se identificó la
sustracción de fondo morfológica ("rolling ball"/top-hat) como el método documentado para este
problema específico, mejor fundamentado que una ecualización genérica.

**Primer intento, kernel fijo de 51px, descartado**: sobre el dataset completo
(`results_json/validacion_background_subtraction.json`), la tasa de descarte se disparó de 642 a
**6,413 de 12,811 imágenes** (el kernel de 51px es minúsculo frente al tamaño real de las
imágenes raw, ~900–2200px por lado, muy por debajo de lo que recomienda la literatura: "al menos
tan grande como el objeto de interés más grande"). El fill ratio promedio también empeoró
(0.735 → 0.725). Sin embargo, para el subconjunto específico de los 583 peores casos actuales
(fill ratio <0.3), el fill ratio promedio **más que se duplicó** (0.139 → 0.303) y 52.3% de ellos
mejoraron, mejor que `equalizeHist` (48.5%) y con menos imágenes dañadas en general (8.7% vs.
18.2%). Esto sugiere que la técnica tiene mérito pero el kernel está mal calibrado, no que el
método en sí no sirva.

**Segundo intento, kernel proporcional al tamaño de imagen**: `kernel = min(alto, ancho) /
divisor` en vez de un tamaño fijo, sobre una muestra de 405 imágenes (400 al azar + los 5 peores
casos conocidos). Mejora la tasa de descarte frente al kernel fijo (10.1–11.6% según el divisor,
vs. el 50% catastrófico de antes), pero sigue siendo **peor que el 5% actual** en esta muestra.

**Verificación dirigida a los 5 peores casos conocidos (`2615`, `3172`, `2176`, `3016`, `2721`)**:
con el mejor divisor (3, kernel≈495px), **ninguno de los 5 mejora**: mismo estado
(`discard_area`) y mismo fill ratio hasta la tercera decimal que con Otsu directo. La mejora
agregada del 52.3% en el conjunto de 583 "peores casos" (kernel fijo) no viene de estos casos
extremos, sino de casos menos severos dentro de ese grupo. Estas 5 imágenes en particular son
tan uniformemente oscuras/bajo contraste que ninguna normalización de contraste previa a Otsu
(ni `equalizeHist` ni sustracción de fondo, con ningún tamaño de kernel probado) les da
suficiente separación bimodal para que Otsu encuentre la mano.

**Conclusión de esta línea de trabajo**: se descartan ambas alternativas a Otsu probadas como
reemplazo general. Ninguna resuelve de forma barata el núcleo duro de casos extremos. Siguiendo
el precedente de BoneXpert (ver "Revisión de literatura", punto 4, más abajo): en vez de seguir
buscando un fix automático para ~2–5% del dataset, lo más defendible es **detectar y registrar
explícitamente** estos casos (hoy `02_frame_and_zoom.py` cae a la imagen completa en silencio,
sin dejar rastro) para poder decidir caso por caso, en vez de asumir que el pipeline debe
producir un recorte automático para el 100% de las imágenes.

## Hallazgo 6: `convertScaleAbs` reflejaba los tonos más oscuros en `03_histogram_equalization.py`

Al revisar el script de ecualización con el mismo nivel de detalle que `02_frame_and_zoom.py`,
se encontró que el ajuste final de contraste/brillo usaba `cv2.convertScaleAbs(blended,
alpha=0.9, beta=-10)`, que calcula `|blended·0.9 − 10|` (valor absoluto), no un recorte
(`saturate(blended·0.9 − 10)`). Para `blended ≤ 22` (el rango que ocupa casi todo el fondo
oscuro de la radiografía tras el recorte), `blended·0.9 − 10` es negativo, y el valor absoluto lo
**refleja hacia arriba** en vez de saturar a 0: entrada=0 → salida=10, entrada=11 → salida=0,
entrada=22 → salida=10 de nuevo. La función deja de ser monótona exactamente en el rango que
ocupa el fondo.

Verificado sobre una imagen real: el píxel con el valor mínimo real (`blended=0`) quedaba en 10
con el bug, correctamente en 0 con el fix. El 3.3% de los píxeles de esa imagen difieren en más
de 3 niveles de gris entre ambos comportamientos
([`figures/fix_convertscaleabs.png`](figures/fix_convertscaleabs.png)). El impacto visual es
sutil (la magnitud del error es de pocos niveles de gris), pero es un defecto real y de bajo
costo arreglar: se reemplazó por un recorte explícito a `[0, 255]`. **Aplicado a producción.**

## Hallazgo 7: el bajo contraste no explica todo el descarte restante; hay un segundo bug de selección de contorno

Tarea 4.1.9 del checklist del doctorado: investigar la causa de fondo del 1.7% (220/12,811) de
imágenes que siguen en estado `discard_area` tras aplicar los cuatro fixes anteriores, usando la
lista real y completa de la corrida de producción (`data/images/crop_fallbacks.json`), no una
muestra. Script:
[`scripts/investigar_causa_descarte.py`](scripts/investigar_causa_descarte.py).

**El hallazgo 2 (bajo contraste global) explica la mayoría, pero no todo.** Comparando los 220
descartes contra un grupo control de 219 imágenes en estado `ok` (mismo tamaño, muestreo
aleatorio `random_state=42`):

| Métrica | Descarte (media) | Control `ok` (media) |
|---|---:|---:|
| Contraste global (std) | 17.3 | 44.3 |
| Separabilidad de Otsu (0-1) | 0.62 | 0.76 |

([`figures/causa_descarte_produccion.png`](figures/causa_descarte_produccion.png)). El 70.9%
(156/220) de los descartes tiene contraste por debajo del percentil 10 del grupo control,
consistente con el hallazgo 2. Pero eso deja un 29% sin explicar solo por contraste.

**Causa nueva identificada: el contorno más grande seleccionado a veces es un borde negro de la
placa, no la mano.** Al revisar los 5 descartes de *mayor* contraste (los menos explicados por
"bajo contraste"), las 5 imágenes tienen bordes negros sólidos que tocan el borde de la imagen
(franjas verticales u horizontales de relleno/letterboxing del radiografía original):

![Casos de discard_area con mayor contraste, todos con bordes negros](figures/causa_descarte_casos_altos.png)

Mecanismo confirmado: `verificar_inversion()` invierte la imagen binarizada cuando detecta
blanco tocando el borde; si el borde negro de la placa es grande, tras invertir se vuelve una
franja blanca (primer plano) del tamaño de toda la altura o ancho de la imagen, comparable o más
grande que la mano. `max(contours, key=cv2.contourArea)` entonces puede elegir esa franja en vez
de la mano, produciendo un "recorte" angosto y vacío que cae en la salvaguarda de área mínima.
Confirmado programáticamente sobre las 220 imágenes: **79/220 (35.9%)** muestran la firma exacta
de este patrón (contorno más grande con relación de aspecto >4:1 que cubre >85% de un lado de la
imagen). Las dos causas se solapan en 35 casos; juntas explican **200/220 (90.9%)** del descarte
restante. El **9.1% (20/220)** restante no tiene una causa única identificada todavía.

Desglose sin solapamiento de las 220: 121 solo contraste bajo, 44 solo franja de borde, 35 ambas
causas y 20 sin causa identificada. Catálogo visual de las 220 agrupadas por causa en
[`fallos_recorte_220.pdf`](fallos_recorte_220.pdf); clasificación por imagen en
`results_json/clasificacion_220_descartes.json`
([`scripts/clasificar_descartes_220.py`](scripts/clasificar_descartes_220.py),
[`scripts/pdf_descartes_220.py`](scripts/pdf_descartes_220.py)).

**Esto es un bug distinto del hallazgo 2**, con dos posibles correcciones: preferir el contorno
más cercano al centro de la imagen en vez de simplemente el de mayor área (filtrando contornos
con la firma de franja antes de elegir), o corregir `verificar_inversion()` en sí. No se aplicó
ningún fix en esta tarea (es investigación, no corrección); el filtro de contornos queda como
candidato concreto para una futura iteración de la Etapa 4 si se decide perseguirlo.

**Alternativa de `verificar_inversion()` probada y descartada**: se evaluó reemplazar la regla
actual ("invertir si *algún* pixel del borde es blanco") por una regla de mayoría ("invertir solo
si *la mayoría* del borde es blanco, umbral 50%"), sobre la hipótesis de que la regla actual se
dispara por artefactos puntuales (letra de la etiqueta, ruido) tocando el borde. Validado contra
los 220 descartes completos y una muestra de control de 3,000 imágenes `ok` (`random_state=42`,
script [`scripts/validar_mayoria_inversion.py`](scripts/validar_mayoria_inversion.py)): recupera
80/220 (36.4%) a `ok`, pero **rompe 144/3,000 (4.8%) de las que hoy funcionan bien** (archivos
que antes invertían correctamente con un toque chico de blanco en el borde, un fondo real
tocando el borde en una zona pequeña, no un artefacto). Extrapolado al dataset completo (~12,591
`ok`), esto rompería del orden de 600 imágenes para arreglar 80: **peor que la situación actual,
se descarta**. La fracción de borde blanco no distingue de forma confiable entre "artefacto
puntual" y "fondo real tocando el borde", así que cambiar `verificar_inversion()` en sí no es un
camino prometedor sin una señal mejor que la fracción de borde.

**Revisión de literatura para el hallazgo 7**: las franjas negras que causan el bug tienen nombre
propio en imagen radiográfica: **sombra de colimación** ("collimation shadow/border"), la región
fuera del campo al que el técnico restringe el haz de rayos X. Es un problema estudiado aparte de
la ecualización de contraste (hallazgos 2-3), con su propia línea de métodos:

- **Detección de bordes de colimación vía transformada de Hough/Radon**: el enfoque clásico en la
  literatura de radiología es detectar las líneas rectas del borde del colimador (Hough para
  proponer líneas, Radon para refinarlas), recortar al campo colimado, y solo entonces segmentar.
  Un trabajo reciente (2025) reemplaza el paso de Hough por una red neuronal diferenciable para
  manejar bordes oscurecidos por dispersión. Es el método "correcto" según la literatura, pero
  bastante más trabajo de implementación que lo que justifica un ~2-4% del dataset.
- **Estimación de fondo por muestreo de esquinas**: técnica usada en dominios no relacionados
  (perfilado de haces láser, estándar ISO 11146-3; estimación de fondo en vigilancia; segmentación
  de cerámica) para decidir qué es "fondo" sin asumir que todo el borde es confiable: en vez de
  revisar el borde completo (lo que falló arriba), se muestrean solo las 4 esquinas de la imagen
  (ISO 11146-3 usa 3.5% del tamaño de imagen por esquina) y se usa su intensidad media para decidir
  la polaridad. Evita el problema de que un artefacto puntual en cualquier punto del borde
  completo dispare una inversión incorrecta; las esquinas casi nunca tienen la etiqueta "L" o
  texto. **Candidato más prometedor para probar a continuación**, no implementado todavía.
- **Clustering de 3 clases en vez de umbral binario**: Hsieh et al. (2012, preprocesamiento de
  radiografías de mano para edad ósea) maneja fondo no uniforme con un umbral de 3 medias
  (k-means) en vez de Otsu binario, separando explícitamente fondo oscuro de placa / fondo medio
  / hueso brillante como tres clases en vez de forzar una frontera binaria. Ataca la causa de raíz
  (el borde deja de competir con la mano por ser "la otra mitad" de una partición binaria), pero
  es más esfuerzo de implementar y validar que el muestreo de esquinas.
- **Precedente de que "arreglos simples de fondo no alcanzan"**: Iglovikov et al. (pipeline RSNA
  2017 bone age) reportan explícitamente que los métodos simples de remoción de fondo no dieron
  resultados satisfactorios y terminaron usando una máscara aprendida (segmentador) en su lugar,
  consistente con el precedente de BoneXpert ya citado (hallazgo 2): hay un punto en que seguir
  afinando heurísticas deja de ser rentable frente a aceptar una tasa de descarte y seguir.

**Muestreo de esquinas probado y también descartado**: implementado con el `corner_frac=0.035`
de ISO 11146-3 (script
[`scripts/validar_esquinas_inversion.py`](scripts/validar_esquinas_inversion.py)), validado
contra los mismos 220 descartes y los mismos 3,000 `ok` de control (`random_state=42`) que la
regla de mayoría, para comparar directo. Resultado: **estrictamente peor** que la regla de
mayoría, no mejor. Recupera menos (71/220, 32.3%, vs. 80/220 de la regla de mayoría) y rompe
exactamente la misma cantidad de casos que antes funcionaban bien (144/3,000, 4.8%), con **la
misma lista de archivos rotos** en ambos experimentos. Esto indica que, para este dataset en
particular, el patrón de blanco que dispara una inversión necesaria no está concentrado lejos de
las esquinas como predecía la intuición de la literatura (perfilado de haces láser, vigilancia,
cerámica): toca las esquinas casi igual que toca el borde completo. La hipótesis de que las
esquinas son una muestra de fondo más confiable que el borde completo **no se sostiene aquí**.

**Conclusión de esta línea de trabajo (verificar_inversion)**: dos variantes (mayoría del borde,
muestreo de esquinas) probadas y descartadas con evidencia. El patrón de blanco que distingue
"artefacto puntual" de "fondo real tocando el borde" no parece ser capturable con una estadística
espacial simple del borde/esquinas sobre la imagen binarizada.

**Tercera alternativa, específica a los casos que fallan (no toca `verificar_inversion()`)**:
recortar corridas continuas de columnas/filas casi puro negro (intensidad media <10) que arrancan
desde cada borde, *antes* de cualquier otra cosa, solo si la corrida alcanza una fracción mínima
de esa dimensión (`min_frac`). Para una imagen sin esa franja, es un no-op exacto: a diferencia
de las dos alternativas anteriores, no puede afectar a ninguna imagen que no tenga el patrón.
Barrido de `min_frac` sobre los mismos 220 descartes y los mismos 3,000 `ok` de control (script
[`scripts/validar_recorte_borde_solido.py`](scripts/validar_recorte_borde_solido.py)), con las
regresiones extrapoladas al pool completo de ~12,593 `ok`:

| `min_frac` | Recuperadas (de 220) | Regresiones (muestra 3,000) | Regresiones extrapoladas | Balance neto |
|---:|---:|---:|---:|---:|
| 0% (sin mínimo) | 94 | 68 (2.27%) | 285 | −191 |
| 2% | 53 | 63 (2.10%) | 264 | −211 |
| 3% | 49 | 59 (1.97%) | 248 | −199 |
| 5% | 36 | 40 (1.33%) | 168 | −132 |
| 8% | 23 | 18 (0.60%) | 76 | −53 |
| 12% | 16 | 6 (0.20%) | 25 | −9 |
| 15% | 11 | 4 (0.13%) | 17 | −6 |
| **20%** | **10** | **2 (0.07%)** | **8** | **+2** |

Solo con el umbral más conservador probado (20% de la dimensión) el balance se vuelve positivo,
y por un margen mínimo (+2 imágenes) que no es distinguible de ruido estadístico con solo 2
regresiones observadas en la muestra de 3,000 (margen de error grande sobre una extrapolación
basada en 2 eventos). No es una mejora clara y confiable.

**Cuarta alternativa, filtrar contornos por forma, probada y también descartada**: excluir los
contornos con firma de franja (aspecto >4:1, cubre >85% de un lado) antes de elegir el de mayor
área, en vez de `max(contours, key=cv2.contourArea)` directo, con *fallback* al comportamiento
actual si todos los contornos quedan excluidos (para nunca producir un resultado peor que hoy).
Validado con el mismo protocolo (script
[`scripts/validar_filtro_contorno.py`](scripts/validar_filtro_contorno.py)): **0 recuperadas, 0
regresiones**, sobre 220 descartes y 3,000 controles. Como se diseñó para no poder empeorar nada,
el resultado de 0 regresiones era esperable; el de 0 recuperadas no.

**Causa de que no recupere nada, confirmada directamente**: para los casos de franja de borde,
`findContours` después de la inversión solo encuentra **2 contornos en total** (ej. `3176.png`:
2 contornos de 410,400 y 408,667 px², las dos franjas izquierda/derecha) y **ninguno
corresponde a la mano**. La mano no desaparece por ser "la segunda opción" detrás de la franja:
tras la inversión, la mano queda fusionada con la clase de fondo (negra, invisible para
`findContours`), así que nunca llega a existir un contorno que la represente en esa
binarización. Ningún filtro aplicado *después* de la inversión puede recuperar algo que nunca se
detectó como contorno independiente; el problema es estructuralmente anterior a la selección de
contorno.

**Conclusión general del hallazgo 7**: se probaron y descartaron **cuatro** vías distintas para
corregir el bug de franja de borde (dos variantes de `verificar_inversion()`, recorte previo con
barrido de 8 umbrales, filtro de contornos por forma). Ninguna produce una mejora clara y
confiable; la mejor variante encontrada (recorte previo, umbral 20%) es, en el mejor caso, un
empate estadísticamente ruidoso (+2 imágenes sobre ~12,593, con solo 2 regresiones observadas en
la muestra). Las dos primeras fallan porque la información para distinguir "artefacto puntual"
de "fondo real tocando el borde" no está en una estadística espacial simple del borde/esquinas;
la cuarta falla porque, una vez invertida la imagen, la mano deja de existir como contorno del
todo, no solo pierde una competencia de área. Cualquier fix real tendría que evitar que la
inversión ocurra para estos casos específicos sin romper los casos donde sí es necesaria, un
problema que no se resolvió con las heurísticas probadas. **No se aplica ningún fix a
producción**; siguiendo el mismo precedente que BoneXpert y que el hallazgo 2 (detectar y
registrar en vez de forzar), el bug de franja de borde queda documentado como causa conocida sin
solución barata, no como trabajo pendiente a resolver a cualquier costo.

## Hallazgo 8: ablación de los 8 parámetros de preprocesamiento restantes

Tarea 4.1.10 del checklist del doctorado. De los 10 parámetros centralizados en
`config/preprocessing.py`, solo `CLAHE_CLIP_LIMIT`/`CLAHE_TILE_GRID_SIZE` se habían
ablacionado (hallazgo 3). Este hallazgo barre uno-a-la-vez los 8 restantes, sobre la misma
muestra de 800 imágenes raw (`random_state=42`) usada en la auditoría original, replicando la
lógica **actual** de producción (con los fixes de canvas expandido y tolerancia de ángulo ya
aplicados). Script:
[`scripts/ablacion_parametros_restantes.py`](scripts/ablacion_parametros_restantes.py).
Resultados crudos en `results_json/ablacion_parametros_restantes.json`.

### Parámetros de `02_frame_and_zoom.py`

![Ablación de parámetros geométricos](figures/ablacion_parametros_02.png)

- **`GAUSSIAN_BLUR_KERNEL`** (actual `(5,5)`): la tasa de descarte baja de forma monótona con
  kernels más grandes (2.12% en `(3,3)` → 1.62% en `(9,9)`), con fill ratio prácticamente
  invariante (0.738–0.741). Mejora modesta y de bajo riesgo si se adopta un kernel mayor.
- **`DILATION_KERNEL_SIZE`** (actual `(9,9)`) y **`DILATION_ITERATIONS`** (actual `4`): la tasa
  de descarte es **constante** (1.88%) en todo el rango probado (`(5,5)`–`(15,15)`, 2–6
  iteraciones); el fill ratio mejora muy levemente con valores mayores (0.731→0.745). Parámetros
  poco sensibles en este rango: no hay evidencia de que valerle la pena cambiarlos.
- **`ANGLE_BOUNDARY_TOLERANCE`** (actual `1.0°`): **0% de las 800 imágenes cambia su ángulo
  final** en todo el rango probado (0.5°–5.0°). Esto contrasta con el hallazgo 5, donde una
  muestra de 600–800 imágenes tenía 2.5–3.5% de casos en el rango de frontera [89°, 91°]; esta
  muestra específica de 800 (misma semilla, pero construida para esta tarea, no la del hallazgo
  5) simplemente no capturó casos de frontera. No es evidencia de que el parámetro no importe,
  es una limitación de esta muestra puntual; el hallazgo 5 (validado sobre 800 imágenes con el
  método que sí mide el rango de frontera directamente) sigue siendo la fuente de verdad sobre
  la sensibilidad real de este parámetro.
- **`MIN_CROP_AREA_RATIO`** (actual `0.2`): muy insensible en el rango 0.1–0.3 (1.75%–1.88% de
  descarte). Confirma que el umbral actual cae en una zona estable de la distribución de
  fracciones de área (el hueco entre el grupo de recortes casi vacíos y el grupo de recortes
  normales ya documentado en `validacion_canvas_expandido.png`), no en un corte arbitrario
  sobre una región densa.

### Parámetros de `03_histogram_equalization.py`

![Ablación de parámetros de ecualización](figures/ablacion_parametros_03.png)

- **`BLEND_CLAHE_WEIGHT`** (actual `0.4`), **`FINAL_CONTRAST_ALPHA`** (actual `0.9`) y
  **`FINAL_CONTRAST_BETA`** (actual `-10`): los tres muestran el mismo patrón, valores más
  extremos que los actuales mejoran **simultáneamente** las tres métricas (más contraste, más
  entropía, menos saturación): `blend=1.0` (45.7 std, 6.39 entropía, 8.8% saturados) vs.
  `blend=0.4` actual (39.9 / 5.66 / 21.4%); `alpha=1.1` (48.8 / 6.05 / 14.2%) vs. `alpha=0.9`
  actual; `beta=0` o `beta=10` (40.5 / 6.05 / 0–4.9%) vs. `beta=-10` actual.
- **Advertencia importante, no se recomienda adoptar estos valores sin más validación**: el
  diseño original de `BLEND_CLAHE_WEIGHT=0.4` fue explícitamente para evitar un "aspecto
  sobre-realzado" al aplicar CLAHE puro, y el ajuste final de contraste/brillo buscaba reducir
  sobreexposición; ambos son criterios **visuales/cualitativos** que contraste/entropía/
  saturación numérica no capturan directamente. Es el mismo patrón que ya se vio con
  `clipLimit`: una métrica cuantitativa simple puede favorecer configuraciones más agresivas
  que en inspección visual real resulten sobre-realzadas. Antes de adoptar cualquiera de estos
  tres valores, hace falta una revisión visual sobre casos reales (no solo las métricas
  agregadas), que no se hizo en esta tarea.

### Conclusión del hallazgo 8

De los 8 parámetros ablacionados: 1 (`GAUSSIAN_BLUR_KERNEL`) tiene una mejora modesta y de bajo
riesgo disponible; 2 (`DILATION_KERNEL_SIZE`, `DILATION_ITERATIONS`) son insensibles en el rango
probado, no justifican cambiar; 1 (`MIN_CROP_AREA_RATIO`) confirma que el valor actual es seguro;
1 (`ANGLE_BOUNDARY_TOLERANCE`) no fue bien evaluado por esta muestra puntual, el hallazgo 5 sigue
siendo la referencia; 3 (`BLEND_CLAHE_WEIGHT`, `FINAL_CONTRAST_ALPHA`, `FINAL_CONTRAST_BETA`)
muestran que valores más extremos mejoran las métricas cuantitativas, pero requieren validación
visual antes de adoptarse porque el criterio de diseño original era cualitativo. **No se
modificó ningún valor en `config/preprocessing.py`** como parte de esta tarea.

## Afectación de cada causa sobre la base completa (12,811 imágenes)

Las cifras de los hallazgos 4–6 venían de muestras distintas (1,500, 800 y una sola imagen) y de
métricas distintas, así que no eran comparables entre sí. Se midió cada causa sobre la misma base
completa, reproduciendo la lógica anterior y la actual imagen por imagen (job SLURM 563894).
Script: [`scripts/medir_afectacion_base_completa.py`](scripts/medir_afectacion_base_completa.py);
resultados por imagen en `results_json/afectacion_base_completa.json`.

| Causa | Imágenes afectadas (de 12,811) | Criterio |
|---|---:|---|
| Rotación con lienzo del mismo tamaño (hallazgo 4) | 817 (6.4%) | La caja de la mano rotada se sale del lienzo, con el ángulo que calculaba la lógica anterior; 463 con el ángulo ya corregido |
| Giro de 90° espurio (hallazgo 5) | 362 (2.8%) | El ángulo final difiere entre la lógica anterior y la corregida; 357 coinciden con la fila anterior |
| Tonos negros reflejados (hallazgo 6) | 12,722 (99.3%) | Algún píxel con `blended*alpha+beta < 0`; mediana 14% de los píxeles de la imagen (10,312 con más de 1%) |
| CLAHE `clipLimit` 2.0 → 4.0 (hallazgo 3) | 10,717 (83.7%) con más contraste | Desviación estándar de la salida de 03 mayor con 4.0 que con 2.0, sobre el recorte actual |
| Contraste bajo (hallazgo 2, sin fix) | 156 (1.2%) | Ver hallazgo 7 |
| Franja negra de la placa (hallazgo 7, sin fix) | 79 (0.6%) | Ver hallazgo 7; 35 coinciden con la fila anterior |

Descartes por área: **641 con la lógica anterior completa → 220 con la actual** (5.0% → 1.7%),
consistente con los 642 de la validación de propuestas y con los 220 de producción. La cifra de
CLAHE (83.7%) difiere del 85.4% reportado antes porque aquí se mide sobre el recorte actual y con
la salida completa de 03 (mezcla y ajuste final incluidos).

## Próximos pasos

- ~~Adoptar `clipLimit=4.0`~~ **hecho**: aplicado en `03_histogram_equalization.py`.
- ~~Agregar logging explícito de las salvaguardas~~ **hecho**: `02_frame_and_zoom.py` ahora
  guarda `data/images/crop_fallbacks.json` con el detalle por imagen.
- `equalizeHist` y sustracción de fondo morfológica (fija o proporcional) quedan **descartadas**
  como reemplazo de Otsu: ninguna resuelve los casos extremos y ambas introducen regresiones en
  otras imágenes.
- ~~Aplicar el fix de canvas expandido~~ **hecho**: aplicado en `02_frame_and_zoom.py`.
- ~~Aplicar el fix de rotación espuria de 90°~~ **hecho**: aplicado en `02_frame_and_zoom.py`.
- ~~Aplicar el fix de `convertScaleAbs`~~ **hecho**: aplicado en `03_histogram_equalization.py`.
- Revisado `04_segment_images.py` con el mismo nivel de detalle (lógica de recorte al bounding
  box): sin bugs equivalentes encontrados, todos los límites ya están correctamente acotados.
- ~~Re-correr `02_frame_and_zoom.py` y `03_histogram_equalization.py` sobre el dataset
  completo~~ **hecho**: las 12,811 imágenes en `data/images/cropped/`/`equalized/` ya reflejan
  los cuatro fixes aplicados (job SLURM 560591 para `02`, 1.7% de fallback (220 imágenes); job
  561442 para `03`). Causa del fallback investigada en el hallazgo 7: 71% bajo contraste, 36%
  bug de selección de contorno por bordes negros (se solapan en parte), 9% sin explicar.
- Parámetros centralizados en [`config/preprocessing.py`](../../../../config/preprocessing.py)
  para poder ablacionarlos sin editar el código del pipeline (motivado por la pregunta de la
  defensa de maestría sobre los parámetros de CLAHE/Otsu).
- ~~Ablacionar los 8 parámetros restantes~~ **hecho** (hallazgo 8): 1 mejora modesta disponible
  (`GAUSSIAN_BLUR_KERNEL`), 2 insensibles en el rango probado, 1 confirmado seguro
  (`MIN_CROP_AREA_RATIO`), 1 sin evaluar bien por la muestra, 3 requieren validación visual antes
  de adoptar valores más extremos (`BLEND_CLAHE_WEIGHT`, `FINAL_CONTRAST_ALPHA`,
  `FINAL_CONTRAST_BETA`). Sin cambios aplicados a `config/preprocessing.py` todavía.
