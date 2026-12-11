# Referencias: glosario por técnica/metodología

> Todas las referencias bibliográficas citadas en `Tesis.pdf` (maestría), `Protocolo.pdf`
> (doctorado) y el artículo JCR publicado de la maestría (*A Multi-Segment Fusion Architecture
> for Bone Age Estimation*, revista *Technologies*, MDPI), los tres documentos que el usuario
> compartió en la conversación. Cada entrada tiene cita completa, un resumen breve de qué
> propone/aporta, y etiquetas de tema para buscar por técnica (`Ctrl+F` o `grep` por `#tag` o por
> apellido del autor). No son resúmenes de haber leído el artículo original completo: son los
> resúmenes que los propios documentos citantes (tesis/protocolo/artículo) dan de cada
> referencia, verificados contra el texto que cita, no contra la fuente original.

**Cómo leer los IDs** (`T1`, `T2`... `P1`, `P2`... `A1`, `A2`...): la letra indica de qué
documento viene la cita, y el número es el número de referencia que tiene en la bibliografía de
ese documento.

- **`T` = `Tesis.pdf`** (maestría). `T3` es la referencia [3] de la tesis (Halabi et al., el
  dataset RSNA), `T9` es la [9] (Liu et al., Mask R-CNN), etc.
- **`P` = `Protocolo.pdf`** (doctorado). `P3` es la referencia [3] del protocolo (Martín Pérez et
  al., validación de TW3), `P7` es la [7] (autorreferencia a la propia tesis), etc.
- **`A` = artículo publicado** (*Technologies*, MDPI). `A4` es la referencia [4] del artículo
  (Halabi et al., RSNA), `A16` es la [16] (autorreferencia al propio trabajo, presentado antes
  como ponencia en el congreso CNIB25), etc.

Cuando la misma fuente aparece citada en más de un documento (pasa 9 veces, sobre todo entre la
tesis y el artículo, ya que ambos describen el mismo sistema), se marca con todos los IDs juntos
(ej. `T3 / A4`) y el contenido completo vive solo bajo el ID más antiguo (`T`, si existe), con
los demás apuntando ahí.

## Índice por tema

| Tema | Referencias |
|---|---|
| TW3 / Greulich-Pyle (métodos clínicos de edad ósea) | [T2](#t2), [T5](#t5--a7), [P3](#p3--a18), [P6](#p6), [A1](#a1), [A2](#a2) |
| Dataset RSNA / benchmarks | [T3](#t3--a4) |
| Segmentación de mano / extracción de ROIs | [T5](#t5--a7), [T7](#t7--a8), [T9](#t9--p2--a10), [P4](#p4) |
| Preprocesamiento (contraste, ruido, normalización) | [T6](#t6--a5), [T7](#t7--a8) |
| Control de calidad / rechazo de imágenes (BoneXpert) | [D1](#d1), [D2](#d2), [D3](#d3) |
| Arquitecturas CNN, comparativas/backbones ya en uso | [T6](#t6--a5), [T8](#t8--a9), [T9](#t9--p2--a10), [T12](#t12) |
| Arquitecturas CNN, papers originales (no citados en tesis/protocolo) | [A11](#a11), [A12](#a12), [A13](#a13), [A14](#a14) |
| Sesgo / generalización / validación externa | [T4](#t4--a15), [A19](#a19) |
| Validación clínica / en población específica | [P3](#p3--a18), [P6](#p6) |
| Survey / estado del arte | [P5](#p5), [A20](#a20) |
| Marco teórico general (edad ósea, pediatría) | [T1](#t1), [P1](#p1) |
| Guías clínicas oficiales (CENETEC) | [A17](#a17) |
| Otras aplicaciones de CNN en radiografías (fracturas, talla) | [A21](#a21), [A22](#a22) |
| Trabajo previo propio (autorreferencia) | [P7](#p7), [A16](#a16) |
| **Por revisar**: fusión multimodal (tarea 1.3) | [R1](#r1), [R2](#r2), [R3](#r3), [R4](#r4), [R5](#r5) |
| **Por revisar**: poblaciones no occidentales (tarea 1.5) | [R6](#r6), [R7](#r7), [R8](#r8), [R9](#r9) |
| **Por revisar**: estadística no paramétrica (tarea 1.4) | [R10](#r10) |

---

## Referencias citadas en `Tesis.pdf` (maestría)

### T1
Gilsanz V., Ratib O. (2005). *Hand Bone Age: A Digital Atlas of Skeletal Maturity*. Springer
Science & Business Media.

Resumen: atlas de referencia de madurez ósea de mano (plantillas Greulich-Pyle). Es la base
conceptual de qué es "edad ósea", no un método computacional.

`#marco-teorico` `#atlas` `#edad-osea` `#greulich-pyle`

### T2
Aja-Fernández S., De Luis-García R., Martín-Fernández M.Á., Alberola-López C. (2004). "A
computational TW3 classifier for skeletal maturity assessment. A Computing with Words
approach." *Journal of Biomedical Informatics* 37(2), 99-107.
https://doi.org/10.1016/j.jbi.2004.01.002

Resumen: propone un clasificador computacional para TW3 usando lógica difusa ("computación con
palabras") para automatizar la asignación de etapas de madurez ósea a partir de las
descripciones en lenguaje natural del método original.

`#TW3` `#clasificador` `#logica-difusa`

### T3 / A4
Halabi S.S., Prevedello L.M., Kalpathy-Cramer J., et al. (2019). "The RSNA Pediatric Bone Age
Machine Learning Challenge." *Radiology* 290(2), 498-503.
https://doi.org/10.1148/radiol.2018180736

Resumen: define el reto RSNA Pediatric Bone Age Challenge (2017) y publica el dataset usado en
todo este proyecto (14,236 radiografías etiquetadas por Greulich-Pyle; 12,611 entrenamiento /
1,425 validación / 200 prueba). Mejor desempeño del reto: MAD = 4.2 meses, con arquitecturas
tipo InceptionV3/ResNet50, género como entrada, aumentación de datos y ensamblado de modelos.
También citada en el artículo publicado (ref. [4]), en la revisión de literatura introductoria.

`#dataset` `#RSNA` `#benchmark` `#challenge`

### T4 / A15
Beheshtian E., Putman K., Santomartino S.M., Parekh V.S., Yi P.H. (2023). "Generalizability and
Bias in a Deep Learning Pediatric Bone Age Prediction Model Using Hand Radiographs." *Radiology*
306(2). https://doi.org/10.1148/radiol.220505

Resumen: evalúa el modelo ganador "16Bit" del reto RSNA sobre un conjunto de prueba externo y
encuentra errores clínicamente significativos en 16% de las radiografías, con sesgo de género
(mayor MAD en niñas) y variación de desempeño según madurez sexual y edad cronológica. Evidencia
directa de por qué la validación externa/poblacional (objetivo F del doctorado) no es opcional.
También citada en el artículo publicado (ref. [15]).

`#sesgo` `#generalizacion` `#validacion-externa` `#genero`

### T5 / A7
Son S.J., Song Y., Kim N., Do Y., Kwak N., Lee M.S., Lee B. (2019). "TW3-Based Fully Automated
bone age assessment System using deep neural networks." *IEEE Access* 7, 33346-33358.
https://doi.org/10.1109/access.2019.2903131

Resumen: sistema de 3 etapas: (1) extracción de bROIs (muñeca, pulgar, medio, meñique) mediante
rotación de alineación vertical de la muñeca, (2) Faster R-CNN para proponer y recortar las 13
ROIs reales dentro de cada bROI, (3) VGGNet-BA puntúa la madurez de cada ROI y la suma se
traduce en edad vía matriz de correlación. Precisión 97.6% dentro de 1 año. Es la referencia
metodológica más cercana al enfoque de 4 segmentos (meñique/medio/pulgar/muñeca) de este
proyecto: aquí se agrupan las 13 ROIs en 4 regiones en vez de 4 bROIs intermedios. También
citada en el artículo publicado (ref. [7]).

`#TW3` `#segmentacion` `#Faster-RCNN` `#VGGNet` `#bROI`

### T6 / A5
Chen X., Li J., Zhang Y., Lu Y., Liu S. (2019). "Automatic feature extraction in X-ray image
based on deep learning approach for determination of bone age." *Future Generation Computer
Systems* 110, 795-801. https://doi.org/10.1016/j.future.2019.10.032

Resumen: compara SVM con fusión de características multidimensionales contra una CNN profunda;
el preprocesamiento incluye normalización, reducción de ruido y ajuste de contraste para
homogeneizar la distribución de grises entre radiografías. La CNN profunda supera al enfoque
SVM tradicional. También citada en el artículo publicado (ref. [5]).

`#preprocesamiento` `#SVM` `#comparacion-arquitecturas`

### T7 / A8
Li S., Liu B., Li S. et al. (2022). "A deep learning-based computer-aided diagnosis method of
X-ray images for bone age assessment." *Complex Intelligent Systems* 8, 1929-1939.
https://doi.org/10.1007/s40747-021-00376-z

Resumen: localización de la mano con aprendizaje no supervisado (segmentación por agrupamiento
de características diferenciables), preprocesamiento con eliminación de fondo + recorte por
conectividad + ecualización de histograma, y predicción con MobileNetV3 + MLP con el género
embebido como vector adicional. MAE = 6.2 meses sobre RSNA. También citada en el artículo
publicado (ref. [8]).

`#segmentacion-no-supervisada` `#MobileNetV3` `#preprocesamiento` `#ecualizacion`

### T8 / A9
He J., Jiang D. (2021). "Fully Automatic Model Based on SE-ResNet for Bone Age Assessment."
*IEEE Access* 9, 62460-62466. doi: 10.1109/ACCESS.2021.3074713

Resumen: SE-ResNet (módulo de compresión y excitación) que recorta áreas no informativas de la
radiografía antes de extraer características, con una función de pérdida que incorpora un
término de peso gaussiano para el desbalance de la distribución de edades. Mejora relativa de
5.96 meses en MAE respecto a kNN/SVM, y supera a U-Net/VGG como arquitectura base. También
citada en el artículo publicado (ref. [9]).

`#SE-ResNet` `#atencion-de-canal` `#balance-de-clases` `#loss-ponderada`

### T9 / P2 / A10
Liu Z., Hu Z., Wu T., Ye G., Tang Y., Zeng Z., Ouyang Z., Li Y. (2023). "Bone age recognition
based on mask R-CNN using Xception regression model." *Frontiers in Physiology* 14.
https://doi.org/10.3389/fphys.2023.1062034

Resumen: usa Mask R-CNN para segmentación de regiones óseas y un modelo de regresión Xception
para estimar la edad. MAE reportado entre 5.44 y 8.18 meses según configuración. **La única
referencia citada en los tres documentos** (tabla comparativa de la tesis, marco teórico del
protocolo, y referencia [10] del artículo publicado).

`#Mask-RCNN` `#Xception` `#segmentacion`

### T10 / A3
Lee H., Tajmir S., Lee J., Zissen M., Yeshiwas B.A., Alkasab T.K., Choy G., Do S. (2017). "Fully
Automated Deep learning system for bone age assessment." *Journal of Digital Imaging* 30(4),
427-441. https://doi.org/10.1007/s10278-017-9955-8

Resumen: uno de los sistemas pioneros completamente automatizados (de extremo a extremo) de
estimación de edad ósea con deep learning. También citada en el artículo publicado (ref. [3]).

`#end-to-end` `#pionero`

### T11
Spampinato C., Palazzo S., Giordano D., Aldinucci M., Leonardi R. (2016). "Deep learning for
automated skeletal bone age assessment in X-ray images." *Medical Image Analysis* 36, 41-51.
https://doi.org/10.1016/j.media.2016.10.010

Resumen: trabajo temprano aplicando deep learning directamente sobre radiografías completas para
BAA, sin ingeniería de características manual previa.

`#pionero` `#medical-image-analysis`

### T12
Hamal S., Mishra B.K., Baldock R., Sayers W., Adhikari T.N., Gibson R.M. (2024). "A comparative
analysis of machine learning algorithms for detecting COVID-19 using lung X-ray images."
*Decision Analytics Journal* 11, 100460. https://doi.org/10.1016/j.dajour.2024.100460

Resumen: **no es sobre edad ósea.** Comparación de arquitecturas (VGG, InceptionV3, DenseNet,
ResNet, entre otras) para clasificar COVID-19 en radiografías de tórax. Citado en la tesis
únicamente como fuente de las descripciones de fortalezas/debilidades de VGG16, InceptionV3 y
DenseNet en el marco teórico (sección de arquitecturas), no por el dominio clínico.

`#arquitecturas-CNN` `#comparativa` `#fuera-de-dominio`

---

## Referencias citadas en `Protocolo.pdf` (doctorado)

### P1
Cavallo F., Mohn A., Chiarelli F., Giannini C. (2021). "Evaluation of bone age in children: A
mini-review." *Frontiers in Pediatrics* 9. doi: 10.3389/fped.2021.580314

Resumen: revisión breve de por qué y cómo se evalúa la edad ósea en pediatría (crecimiento,
trastornos endocrinos, pubertad precoz/retrasada). Fundamenta la introducción del protocolo
doctoral.

`#marco-teorico` `#pediatria` `#mini-review`

### P2
Ver [T9 / P2 / A10](#t9--p2--a10) arriba: la misma referencia citada en los tres documentos
(Liu et al. 2023, Mask R-CNN + Xception).

### P3 / A18
Martín Pérez S.E. et al. (2025). "The validation of the Tanner-Whitehouse 3 method for
radiological bone assessments in a pediatric population from the Canary Islands." *Osteology*
5(1). doi: 10.3390/osteology5010006

Resumen: validación clínica del método TW3 en una población pediátrica geográficamente
específica (Islas Canarias). **Precedente metodológico directo** para el objetivo F del
doctorado (validación en población mexicana): mismo tipo de pregunta (¿TW3 generaliza a esta
población?), aplicado a otra población distinta de la original. También citada en el artículo
publicado (ref. [18]).

`#TW3` `#validacion-poblacional` `#precedente-metodologico`

### P4
Li Z. et al. (2023). "Bone age assessment based on deep neural networks with annotation-free
cascaded critical bone region extraction." *Frontiers in Artificial Intelligence* 6.
doi: 10.3389/frai.2023.BBACEFD

Resumen: extracción en cascada de regiones óseas críticas **sin necesidad de anotación manual**
(annotation-free). Alternativa potencial a la extracción manual de ROIs usada en este proyecto
(200 imágenes etiquetadas a mano con LabelMe para entrenar la U-Net de segmentación);
relevante si se busca reducir la dependencia de anotación manual en la ampliación del dataset
mexicano (objetivo F).

`#segmentacion` `#annotation-free` `#ROI`

### P5
Nadeem M.W. et al. (2020). "Bone age assessment empowered with deep learning: A survey, open
research challenges and future directions." *Diagnostics* 10(10). doi: 10.3390/diagnostics10100781

Resumen: survey del estado del arte de BAA con deep learning, con mapeo de desafíos abiertos y
direcciones futuras. Punto de partida natural para ampliar la revisión de literatura del
doctorado (Requirement 1 de `requirements.md`) más allá de lo ya cubierto en la tesis.

`#survey` `#estado-del-arte` `#desafios-abiertos`

### P6
Shin N.-Y. et al. (2020). "Evaluation of the clinical efficacy of a TW3-based fully automated
bone age assessment system using deep neural networks." *Imaging Science in Dentistry* 50(3).
doi: 10.5624/isd.2020.50.3.237

Resumen: evaluación de la **eficacia clínica** (no solo métricas offline) de un sistema TW3
automatizado. Aporta un precedente de cómo medir utilidad clínica real, relevante para los
objetivos F/G del doctorado (comparación contra evaluación de especialistas).

`#TW3` `#validacion-clinica` `#eficacia`

### P7
Lozano López M.Á. (2025). *Propuesta de un sistema automatizado para la estimación de la edad a
partir de radiografías de mano*. Tesis de maestría no publicada, Universidad de Guadalajara.

Resumen: autorreferencia. Es el propio `Tesis.pdf` de este proyecto: el sistema previo que el
doctorado analiza, corrige y extiende (ver `docs/planning/doctorado/README.md`, sección
"Contexto en una página").

`#autorreferencia` `#tesis-maestria` `#sistema-previo`

---

## Referencias citadas en el artículo publicado (*Technologies*, MDPI)

El artículo (*A Multi-Segment Fusion Architecture for Bone Age Estimation: Comparative Backbone
Analysis and External Validation in a Single-Center Mexican Clinical Cohort*, *Technologies* 14,
520, 2026, doi: 10.3390/technologies14090520; PDF en
[`docs/publicaciones/`](../../publicaciones/2026_Lozano-Lopez_Technologies_14_520.pdf)) cita 22 referencias.
9 de ellas ya aparecen arriba (misma fuente citada también en la tesis o el protocolo, marcadas
con ID combinado); esta sección solo detalla las 13 que son nuevas.

### A1
Greulich W.W., Pyle S.I. (1959). *Radiographic Atlas of Skeletal Development of the Hand and
Wrist*, 2nd ed. Stanford University Press.

Resumen: el atlas original del método Greulich-Pyle (GP), el otro método clínico clásico junto
con TW3 para estimar edad ósea por comparación visual contra radiografías de referencia. Distinto
del atlas citado en la tesis (`T1`, Gilsanz & Ratib 2005, una versión posterior/digital).

`#marco-teorico` `#atlas` `#greulich-pyle`

### A2
Tanner J.M., Healy M.J.R., Cameron N., Goldstein H. (2001). *Assessment of Skeletal Maturity and
Prediction of Adult Height (TW3 Method)*. Saunders.

Resumen: el libro original del método TW3 que todo el proyecto usa como referencia (agrupación
de 13 ROIs en los 4 segmentos anatómicos). Es la fuente primaria del método, distinta de `T2`
(un clasificador computacional *para* TW3, no el método en sí).

`#TW3` `#marco-teorico` `#fuente-primaria`

### A3
Ver [T10 / A3](#t10--a3) arriba (Lee et al. 2017, sistema pionero end-to-end).

### A4
Ver [T3 / A4](#t3--a4) arriba (Halabi et al. 2019, reto RSNA).

### A5
Ver [T6 / A5](#t6--a5) arriba (Chen et al. 2019, SVM vs. CNN).

### A6
Ren X., Li T., Yang X., Wang S., Ahmad S., Xiang L., Stone S.R., Li L., Zhan Y., Shen D., et al.
(2019). "Regression convolutional neural network for automated pediatric bone age assessment
from hand radiograph." *IEEE Journal of Biomedical and Health Informatics* 23, 2030-2038.

Resumen: combina Faster R-CNN para detectar la región de la mano con un modelo de regresión
basado en InceptionV3. MAE de 5.2-5.3 meses, evidencia citada en el artículo de que las
estrategias de localización de región mejoran el desempeño frente a usar la mano completa.

`#Faster-RCNN` `#InceptionV3` `#deteccion-de-region`

### A7
Ver [T5 / A7](#t5--a7) arriba (Son et al. 2019, sistema TW3 de 3 etapas).

### A8
Ver [T7 / A8](#t7--a8) arriba (Li et al. 2022, MobileNetV3 + MLP).

### A9
Ver [T8 / A9](#t8--a9) arriba (He & Jiang 2021, SE-ResNet).

### A10
Ver [T9 / P2 / A10](#t9--p2--a10) arriba (Liu et al. 2023, Mask R-CNN + Xception).

### A11
He K., Zhang X., Ren S., Sun J. (2015). "Deep residual learning for image recognition." arXiv
preprint arXiv:1512.03385.

Resumen: el paper original de ResNet (conexiones residuales/shortcut). Citado en el artículo
para describir la arquitectura ResNet50 usada como uno de los 4 backbones comparados
(F-ResNet50), no citado en la tesis (que solo describe ResNet con sus propias palabras, sin citar
la fuente original) ni en el protocolo.

`#ResNet` `#arquitectura-original` `#conexiones-residuales`

### A12
Simonyan K., Zisserman A. (2014). "Very deep convolutional networks for large-scale image
recognition." arXiv preprint arXiv:1409.1556.

Resumen: el paper original de VGG. Citado para describir VGG16, el backbone que colapsa
(regresión a la media) en el proyecto al entrenarse desde cero sin BatchNorm ni conexiones
residuales/densas (ver `docs/results/doctorado/experimentos_adicionales/analisis.md`, comentario
#14).

`#VGG` `#arquitectura-original`

### A13
Szegedy C., Vanhoucke V., Ioffe S., Shlens J., Wojna Z. (2015). "Rethinking the inception
architecture for computer vision." arXiv preprint arXiv:1512.00567.

Resumen: el paper original de Inception/InceptionV3. Citado para describir el backbone
F-InceptionV3, el que empata estadísticamente con F-DenseNet121 como mejor arquitectura en la
validación externa mexicana.

`#InceptionV3` `#arquitectura-original`

### A14
Huang G., Liu Z., van der Maaten L., Weinberger K.Q. (2016). "Densely connected convolutional
networks." arXiv preprint arXiv:1608.06993.

Resumen: el paper original de DenseNet (conexiones densas entre capas). Citado para describir
DenseNet121, el backbone principal elegido (F-DenseNet121) por su conectividad densa, adecuada
para preservar texturas finas relevantes a la madurez ósea.

`#DenseNet` `#arquitectura-original` `#conexiones-densas`

### A15
Ver [T4 / A15](#t4--a15) arriba (Beheshtian et al. 2023, sesgo y generalización).

### A16
Lozano-Lopez M.A., Espinoza-Valdez A., Román-Rojas D. (2026). "End-to-end pipeline for
preprocessing, segmentation, and bone age estimation from hand radiographs using deep learning."
En *XLVIII Mexican Conference on Biomedical Engineering (CNIB 2025)*, IFMBE Proceedings vol. 137.
Springer.

Resumen: **autorreferencia**, el trabajo de conferencia previo de los mismos autores (aceptado en
el congreso CNIB25 como presentación oral, ver la "Producción Académica" de `Tesis.pdf`), citado
en el artículo como la referencia metodológica primaria del propio sistema.

`#autorreferencia` `#produccion-propia` `#CNIB25`

### A17
*Guía de Práctica Clínica: Diagnóstico y Tratamiento de Talla Baja en Niños y Adolescentes*.
CENETEC. https://www.imss.gob.mx/sites/all/statics/guiasclinicas/510GRR.pdf

Resumen: guía clínica oficial mexicana (Centro Nacional de Excelencia Tecnológica en Salud) sobre
diagnóstico de talla baja, que recomienda los métodos manuales (SHS para neonatos, TW3/Atlas para
el resto) como práctica clínica vigente en México. Fundamenta la justificación del artículo sobre
por qué México carece de sistemas automatizados validados localmente.

`#guia-clinica` `#CENETEC` `#mexico` `#practica-vigente`

### A18
Ver [P3 / A18](#p3--a18) arriba (Martín Pérez et al. 2025, validación de TW3 en Islas Canarias).

### A19
Santomartino S.M., Putman K., Beheshtian E., Parekh V.S., Yi P.H. (2024). "Evaluating the
robustness of a deep learning bone age algorithm to clinical image variation using computational
stress testing." *Radiology: Artificial Intelligence* 6, e230240.

Resumen: evalúa la robustez de un algoritmo de edad ósea ante variaciones controladas de la
imagen clínica (stress testing computacional), en vez de solo medir desempeño en datos limpios.
Línea de evidencia relacionada con `T4`/`A15` (mismo grupo de autores, Yi et al.), sobre los
límites de la validación interna estándar.

`#robustez` `#stress-testing` `#validacion-clinica`

### A20
Priyanka M., Manohar N., Suresha R., Dayananda R., Nair S.S.K., Sheela T. (2026). "X-ray images
for automated bone age estimation: Historical, modern, and prospective patterns." *IEEE Access*
14, 23367-23394.

Resumen: survey reciente (2026) del estado del arte de estimación de edad ósea por rayos X,
cubriendo métodos históricos, modernos (deep learning) y direcciones futuras. Complementa a `P5`
(Nadeem et al. 2020) como punto de partida para ampliar la revisión de literatura del doctorado.

`#survey` `#estado-del-arte`

### A21
Varun V., Natarajan S.K., Adithya M., Nagatejas P., Chavan M., Hosahalli N.M. (2024). "Efficient
CNN-based bone fracture detection in X-ray radiographs with MobileNetV2." En *2nd International
Conference on Recent Advances in Information Technology for Sustainable Development (ICRAIS)*,
Manipal, India, pp. 72-77.

Resumen: detección de fracturas óseas en radiografías con MobileNetV2, una aplicación distinta
(fracturas, no edad ósea) pero del mismo dominio general (CNN sobre radiografías de hueso/mano).

`#MobileNetV2` `#deteccion-de-fracturas` `#fuera-de-dominio`

### A22
Hsu F.-C., Tsai M.-C., Hsieh S.-Y. (2025). "Convolutional neural network-based automated
pediatric bone age assessment and height prediction model." *Journal of Supercomputing* 81, 1546.

Resumen: modelo CNN que, además de estimar edad ósea, predice la estatura adulta final a partir
de la radiografía, una extensión funcional (predicción de talla) no explorada en el sistema de
este proyecto.

`#prediccion-de-talla` `#extension-funcional`

---

## Referencias citadas en documentos de trabajo del doctorado

> No vienen de `Tesis.pdf`/`Protocolo.pdf`/artículo: se citan en los diagnósticos y avances del
> doctorado (`docs/results/doctorado/`, `avance_presentacion.md`). IDs `D1`, `D2`...

### D1
Thodberg H.H., Kreiborg S., Juul A., Pedersen K.D. (2009). "The BoneXpert method for automated
determination of skeletal maturity." *IEEE Transactions on Medical Imaging* 28(1), 52-66.
https://doi.org/10.1109/TMI.2008.926067 (PMID: 19116188)

Cita verificada el 2026-11-09 contra PubMed y el registro de publicaciones de la Region
Hovedstaden (research.regionh.dk). Resumen: describe BoneXpert, la herramienta comercial de
referencia para estimar la edad ósea de forma automatizada. Se cita en la sección 4 de la revisión
de literatura de `preprocesamiento_diagnostico/diagnostico.md` como precedente de **rechazar**
radiografías de mala calidad en vez de forzar un recorte. La tasa de rechazo de 2.3% **no sale de
este artículo**, sino de [D2](#d2); la tasa sobre RSNA está en [D3](#d3).

`#preprocesamiento` `#control-de-calidad` `#rechazo-de-imagenes` `#herramienta-comercial`

### D2
Pape J., Rosolowski M., Pfäffle R., Beeskow A.B., Gräfe D. (2025). "A critical comparative study
of the performance of three AI-assisted programs for bone age determination." *European
Radiology* 35(3), 1190-1196. https://doi.org/10.1007/s00330-024-11169-6 (PMID: 39499301,
PMC11835896; publicado en línea el 2024-11-05)

Cita verificada el 2026-11-09 contra PubMed y el texto completo en PMC. **Fuente de la tasa de
rechazo de 2.3% de BoneXpert**: "BoneXpert rejected the evaluations of seven of 306 (2.3%)
examinations due to the software's internal quality control." Ojo: en la discusión el mismo
artículo dice 2.2%, una inconsistencia interna (7/306 = 2.29%, así que 2.3% es el valor correcto).
Contexto de la cohorte: 306 niños de 1 a 18 años, de un solo centro terciario en Leipzig
(Alemania), solo caucásicos, **con sospecha o diagnóstico de falla de crecimiento**, 2011-2020.
Compara BoneXpert, BoneView y PANDA, cuyas tasas de abandono fueron 2.3%, 20.3% y 0%. Es una
población clínica seleccionada, no comparable directamente con RSNA.

`#control-de-calidad` `#rechazo-de-imagenes` `#herramienta-comercial` `#comparativa`

### D3
Martin D.D., Calder A.D., Ranke M.B., Binder G., Thodberg H.H. (2022). "Accuracy and
self-validation of automated bone age determination." *Scientific Reports* 12, 6388.
https://doi.org/10.1038/s41598-022-10292-y (PMC9013398)

Cita verificada el 2026-11-09 contra el texto completo en PMC. **Tasa de rechazo de BoneXpert sobre
el dataset RSNA**, el mismo que usa este proyecto: "The self-validation mechanism rejected 0.4% of
the RSNA images" (59 casos por "too few accepted bones": estructura ósea anormal, pose incorrecta
o mala calidad de imagen). Reporta además 80 rechazos por "too sharp" (realce de bordes
excesivo) y 4 por "no radius/mature", contados por separado, así que el total de rechazos es
mayor al 0.4%.

`#control-de-calidad` `#rechazo-de-imagenes` `#herramienta-comercial` `#RSNA`

---

## Referencias por revisar (candidatas, no citadas todavía en ningún documento)

> A diferencia de todo lo de arriba, estas **no vienen de `Tesis.pdf`/`Protocolo.pdf`/artículo**:
> se encontraron por búsqueda web dirigida a las revisiones de literatura pendientes
> (`tasks.md` 1.3, 1.4, 1.5), filtradas a 2021-2026 (máximo 5 años). El resumen de cada una viene
> del fragmento devuelto por la búsqueda, **no de haber leído el artículo completo**: antes de
> citarlas formalmente en cualquier documento del doctorado, hay que leerlas enteras y verificar
> que el resumen es preciso, igual que se hizo con el resto de este glosario. Estado: *por
> revisar* en todas.

### Para la tarea 1.3 (revisión de fusión multimodal imagen + variables clínicas)

#### R1
Hemker K. et al. (2024). "HEALNet: Multimodal Fusion for Heterogeneous Biomedical Data." *NeurIPS
2024*. https://proceedings.neurips.cc/paper_files/paper/2024/file/765871e77d2ca65126d3d64d31aa6908-Paper-Conference.pdf

Resumen (por revisar): fusión temprana híbrida para combinar datos tabulares e imagen (probado
en histopatología + ómicos), supera a baselines unimodales sin una topología de red específica
por modalidad. Candidato directo para el diseño de fusión del objetivo D2/OP4.

`#fusion-multimodal` `#early-fusion` `#por-revisar`

#### R2
Guarrasi V. et al. (2024/2025). "A Systematic Review of Intermediate Fusion in Multimodal Deep
Learning for Biomedical Applications." arXiv:2408.02686, publicado en *Image and Vision
Computing* 158 (2025).

Resumen (por revisar): revisión sistemática de fusión intermedia en deep learning biomédico
multimodal, contrastándola explícitamente contra fusión temprana y tardía, con una notación
propuesta para clasificar los métodos. Relevante directo para la pregunta abierta de
`design.md` sección 2 (qué estrategia de fusión elegir).

`#fusion-multimodal` `#intermediate-fusion` `#survey` `#por-revisar`

#### R3
(2024). "A comprehensive investigation of multimodal deep learning fusion strategies for breast
cancer classification." *Artificial Intelligence Review* (Springer).
https://link.springer.com/article/10.1007/s10462-024-10984-z

Resumen (por revisar): revisión sistemática de estrategias de fusión imagen + datos clínicos
tabulares (historia médica, diagnóstico, tratamiento) en un dominio análogo (cáncer de mama),
misma estructura del problema que combinar radiografía + variables clínicas no identificativas.

`#fusion-multimodal` `#datos-clinicos-tabulares` `#survey` `#por-revisar`

#### R4
(2025). "Automatic bone age assessment: a deep learning case study on the Brazilian population
with a supporting mobile application prototype." *Scientific Reports* (Nature).
https://www.nature.com/articles/s41598-025-34651-7

Resumen (por revisar): **el más directamente relevante de los encontrados.** Agrega el sexo como
variable adicional ("meta-información") a un modelo VGG16 sobre radiografías de mano; reporta una
reducción del MAD de ~15 a ~10 meses al fusionar sexo con la imagen. Además valida en población
brasileña (no estadounidense/RSNA) y describe un prototipo de aplicación móvil, relevante también
para los objetivos F (población no RSNA) y H (prototipo).

`#fusion-multimodal` `#edad-osea` `#genero-como-variable` `#poblacion-no-rsna` `#prototipo` `#por-revisar`

#### R5
(2024). "Deep learning based multimodal biomedical data fusion: An overview and comparative
review." *Information Fusion* (Elsevier).
https://www.sciencedirect.com/science/article/abs/pii/S1566253524003142

Resumen (por revisar): survey general de fusión multimodal biomédica con deep learning; señala
la falta de interpretabilidad y el diseño excesivamente específico por aplicación como
problemas abiertos principales del área. Contexto general para motivar el objetivo D2.

`#fusion-multimodal` `#survey` `#interpretabilidad` `#por-revisar`

### Para la tarea 1.5 (segmentación/validación en poblaciones no occidentales)

#### R6
(2023). "Multi-Branch Attention Learning for Bone Age Assessment with Ambiguous Label." *Sensors*
(MDPI). https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10221871/

Resumen (por revisar): argumenta explícitamente que los modelos entrenados sobre RSNA (población
occidental) no se pueden aplicar directamente a poblaciones orientales, porque los procesos y
estándares de desarrollo óseo difieren. Precedente directo para justificar el objetivo F/G.

`#poblacion-no-rsna` `#generalizacion` `#por-revisar`

#### R7
(2024). "Construction and Validation of A Deep Learning-based Bone Age Prediction Model for
Children Living in Both Plain and Highland Regions." *Medical Journal of Peking Union Medical
College Hospital*. https://www.sciopen.com/article/10.12290/xhyxzz.2023-0651

Resumen (por revisar): entrena con niños Han y tibetanos, valida externamente en una cohorte
tibetana independiente (Nagqu), MAD=0.53 años, 89.45% de exactitud dentro de 1 año. Precedente
metodológico muy cercano a lo que el objetivo F necesita hacer con población mexicana
(entrenar/validar, luego probar en una cohorte externa geográficamente distinta).

`#poblacion-no-rsna` `#validacion-externa` `#precedente-metodologico` `#por-revisar`

#### R8
(2026). "External Validation of Deeplasia for Automated Bone Age Assessment Compared with Four
Commercial AI Systems." *Diagnostics* (MDPI). https://doi.org/10.3390/diagnostics16162568

Resumen (por revisar): validación externa comparando un sistema abierto (Deeplasia) contra 4
sistemas comerciales de IA para edad ósea, en una cohorte no RSNA. Precedente metodológico
reciente para diseñar la comparación del objetivo G (RSNA vs. México) con múltiples sistemas de
referencia, no solo contra el propio.

`#validacion-externa` `#comparacion-sistemas` `#por-revisar`

#### R9
(2025). "Trends in Deep Learning for Radiological Bone Age Assessment: A Bibliometric Analysis of
Research from 2015 to 2025." MDPI. https://www.mdpi.com/3042-5042/3/3/13

Resumen (por revisar): análisis bibliométrico 2015-2025 del campo; según el fragmento de
búsqueda, encuentra que la validación externa/generalizabilidad ha recibido atención limitada en
trabajos tempranos. Útil para actualizar/complementar `P5` (Nadeem et al. 2020) y `A20`
(Priyanka et al. 2026) con el panorama más reciente.

`#survey` `#bibliometria` `#estado-del-arte` `#por-revisar`

### Para la tarea 1.4 (pruebas estadísticas no paramétricas)

#### R10
*P133: Reproducibility of Training Deep Learning Models for Medical Image Analysis.* MIDL 2023
(Medical Imaging with Deep Learning). https://2023.midl.io/papers/P133

Resumen (por revisar): **hallazgo directamente aplicable al propio proyecto.** Según el
fragmento de búsqueda, encuentra significancia espuria en ~15% de las comparaciones entre
modelos entrenados de forma idéntica (misma arquitectura/split/hiperparámetros, solo distinta
inicialización aleatoria), por ignorar la varianza entre corridas. Esto es exactamente lo que ya
se documentó empíricamente en el artículo publicado (`experimentos_adicionales/analisis.md`,
comentario #15: dos corridas idénticas de F-DenseNet121 dieron MAE de 5.77 y 13.13 meses).
Relevante directo para diseñar el protocolo de comparación del Requirement 5/tarea 5.1.

`#estadistica-no-parametrica` `#reproducibilidad` `#varianza-entre-corridas` `#por-revisar`
