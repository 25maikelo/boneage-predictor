# Guion de la presentación · Avance del 2º semestre (jul–dic 2026)

> Generado a partir de las notas del orador de la presentación (https://claude.ai/artifact/JDCYdifsehyMWrqiN9861L), 2026-11-23.
> Duración total ≈ 7:30 de un máximo de 10:00. Junto a cada título: tiempo de la diapositiva · tiempo acumulado.

### 1 · Portada  `0:15 · acumulado 0:15`

Avance del segundo semestre del doctorado. Primero recordaré qué es la edad ósea y cómo se obtiene, la hipótesis, los objetivos y la metodología; luego presentaré el avance del semestre, el artículo publicado, los próximos pasos y el cronograma actualizado.

### 2 · La edad ósea y el método TW3  `0:45 · acumulado 1:00`

La edad ósea mide la madurez esquelética. Se usa en la evaluación y el diagnóstico de trastornos del crecimiento, y se obtiene con los métodos de Tanner-Whitehouse o de Greulich-Pyle. En este trabajo partimos de Tanner-Whitehouse 3, que asigna un estadio de maduración a 13 regiones de interés de la mano y la muñeca; la suma de esos estadios se traduce en la edad ósea.

### 3 · Hipótesis  `0:30 · acumulado 1:30`

Hipótesis según el protocolo: un modelo multimodal que combine la radiografía con variables clínicas no identificativas capturará mejor los patrones del desarrollo óseo, con más precisión, robustez y consistencia que los enfoques unimodales.

### 4 · Objetivos (general y particulares)  `0:45 · acumulado 2:15`

El objetivo general es fortalecer el sistema automatizado con un enfoque multimodal, que integre la radiografía con variables clínicas no identificativas, además de corregir el preprocesamiento, detectar y corregir los fallos de segmentación e integrar mejor los modelos de predicción. De ahí salen siete objetivos particulares. Este semestre el trabajo se concentró en dos de ellos: preprocesar las imágenes y analizar los fallos de segmentación, que es lo que presento a continuación.

### 5 · Metodología  `0:30 · acumulado 2:45`

Las actividades de la metodología, del análisis del procedimiento existente al desarrollo del sistema final. Este semestre corresponde al análisis del procedimiento existente, y además ya comenzó la corrección del flujo de procesamiento.

### 6 · Punto de partida  `0:45 · acumulado 3:30`

Punto de partida: el sistema de maestría, publicado. Recibe la radiografía de la mano; la preprocesa con recorte, rotación y realce de contraste; una U-Net localiza cuatro regiones, meñique, dedo medio, pulgar y muñeca; una CNN estima la edad en cada región y la fusión combina las cuatro estimaciones. El error medio fue de 5.77 meses en validación interna y de 13.70 en la prueba independiente de RSNA, el 10.8 por ciento de las imágenes reservado y nunca visto al entrenar; y de 16.38 en la validación externa con la cohorte mexicana, 99 pacientes de otra población: ahí es donde el sistema más se degrada. La propia tesis reconoció tres limitaciones: el preprocesamiento sin alternativas evaluadas, los fallos de segmentación sin analizar y una fusión simple que pierde información. Este semestre atacó las dos primeras.

### 7 · Fallos de segmentación detectados  `1:00 · acumulado 4:30`

Primer paso: el diagnóstico de la segmentación. Los fallos solo se pueden medir con Dice donde hay anotación manual, es decir, en las 379 imágenes anotadas; se revisaron las 76 de validación, que el modelo no vio al entrenar, región por región. Lo primero que se descarta es que el modelo confunda regiones: ningún píxel de un dedo se asigna a otro. En cambio, los tres peores casos tienen algo en común: un recorte defectuoso. En la 1702 el recorte quedó suelto, se ve el borde de la placa, y el meñique desaparece. En la 1609 también se ve el borde de la placa y la mano está rotada: el meñique queda reducido a un punto. En la 1692 la esquina de la placa quedó dentro del recorte y el modelo inventa un pulgar sobre ella. El diagnóstico es que los fallos vienen del recorte, no del modelo, y por eso el siguiente paso fue auditar el preprocesamiento en toda la base.

### 8 · Causas y correcciones en toda la base  `1:15 · acumulado 5:45`

Con el diagnóstico de los fallos, se auditó el preprocesamiento en las 12,811 imágenes de la base, midiendo cada causa sobre la base completa. Se encontraron seis. La rotación giraba alrededor del centro de la imagen y no de la mano, con un lienzo del mismo tamaño, y perdía parte de la mano: afectaba a 817 imágenes; se corrigió rotando sobre un lienzo ampliado. El ángulo de frontera de 90 grados se interpretaba como «hay que girar» en manos ya alineadas: afectaba a 362, de las cuales 357 también perdían parte de la mano por la causa anterior; se corrigió con una tolerancia en el ángulo. El ajuste final de contraste reflejaba los tonos más oscuros del fondo en vez de dejarlos en negro: afectaba a 12,722 imágenes, con una mediana de 14 por ciento de sus píxeles; se corrigió saturando a cero. CLAHE usaba clipLimit 2.0, el valor por defecto de OpenCV; con 4.0, 10,717 imágenes conservan más contraste global, medido como desviación estándar de intensidad, con más entropía y menos saturación; su efecto sobre la estimación se medirá al reentrenar. Dos causas no tienen solución automática y se registran: el contraste muy bajo, donde Otsu no separa la mano del fondo, en 156 imágenes, y la franja negra de la placa que se elige como si fuera la mano, en 79; 35 imágenes tienen ambas, así que juntas son 200 de las 220 que siguen fallando. Se probaron cuatro soluciones para ellas y se descartaron porque dañaban otras imágenes; se registran en vez de forzarlas, el mismo criterio de BoneXpert, que rechaza el 2.3 por ciento. Resultado: con la base completa regenerada, los recortes fallidos bajaron de 641 a 220.

### 9 · Artículo JCR publicado  `0:20 · acumulado 6:05`

El artículo JCR, “A Multi-Segment Fusion Architecture for Bone Age Estimation: Comparative Backbone Analysis and External Validation in a Single-Center Mexican Clinical Cohort”, fue aceptado el 21 de agosto y publicado el 23 de agosto de 2026 en Technologies, de MDPI, volumen 14, artículo 520.

### 10 · Próximos pasos  `0:40 · acumulado 6:45`

Próximos pasos. Primero, la recopilación de las imágenes y sus parámetros en un conjunto listo para los nuevos experimentos. Segundo, reentrenar y evaluar el modelo de partida con el preprocesamiento corregido, para medir el impacto real de las correcciones en RSNA y en la población mexicana. Y tercero, modificar la arquitectura del predictor para que acepte variables multimodales: la imagen junto con variables clínicas no identificativas, que es el núcleo de la hipótesis.

### 11 · Cronograma  `0:35 · acumulado 7:20`

Cronograma oficial del protocolo, 2026 a 2029, con el semestre actual marcado. El registro del protocolo, actividad B, está pendiente de aprobación: ya se cuenta con el acuse de recepción. Este semestre corresponde a la actividad C, el análisis del procedimiento existente, junto con la revisión de literatura continua. La actividad D, prevista para 2027 a 2028, ya se inició con la corrección del preprocesamiento. Y la actividad I, el artículo JCR, que estaba prevista para 2028, ya está completada: el artículo fue aprobado y publicado en Technologies este semestre.

### 12 · Referencias  `0:05 · acumulado 7:25`

Referencias citadas en el avance de este semestre. Las de la introducción son las mismas de la presentación del primer semestre.

### Gracias  `0:05 · total ≈7:30, con 2:30 de margen`

Gracias. Preguntas y comentarios del comité.

---

## Anexo (respaldo para preguntas, fuera de los 10 minutos)

### A1 · Modelos de deep learning

Los modelos de deep learning son eficaces para segmentar, clasificar y predecir sobre imágenes médicas, y las redes convolucionales son las más usadas para estimar la edad ósea.

### A2 · Preprocesamiento: detalle del resultado

Con los cuatro defectos corregidos, se volvieron a procesar las 12,811 imágenes. El recorte ahora solo falla en 220, el 1.7 por ciento: casi todas por bajo contraste o porque el método toma el borde negro de la placa en lugar de la mano. Como referencia, BoneXpert rechaza entre 0.4 y 2.3 por ciento de las imágenes; nuestro 1.7 por ciento es del mismo orden.

### A3 · Preprocesamiento: qué ajustes importan

Por último, se probó cada ajuste por separado sobre 800 imágenes. Más suavizado antes del recorte da una mejora modesta; engrosar la silueta no tiene efecto; el tamaño mínimo del recorte está en una zona segura; la tolerancia para rotar no fue concluyente; y un realce y un ajuste de brillo más fuertes mejoran la calidad de imagen.

### A4 · Artículo JCR: ablación de la red base

Primer experimento del artículo: la ablación de la red base. Se mantuvo todo igual, mismo sistema de cuatro regiones, mismos datos y mismo entrenamiento, y solo se cambió la red que extrae las características. InceptionV3 tiene el menor error en RSNA, 13.6 meses, y DenseNet121 en la población mexicana, 16.4. VGG16 se queda en torno a 40 meses: no aprende la tarea, porque es la única de las cuatro sin normalización por lotes ni conexiones residuales, y entrena desde cero.

### A5 · Artículo JCR: mano completa contra 4 regiones

Segundo experimento, pedido por los revisores: entrenar el mismo modelo con la radiografía completa, sin segmentar, y compararlo con el sistema de cuatro regiones. En validación interna la diferencia es de 0.39 meses y no es significativa, con p igual a 0.11. En la prueba independiente de RSNA, el 10.8 por ciento reservado, sube a 0.86 meses, con p igual a 0.016. En la cohorte mexicana, la única validación externa, otra población, llega a 7.67 meses, con p menor a 0.0001. Es decir, la segmentación aporta poco con datos parecidos al entrenamiento, pero es lo que sostiene la precisión cuando cambia la población.

### A6 · Estado del arte

Estado del arte. El sistema de maestría reporta 13.70 meses en la prueba independiente de RSNA, el 10.8 por ciento reservado, y 5.77 meses en validación interna; las cifras de los demás trabajos son las reportadas por sus autores.

### A7 · Figura de validación del artículo

Figura 8 mejorada: identidad, regresión e intervalo de confianza en la validación mexicana. Otros hallazgos: DenseNet121 e InceptionV3 tienen el mismo MAE en términos estadísticos pero sesgos opuestos; el colapso de VGG16, visible como la predicción plana, se explica por ser la única arquitectura sin BatchNorm ni conexiones residuales entrenada desde cero, no por fuga de datos; y el número de parámetros no predice la latencia real.
