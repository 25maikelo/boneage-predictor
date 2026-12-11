# Avance: trabajo adicional para el artículo JCR de la maestría

> Resumen corto para presentar como avance. Detalle técnico completo, con los 20 comentarios del
> revisor uno por uno, en [`analisis.md`](analisis.md).

## Contexto

El artículo derivado de la tesis de maestría (*A Multi-Segment Fusion Architecture for Bone Age
Estimation*, revista *Technologies*, MDPI) **ya fue publicado**. Este resumen cubre el trabajo
analítico adicional (experimentos nuevos, verificación de números, diagnóstico de hallazgos
inesperados) hecho en respuesta a los **20 comentarios de la segunda ronda de revisión por
pares**, antes de la publicación. Todos los números están verificados contra el código y los
datos reales del proyecto, no transcritos de memoria.

## Balance de los 20 comentarios

| Estado | Cantidad | Significado |
|---|---:|---|
| ✅ Resuelto | 15 | Con evidencia nueva, código o figuras |
| 🗄️ Cerrado sin realizar | 4 | Requerían trabajo clínico real (comentarios #5, #10) o el `.docx` fuente del manuscrito, que no estaba disponible (#1, #19) |
| 🗄️ Cerrado por publicación | 1 | El comentario #20 (decisión general del revisor) |

## Los hallazgos más relevantes del análisis

Más allá de responder a los comentarios, el proceso de verificación encontró varios resultados
que no eran obvios de antemano:

- **La segmentación anatómica sí importa, pero no donde se esperaría.** Un baseline nuevo
  (mano completa sin segmentar, mismo protocolo) tiene una diferencia de MAE no significativa
  contra el modelo de fusión en validación interna (+0.39 meses, p=0.11), pero la diferencia se
  vuelve significativa y sustancial bajo *distribution shift*: +0.86 meses en la prueba independiente RSNA
  (p=0.016) y **+7.67 meses en México** (p<0.0001). Refuerza la tesis central del artículo sobre
  la brecha entre validación interna y externa.
- **DenseNet121 e InceptionV3 son estadísticamente indistinguibles en MAE, pero tienen sesgos
  opuestos**: DenseNet121 sobreestima sistemáticamente la edad (+5.68 meses), InceptionV3
  subestima levemente (−2.37 meses). Invisible si solo se mira el MAE agregado.
- **El colapso de VGG16 no es fuga de datos ni falta de entrenamiento**: es la única de las 4
  arquitecturas sin BatchNorm ni conexiones residuales/densas entrenando desde cero, evidencia
  directa en el `training_history` guardado.
- **Fuga de datos real, confirmada y declarada sin reentrenar**: el modelo de fusión se entrena
  sobre el mismo split que los modelos de segmento, así que durante la fase congelada ve salidas
  calculadas sobre casos en los que esos modelos ya fueron ajustados. Se documentó como
  limitación explícita en vez de rehacer el pipeline (ya se había intentado y revertido una vez).
- **El conteo de parámetros no predice la latencia real**: DenseNet121 tiene menos parámetros y
  menos memoria que los otros 3 backbones, pero la **mayor** latencia de inferencia medida
  (526.7 ms), más lenta que ResNet50 pese a tener 3.3× menos parámetros.
- **El dataset de validación de segmentación real es más grande y más débil de lo que decía el
  manuscrito**: 379 imágenes anotadas (no 200), con Dice por clase (meñique 0.78, muñeca 0.77)
  notablemente más bajo que el 0.92 agregado que se reportaba. Limitación declarada: esas
  imágenes no son un test ciego, son las mismas que uso el segmentador para seleccionar su
  checkpoint.

## Material de respaldo

- [`figures/`](figures/): diagrama de flujo de participantes, Figura 2 extendida (6 paneles),
  Figura 8 (identidad + regresión), Bland-Altman.
- [`scripts/`](scripts/): todo el código usado para generar los números y figuras, reproducible
  desde los datos del proyecto.
- [`results_json/`](results_json/): resultados numéricos crudos (Dice/IoU por clase,
  estadísticas extendidas RSNA/MEX, latencia/memoria, significancia del baseline whole-hand).

También quedaron identificadas 16 correcciones de texto puntuales sobre una versión editada del
manuscrito (ver "Correcciones de texto identificadas" en `analisis.md`), sin confirmación de si
llegaron a aplicarse en la versión final publicada.
