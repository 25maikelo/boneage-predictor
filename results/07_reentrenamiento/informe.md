# T6 · ¿Mejoran las correcciones de preprocesamiento la estimación de edad ósea?

Fecha: 2026-12-31 · Protocolo: [protocolo_comparacion.md](../../docs/specs/doctorado/protocolo_comparacion.md)

## Conclusión

**Sin diferencia demostrada.** El protocolo exige mejora en RSNA **y** en México.

- **RSNA:** B mejora a A en 1.51 meses (IC 95 % de −2.11 a −0.92; Wilcoxon p = 1.5 × 10⁻⁵).
  Cumple los tres requisitos: es significativa, el intervalo queda por completo debajo de 0 y la mejora pasa de 1 mes.
- **México:** la diferencia **no es significativa**. B es 0.18 meses peor (IC de −2.90 a +2.98; p = 0.42).
  Con 99 imágenes el intervalo es demasiado ancho para detectar 1 mes.
- **Interna** (se reporta, no decide): B mejora a A en 0.67 meses (IC de −1.08 a −0.26; p = 0.005).
  Es significativa, pero menor de 1 mes.

## Qué se comparó

| Modelo | Exp | Regiones de entrenamiento | Evaluación (`--preproc`, segmentador) |
|---|---|---|---|
| A, referencia | 102 | maestría (`data/images/maestria_2026-06/segmented`) | `maestria`, `hand-detector_00` |
| B, corregido | 103 | corregidas (`data/images/segmented`) | `actual`, `hand-detector_34` |
| Publicado | 27 | maestría | `maestria`, `hand-detector_00` |

A y B tienen la misma configuración y la misma semilla (42), y guardan la época con menor `val_loss` (T26).
Cada salida registra el preprocesamiento y el segmentador usados.

## Métricas por modelo

Error = predicha − real, en meses. "Sin seg." son las imágenes en las que el segmentador no encontró las regiones.

| Conjunto | Modelo | n | Sin seg. | MAE | Sesgo | DE | ±6 m | ±12 m |
|---|---|---|---|---|---|---|---|---|
| Interna | A | 2,357 | — | 13.62 | −4.22 | 17.34 | 30.2 % | 53.8 % |
| | B | 2,357 | — | 12.95 | −2.73 | 16.77 | 30.8 % | 56.3 % |
| | Publicado | 2,357 | — | 13.13 | +2.30 | 17.02 | 29.8 % | 56.6 % |
| RSNA | A | 1,393 | 32 | 15.42 | −6.42 | 20.56 | 27.8 % | 50.8 % |
| | B | 1,414 | 11 | 14.26 | −4.44 | 20.31 | 29.7 % | 54.6 % |
| | Publicado | 1,393 | 32 | 14.18 | +0.44 | 20.17 | 29.1 % | 53.4 % |
| México | A | 99 | 1 | 16.76 | +2.43 | 22.88 | 22.2 % | 50.5 % |
| | B | 99 | 1 | 16.94 | +5.94 | 20.65 | 16.2 % | 40.4 % |
| | Publicado | 99 | 1 | 16.38 | +5.68 | 21.55 | 22.2 % | 44.4 % |

La interna no tiene "sin seg." porque usa las regiones ya guardadas, no segmenta en el momento.

## Comparación pareada (B − A en error absoluto)

Solo cuenta las imágenes que procesan los dos modelos. Bootstrap pareado de 10,000 remuestreos con semilla 42.

| Conjunto | n común | B − A | IC 95 % | p (Wilcoxon) | Veredicto |
|---|---|---|---|---|---|
| Interna | 2,357 | −0.67 | −1.08 a −0.26 | 0.005 | significativa, < 1 mes (no decide) |
| RSNA | 1,392 | −1.51 | −2.11 a −0.92 | 1.5 × 10⁻⁵ | mejora |
| México | 99 | +0.18 | −2.90 a +2.98 | 0.42 | no significativa |

**Imágenes que procesa solo un modelo en RSNA:**
- Solo A: 9240.
- Solo B: 22 imágenes (10601, 12814, 12868, 1401, 14116, 1421, 14290, 2140, 2302, 2335, 2459, 2981, 3131, 3452, 3575, 3625, 3683, 4022, 7476, 8352, 9638, 9708).

El segmentador de B falla en 11 imágenes de RSNA y el de A en 32. En México los dos fallan en la misma imagen.

## Por grupo de edad (MAE en meses, A → B)

| Grupo | Interna | RSNA | México |
|---|---|---|---|
| 0–5 años | 15.81 → 16.45 (n 124) | 19.75 → 13.69 (n 76) | 37.65 → 30.81 (n 7) |
| 5–10 años | 13.19 → 12.97 (n 642) | 13.48 → 13.32 (n 392) | 17.64 → 20.46 (n 27) |
| 10–14 años | 12.30 → 11.85 (n 1,196) | 13.66 → 12.52 (n 686) | 14.44 → 14.17 (n 50) |
| 14–19 años | 17.63 → 15.10 (n 395) | 21.51 → 18.23 (n 234) | 13.20 → 13.39 (n 15) |

La mejora de B en RSNA viene sobre todo de los extremos de edad: menores de 5 años y mayores de 14.
En México empeora el grupo de 5 a 10 años, aunque solo tiene 27 imágenes.

**Casos con la mayor mejora y el mayor empeoramiento de B respecto de A** (id de imagen; detalle en `datos/por_imagen.json`):

| Grupo | Interna mejor / peor | RSNA mejor / peor | México mejor / peor |
|---|---|---|---|
| 0–5 años | 3116 / 2196 | 1583 / 11028 | 49 / 35 |
| 5–10 años | 3613 / 2786 | 12815 / 6177 | 48 / 88 |
| 10–14 años | 3697 / 14011 | 3659 / 1788 | 28 / 90 |
| 14–19 años | 2532 / 3303 | 13940 / 4127 | 55 / 33 |

## Pruebas previas

- Con `--preproc maestria`, el publicado reproduce sus cifras guardadas: 14.18 en RSNA (n = 1,393) y 16.38 en México (n = 99).
  Diferencia máxima por imagen: 0.00005 meses (T16; [registros](registros/t16_rsna_571744.out)).
- En la interna, los tres modelos dan las cifras ya conocidas: publicado 13.13, A 13.62 y B 12.95
  ([registros](registros/), `t6_interna_*.out`).

## Para tener en cuenta

- **A no reproduce al publicado en RSNA.** Con los mismos datos de entrenamiento y la misma evaluación, A da 15.42 y el publicado 14.18.
  Además, A subestima la edad (sesgo −6.42) y el publicado casi no tiene sesgo (+0.44).
  Esto confirma la limitación del protocolo: con una sola semilla, la diferencia entre dos entrenamientos puede ser tan grande como la de B contra A.
- **El efecto en México no se puede descartar.** Para ver 1 mes de diferencia hacen falta más imágenes (T2).
- **B cambia dos cosas a la vez:** el preprocesamiento y el segmentador (corrida 34 en vez de `hand-detector_00`).
  La comparación mide el efecto conjunto.

## Archivos

- `scripts/predicciones_internas.py` y `scripts/internas.slurm`: predicción por imagen en la interna (jobs 572838 a 572840).
- RSNA y México: `slurm/07_validation.slurm` y `slurm/08_mex_validation.slurm` (jobs 572833 a 572836). Las salidas están en `experiments/10x/{validation,mex-validation}/`.
- `scripts/comparar.py` genera `datos/comparacion.json` (todas las cifras de este informe) y `datos/por_imagen.json`.
- `registros/`: salidas de los trabajos de T6, más las de T14, T16 y T26 guardadas antes de borrar las carpetas de prueba.
