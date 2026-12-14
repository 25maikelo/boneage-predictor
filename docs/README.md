# Bone Age Predictor: documentación

**Estado (2026-12-14).** El sistema de maestría está publicado ([*Technologies* 14, 520](publicaciones/2026_Lozano-Lopez_Technologies_14_520.pdf)): 5.77 / 13.70 / 16.38 meses de error en validación interna, prueba RSNA y cohorte mexicana.
En el doctorado se encontró que los fallos de segmentación vienen del recorte, y se corrigió el preprocesamiento en las 12,811 imágenes: recortes fallidos 641 → 220.
Protocolo doctoral aprobado. Siguiente: probar las correcciones, regenerar la segmentación, reentrenar y medir su impacto.

| Leer | Para qué |
|---|---|
| [experimentos.md](experimentos.md) | Qué se probó y qué salió (`M##` maestría, `D##` doctorado) |
| [cambios.md](cambios.md) | Qué código cambió, por qué y con qué efecto (`C##`) |
| [specs/doctorado/tasks.md](specs/doctorado/tasks.md) | Siguientes pasos como fichas (`T##`) |

## Requisitos del doctorado

| Req | Objetivo | Estado | Evidencia | Fichas |
|---|---|---|---|---|
| A | Revisión de la literatura | 🔄 | [referencias.md](planning/doctorado/referencias.md) | — |
| B | Registro del protocolo | ✅ Protocolo aprobado | — | T1 |
| C | Análisis del procedimiento existente | 🔄 Falta cuantificar la pérdida de la fusión | D01–D10 | — |
| D | Corrección del flujo de procesamiento | 🔄 Preprocesamiento corregido; fusión sin iniciar | C01–C07 | T4–T9, T13, T16 |
| E | Evaluación con nuevos criterios | ⬜ | — | T3, T6, T16 |
| F | Validación en población mexicana | ⬜ | M07 (n = 99) | T2 |
| G | Comparación entre poblaciones | ⬜ | — | — |
| H | Prototipo final | ⬜ | — | — |
| I | Artículo JCR doctoral | ⬜ | — | — |
| J | Tesis | ⬜ | — | — |
| K | Defensa | ⬜ | — | — |

## Siguientes pasos

1. **T13:** probar las correcciones del preprocesamiento (antes de retomar T2–T4).
2. **T4:** regenerar la segmentación sobre la base corregida.
3. **T3 y T16:** fijar el protocolo de comparación y usar el preprocesamiento de producción en la validación (ambas antes de T6).
4. **T2:** gestionar la base de datos mexicana ampliada con variables clínicas.

## Referencia

- **Plan formal:** [requirements.md](planning/doctorado/requirements.md), [design.md](planning/doctorado/design.md), [tasks.md histórico](planning/doctorado/tasks.md).
- **Técnica:** [pipeline.md](planning/pipeline.md) (los 12 scripts), [arquitecturas.md](arquitectura/arquitecturas.md), [dataset_report.md](data/dataset_report.md).
- **Evidencia:** [`results/doctorado/`](results/doctorado/), [tabla maestra de la maestría](results/maestria/2026-07-22_experiments_master.md).
