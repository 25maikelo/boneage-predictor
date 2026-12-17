# Bone Age Predictor: documentación

Sistema que estima la edad ósea a partir de radiografías de mano. El doctorado busca hacerlo más
preciso y confiable corrigiendo su procesamiento y sumando variables clínicas.

**Estado (2026-12-17).** El sistema está publicado, con 13.70 meses de error en la prueba RSNA y 16.38
en la cohorte mexicana, cifras reproducidas con el segmentador original (T25). El preprocesamiento ya
está corregido y la segmentación, regenerada con la corrida 34. Sigue fijar el protocolo de comparación (T3) y unificar la validación (T16) para reentrenar y medir.

| Leer | Para qué |
|---|---|
| [proyecto.md](proyecto.md) | Qué es el proyecto y qué usa |
| [plan.md](plan.md) | Qué se hizo, qué sigue, cómo y por qué |
| [specs/doctorado/](specs/doctorado/) | Documentos formales: [requisitos](specs/doctorado/requirements.md), [diseño](specs/doctorado/design.md), [fichas](specs/doctorado/tasks.md) e [histórico](specs/doctorado/historico.md) |

Fuera de esta carpeta:

| Carpeta | Qué contiene |
|---|---|
| [results/](../results/README.md) | Experimentos y resultados por etapa, y los [cambios de código](../results/cambios.md) |
| [src/](../src/README.md) | Detalle técnico: scripts, versiones de datos y [arquitecturas](../src/ARQUITECTURAS.md) |
| [bibliografia/](../bibliografia/referencias.md) | Referencias comentadas |
| [presentaciones/](../presentaciones/guion_presentacion.md) | Guion y diapositivas |
