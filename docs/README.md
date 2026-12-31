# Bone Age Predictor: documentación

Sistema que estima la edad ósea a partir de radiografías de mano. El doctorado busca hacerlo más
preciso y confiable corrigiendo su procesamiento y sumando variables clínicas.

**Estado (2026-12-31).** El sistema está publicado, con 14.18 meses de error en la prueba RSNA y 16.38
en la cohorte mexicana (pesos conservados, segmentador original; T25). El preprocesamiento ya
está corregido y la segmentación, regenerada con la corrida 34. El protocolo de comparación está fijado (T3).
La comparación del modelo corregido (B) con la referencia (A) dio "sin diferencia demostrada": B baja
1.51 meses en RSNA, pero en México la diferencia no es significativa (T6). El código tiene formato uniforme, exigido en cada cambio (T15). Sigue la base mexicana (T2).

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
