---
name: actualizar-docs
description: Pone al día la documentación de boneage-predictor (docs/README.md, docs/experimentos.md, docs/cambios.md y menciones del estado de las fichas). Úsala después de integrar una ficha T<n> en la rama base, cuando el panel de fichas muestre avisos de documentación, cuando haya commits de código sin fila C## o resultados nuevos en docs/results/, o cuando la persona pida actualizar o revisar la documentación.
---

# Actualizar la documentación

La documentación de lectura son tres archivos con reglas fijas (ficha T10). Todo lo demás en `docs/`
es evidencia enlazada. Esta skill los pone al día sin romper esas reglas.

## Dónde correrla

En la **rama base** (`master`), nunca en una rama `<base>-T<n>`: ahí el task-guard bloquea escribir
fuera de los Archivos de la ficha. La secuencia de cierre de una ficha es: commit en la rama de tarea,
`git merge --ff-only` a la base, borrar la rama y **entonces** esta skill, con su propio commit `docs:`.

## Pasos

1. Corre `venv/bin/python scripts/revisar_docs.py`. Lista los avisos que se detectan solos.
2. Corrige cada aviso:
   - **enlace roto:** apunta al archivo correcto; si la evidencia se borró, quita el enlace.
   - **largo:** resume filas antiguas, no borres datos únicos sin moverlos antes a su evidencia.
   - **cambio sin registrar** (commit que toca `src/` o `config/`): si cambia el comportamiento, agrega
     una fila `C##` en `docs/cambios.md` (fecha · commit, archivo, cambio, motivo `D##`, requisito,
     efecto medido o `—`). Si no lo cambia (lint, formato, comentarios, mover archivos), agrega su hash
     a la nota final "Sin cambio de comportamiento" de ese archivo. Lee el diff (`git show <hash>`)
     antes de decidir.
   - **resultado sin enlace:** agrega la fila `D##` siguiente en `docs/experimentos.md` (fecha,
     pregunta, datos con n, resultado con cifras, conclusión, enlace a la evidencia). Las cifras salen
     de la evidencia, nunca de memoria.
   - **ficha terminada en Siguientes pasos / ficha inexistente:** rehaz "Siguientes pasos" de
     `docs/README.md` con las fichas que se pueden empezar, en el orden recomendado por las notas de
     fase de `docs/specs/*/tasks.md`.
3. Revisa a mano lo que el script no ve:
   - La línea **Estado (fecha)** del README: fecha de hoy y las 3 líneas al día.
   - La tabla de requisitos A–K: estado, evidencia (`D##`/`C##`) y fichas de cada fila.
   - Menciones viejas del estado de las fichas terminadas desde la última corrida
     (`git log --format=%s <último commit docs:>..HEAD`): busca con `grep -rn` en `docs/` frases como
     "pendiente", "espera", "todavía no" que hablen de ellas, también en `docs/planning/`.
4. Vuelve a correr `scripts/revisar_docs.py` hasta que diga "Documentación al día." y respeta los
   límites: README ≤ 40 líneas, experimentos ≤ 80, cambios ≤ 30.
5. Commit en la base: `docs: actualiza documentacion tras T<n>` (o lo que corresponda), con un cuerpo
   que liste qué se cambió.

## Reglas

- `docs/specs/*/tasks.md` solo se toca en las líneas de Estado (el resto exige `autorizo ficha T<n>`).
- `requirements.md` y `design.md` exigen `autorizo especificación`: si hay que cambiarlos, pídelo.
- No inventes cifras ni efectos medidos: si no están en la evidencia, escribe `—` y dilo al final.
- No muevas ni borres archivos de `docs/results/**`: son evidencia.
