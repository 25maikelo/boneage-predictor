# Guía: llevar el flujo de fichas, panel y documentación a otro proyecto

Cómo instalar en otro repositorio el sistema de boneage-predictor: fichas `T<n>`, task-guard, puerta
de calidad, panel de fichas y documentación al día. Incluye qué adaptar según el tipo de proyecto.

## 1. Las piezas

| Pieza | Dónde vive | Qué resuelve |
|---|---|---|
| Fichas `T<n>` | `docs/specs/<área>/tasks.md` | Cada tarea declara objetivo, criterios, pruebas, archivos permitidos y presupuesto antes de escribir código |
| Task-guard | `.claude/hooks/task_guard.py` + `guardlib.py` | Bloquea escribir fuera de Archivos, pasar el presupuesto o empezar sin `apruebo T<n>` |
| Puerta de calidad | `.claude/hooks/quality.py` + `.githooks/pre-commit` | Lint, reglas propias, duplicación y pruebas sobre lo que cambió, al hacer commit y al terminar cada respuesta |
| Instantánea | `scripts/estado_fichas.py` | JSON de solo lectura con las fichas, la ficha activa, las ramas, las autorizaciones, SLURM y la actividad |
| Panel (mod) | `.claude/skills/boneage-fichas/` | Muestra la instantánea junto al chat, en la barra de estado y como aviso sobre el prompt |
| Revisión de docs + skill | `scripts/revisar_docs.py` + `.claude/skills/actualizar-docs/` | Detecta la documentación desactualizada y la corrige al cerrar cada ficha |

Instálalas en este orden: el panel y la revisión de docs leen las fichas con las mismas funciones del
guard. Los archivos de referencia son los de este repositorio; cópialos y adáptalos.

## 2. Antes de empezar

Necesitas git, Python 3.9 o más con un entorno virtual en `venv/`, y Claude Code abierto dentro del
repo. No hace falta Node.

Decide estas cuatro cosas antes de copiar nada:

1. **Rama base y nombre de las ramas de tarea.** El guard reconoce `<base>-T<n>`. Si el equipo usa
   `feature/...`, cambia la expresión regular de `active_task()` en `guardlib.py`.
2. **Qué se protege.** Por defecto, `.claude/hooks/` y `docs/specs/*/tasks.md`. Agrega lo que no deba
   tocarse fuera de una ficha: migraciones, `CHANGELOG` o configuración de despliegue.
3. **Qué cuenta como código de producción.** Aquí son `src/` y `config/`. Lo usan la puerta de
   calidad y la revisión de docs.
4. **Qué herramientas de calidad ya existen.** La puerta debe llamar a las del proyecto (CI,
   pre-commit, linter), no duplicarlas.

## 3. Paso 1: las fichas

Cada ficha es una tabla con campos fijos. El guard la lee con una expresión regular, así que el
formato es estricto:

```markdown
### T7 · Título corto

| Campo | Valor |
|---|---|
| **ID** | T7 |
| **Estado** | ⬜ Pendiente |
| **Requisitos** | R2.1 |
| **Objetivo** | Una frase. |
| **Criterios de terminado** | Criterio 1<br>Criterio 2 |
| **Pruebas requeridas** | Prueba 1<br>Prueba 2 |
| **Presupuesto** | 200 líneas |
| **Archivos** | `src/x.py`, `tests/test_x.py`, `docs/specs/area/tasks.md` (solo el estado de T7) |
```

- **Estado:** empieza con un icono: ✅ terminada, 🔄 en curso, ⛔ bloqueada
  (`⛔ Bloqueada: espera T3 y T4`, de donde se leen las dependencias) o ⬜ pendiente.
- **Archivos:** usa patrones entre backticks (`**`, `*`). Lo que va después del primer `<br>` son
  notas y el guard lo ignora. Incluye siempre `tasks.md` (solo su estado); si no, el hook Stop
  rechaza el cierre.
- **Presupuesto:** cuenta las líneas `+` y `−` contra la rama base. Una línea reformateada cuenta dos
  veces, y los archivos nuevos o movidos cuentan completos.
- **Frases de autorización:** se registran 12 h en `.git/claude-task-guard.json`:
  - `apruebo T<n>` empieza una tarea.
  - `autorizo ficha T<n>` o `autorizo todas las fichas` permite editar fichas.
  - `autorizo especificación` permite editar `requirements.md` y `design.md`.

  Distinguen mayúsculas y minúsculas: `APRUEBO t17` no cuenta.

## 4. Paso 2: el task-guard y la puerta de calidad

`.claude/settings.json` registra cuatro hooks:

- **`UserPromptSubmit` → `task_guard.py`:** registra las frases de autorización.
- **`PreToolUse` (Edit, Write, Bash) → `task_guard.py`:** bloquea con salida 2 y el motivo en stderr.
- **`PostToolUse` (Edit, Write) → `post_edit_lint.py`:** corre `ruff` sobre el `.py` editado.
- **`Stop` → `quality.py --stop`:** en una rama de tarea no deja terminar si fallan las revisiones, el
  alcance o el presupuesto.

Y en git:

- **`.githooks/pre-commit`:** llama a `quality.py --staged`.
- **`scripts/install_hooks.sh`:** configura `core.hooksPath=.githooks`.

Tres lecciones que aquí costaron fichas de corrección (T17 y T19):

1. **Decide los bloqueos por shell con el destino, no con el texto.** Separa el comando con `shlex`,
   quita los cuerpos de heredoc y revisa solo los destinos de escritura (`>`, `tee`, `sed -i`, `cp`,
   `mv`, `rm`, `git checkout`). Si no, un `2>/dev/null` o un correo en un mensaje de commit bloquean
   comandos inofensivos.
2. **Resuelve cada destino a su ruta real** con el `cwd` del evento (`realpath`, `~`, `..`). Protege
   solo lo que está dentro del repo; si no, bloqueas rutas como `~/.claude/dev-mods/x/hooks/`.
3. **Duplicación:** bloquea solo si aumenta respecto de la base. La deuda previa no debe impedir
   trabajar.

Lo que no se puede analizar (`$(...)`, `python -c`, `bash -c`) se sigue bloqueando si menciona una
ruta protegida. Es conservador a propósito.

## 5. Paso 3: la instantánea de estado

`scripts/estado_fichas.py` importa `guardlib` y produce un JSON con:

- **Fichas:** número, título, fase, estado, `espera` y `lista` (pendiente, o bloqueada con todas sus
  dependencias hechas).
- **Ficha activa:** aprobada, líneas usadas contra presupuesto, archivos fuera de Archivos, paso del
  ciclo y siguiente acción.
- **Ramas de tarea:** integradas o con commits pendientes.
- **Autorizaciones vigentes,** con las horas que les quedan.
- **"Siguientes pasos"** del README de docs.
- **Actividad:** commits por día de los últimos 14 días y los 6 más recientes.
- **Trabajos de SLURM,** si hay `squeue` y `sacct`. Cada trabajo se asocia a una ficha por el
  `#SBATCH -J` de su script: la que lo tiene en Archivos o, si ninguna, la que menciona su número de
  paso.
- **Avisos de documentación** de `revisar_docs.py`.

Regla: solo lectura y rápido (menos de 0.5 s), porque corre al final de cada turno. Pruébalo con un
repo git temporal en `tests/` (ver `tests/test_estado_fichas.py`).

## 6. Paso 4: el panel

Ponlo en `.claude/skills/<proyecto>-fichas/`, porque Claude Code carga solo los plugins de la carpeta
`.claude/skills/<nombre>` del proyecto:

```
.claude-plugin/plugin.json   {"name", "version", "description", "types": "./types/index.d.ts"}
hooks/hooks.json             { "modules": ["./register.tsx"] }
hooks/register.tsx           el módulo
hooks/register.test.tsx      pruebas
types/index.d.ts             la forma del JSON + el contrato de $.state
```

Qué hace `register.tsx`:

- **`session.start`:** registra `/fichas`, abre el panel y refresca.
- **`turn.complete`:** refresca después de cada respuesta.
- **El refresco:** `$.process.run([venv/bin/python, scripts/estado_fichas.py, cwd])`, guarda el
  resultado en un `atom` y llama a `$.ui.status("T<n> · usadas/presupuesto · aprobada")`.
- **`ui.render` de `Pane`:** dibuja el panel.
- **`ui.render` de `AbovePrompt`:** muestra un aviso solo si falta `apruebo`, si se pasó el 80 % del
  presupuesto o si hay archivos fuera de Archivos.

Detalles que importan:

- **Cambia la etiqueta `shape` del atom** cuando cambie la forma del JSON. Si no, el panel lee datos
  viejos guardados.
- **Valida con `claude plugin validate <carpeta>`** y prueba con `claude plugin test <carpeta>`. En una
  sesión de VS Code remota, el binario está en
  `~/.vscode-server/extensions/anthropic.claude-code-*/resources/native-binary/claude`.
- **En las pruebas, simula `process.run`** para devolver un JSON fijo y comprueba el aviso al 85 % y su
  ausencia al 50 %.

## 7. Paso 5: documentación al día

`scripts/revisar_docs.py` no modifica nada y sale con 1 si hay avisos. Avisa de:

- enlaces relativos rotos;
- archivos de lectura que pasan su límite de líneas;
- commits que tocan código de producción sin su hash en el registro de cambios (una nota de "sin cambio
  de comportamiento" también cuenta como registrado);
- carpetas de resultados sin enlace;
- fichas terminadas en "Siguientes pasos" y fichas citadas que no existen.

`.claude/skills/actualizar-docs/SKILL.md` corre la revisión, corrige cada aviso con las reglas del
proyecto y revisa a mano lo que el script no ve: la fecha del estado, la tabla de requisitos y las
menciones viejas de fichas terminadas.

**Secuencia de cierre de una ficha:**

1. Estado ✅ y puerta de calidad sin errores.
2. Commit en la rama de tarea.
3. `git checkout <base> && git merge --ff-only <base>-T<n>`.
4. `git branch -d <base>-T<n>`.
5. Ya en la base, `/actualizar-docs` y su propio commit `docs:`. Se corre en la base porque en la rama
   de tarea el guard no deja tocar docs fuera de Archivos.

## 8. Adaptaciones según el proyecto

| Si el proyecto… | Adapta |
|---|---|
| Es una web o una API con CI | La puerta llama a los comandos del CI (`npm test`, `pytest`, `go test`); quita SLURM del panel y pon el estado de los últimos runs de CI (`gh run list`) |
| Es de ciencia de datos o ML en clúster | Conserva SLURM; protege `data/` y `models/` (no versionados, pero que sí se sobrescriben); exige en la ficha mover los datos viejos antes de regenerarlos, en lugar de sobrescribirlos |
| Tiene varios desarrolladores | Guarda las autorizaciones por persona (`git config user.email` en la clave) y usa ramas remotas; cambia `merge --ff-only` por un PR y deja el cierre en "PR abierto" |
| Ya usa issues o un tablero | Agrega a la ficha un campo `Issue` con el número; la instantánea lee su estado con `gh issue view`; no dupliques el estado en dos lugares |
| Es un monorepo | Una carpeta de fichas por paquete (`docs/specs/<paquete>/`); los patrones de Archivos relativos a la raíz; la puerta corre solo las pruebas del paquete tocado |
| No usa Python | Reescribe la instantánea y la revisión en el lenguaje del proyecto, pero mantén la salida JSON: el panel no cambia |
| Tiene documentación con otro formato (Docusaurus, MkDocs) | Cambia `LIMITES` y las rutas de `revisar_docs.py`; el registro de cambios puede ser el `CHANGELOG.md` existente |
| Es pequeño o de una sola persona | Empieza solo con fichas + panel + revisión de docs; agrega el guard cuando pasarse de alcance sea un problema real |

**Presupuestos:** calíbralos con las primeras 3 o 4 fichas. Aquí, las de herramientas usaron entre el
70 y el 98 % de lo previsto, y mover archivos al repo se subestimó varias veces.

## 9. Verificación y problemas conocidos

Checklist antes de dar el sistema por instalado:

- [ ] `pytest` pasa con las pruebas del guard, de la instantánea y de la revisión de docs.
- [ ] Un commit con un error de lint es rechazado por el pre-commit.
- [ ] En una rama `<base>-T<n>` sin `apruebo`, una escritura se bloquea con un motivo claro.
- [ ] `grep … 2>/dev/null` y un `git commit` con heredoc no se bloquean.
- [ ] Una sesión nueva abre el panel sola y `/fichas` lo reabre.
- [ ] `revisar_docs.py` termina con "Documentación al día."

Problemas conocidos:

- **Los archivos sueltos sin seguimiento cuentan para el presupuesto.** Bórralos o agrégalos a
  `.git/info/exclude`.
- **Una ruta de modelo con elección automática puede caer en silencio en una corrida desechable.** Fija
  la corrida en la configuración y pruébalo.
- **La copia de desarrollo de un mod en `dev-mods` es de esa sesión.** Muévela a `.claude/skills/` para
  que sea permanente.
