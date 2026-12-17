import { atom, read, update } from 'claude-code'
import type { EngineInterface, Register } from 'claude-code'

import type { Actual, Estado, Ficha, Trabajo } from '../types'

const PANE = 'boneage-fichas'
const TITULO = 'Fichas · boneage'
const SCRIPT = 'scripts/estado_fichas.py'

// Cambia la etiqueta de `shape` si cambia la forma de Estado: descarta lo guardado por una versión anterior.
const estado = atom({ plugin: 'boneage-fichas', key: 'estado' } as const, null, { shape: 'estado-3' })
const error = atom({ plugin: 'boneage-fichas', key: 'error' } as const, '', { shape: 'error-1' })
const verTodas = atom({ plugin: 'boneage-fichas', key: 'verTodas' } as const, false, { shape: 'ver-1' })

const ICONO: Record<Ficha['estado'], string> = { hecha: '✓', en_curso: '●', bloqueada: '⛔', pendiente: '○' }
const COLOR: Record<Ficha['estado'], string> = {
  hecha: 'success', en_curso: 'suggestion', bloqueada: 'warning', pendiente: 'text',
}
const PASOS = ['aprobación', 'código', 'revisión', 'integrar']
const BARRAS = '▁▂▃▄▅▆▇█'

/** Lo que el aviso sobre el prompt debe decir de la ficha activa, o null si todo va bien. */
function aviso(a: Actual | null): string | null {
  if (!a) return null
  const partes: string[] = []
  if (!a.aprobada) partes.push(`Falta «apruebo T${a.n}»: el task-guard bloqueará cada escritura`)
  if (a.presupuesto && a.usadas >= 0.8 * a.presupuesto) {
    const pct = Math.round((100 * a.usadas) / a.presupuesto)
    partes.push(`T${a.n} usa ${a.usadas}/${a.presupuesto} líneas (${pct} %): cerrar o ampliar con «autorizo ficha T${a.n}»`)
  }
  if (a.fuera.length > 0) partes.push(`Fuera de Archivos: ${a.fuera.join(', ')}; revertir o corregir la ficha`)
  return partes.length > 0 ? partes.join(' · ') : null
}

function textoEstado(a: Actual | null): string | undefined {
  if (!a) return undefined
  const usadas = a.presupuesto ? `${a.usadas}/${a.presupuesto}` : `${a.usadas}`
  return `T${a.n} · ${usadas} · ${a.aprobada ? 'aprobada' : 'sin apruebo'}`
}

async function refrescar($: EngineInterface): Promise<void> {
  const cwd = await $.session.cwd()
  let salida: { exitCode: number; stdout: string; stderr: string } | undefined
  for (const py of [`${cwd}/venv/bin/python`, 'python3']) {
    try {
      salida = await $.process.run([py, `${cwd}/${SCRIPT}`, cwd], { cwd, timeoutMs: 30000 })
      break
    } catch {
      // Ese intérprete no existe: probar el siguiente.
    }
  }
  if (!salida || salida.exitCode !== 0) {
    const ultima = (salida?.stderr ?? 'no hay Python').trim().split('\n').pop() ?? ''
    await update($, error, () => `No se pudo leer el estado: ${ultima}`)
    return
  }
  try {
    const datos = JSON.parse(salida.stdout) as Estado
    await update($, estado, () => datos)
    await update($, error, () => '')
    $.ui.status(textoEstado(datos.actual))
  } catch {
    await update($, error, () => 'La instantánea no devolvió un JSON válido.')
  }
}

function barra(usadas: number, total: number | null, ancho = 20): string {
  if (!total) return `${usadas} líneas`
  const llenas = Math.min(ancho, Math.round((usadas / total) * ancho))
  return `${'█'.repeat(llenas)}${'░'.repeat(ancho - llenas)} ${usadas}/${total}`
}

function chispa(dias: number[]): string {
  const max = Math.max(1, ...dias)
  return dias.map(n => (n === 0 ? '·' : BARRAS[Math.min(7, Math.ceil((n / max) * 7))])).join('')
}

function colorTrabajo(t: Trabajo): string {
  if (t.fallido) return 'error'
  if (t.estado === 'RUNNING') return 'suggestion'
  if (t.estado === 'COMPLETED') return 'success'
  return 'inactive'
}

export const register: Register = on => {
  on('session.start', async ($, e, next) => {
    await $.command.register({ name: 'fichas', description: 'Abre el panel de fichas de boneage-predictor' })
    void $.ui.open({ id: PANE, title: TITULO })
    void refrescar($)

    return next(e)
  })

  on('command.run', { command: 'fichas' }, async $ => {
    await $.ui.open({ id: PANE, title: TITULO })
    await refrescar($)

    return { text: 'Panel de fichas abierto.' }
  })

  on('turn.complete', async ($, e, next) => {
    const r = await next(e)
    void refrescar($)

    return r
  })

  on('ui.render', { component: 'AbovePrompt' }, async ($, e, next) => {
    const s = await read($, estado)
    const texto = e.props.hasSurvey ? null : aviso(s?.actual ?? null)
    if (!texto) {
      return next(e)
    }
    const { Text } = $.ui.resolve(e)

    return (
      <Text color="warning" wrap="truncate-end">
        ⚠ {texto}
      </Text>
    )
  })

  on('ui.render', { component: 'Pane', requestId: PANE }, async ($, e) => {
    const { Box, Text, Button } = $.ui.resolve(e)
    const s = await read($, estado)
    const err = await read($, error)
    const todas = await read($, verTodas)

    if (!s) {
      return (
        <Box flexDirection="column">
          <Text dimColor>{err || 'Leyendo el estado del proyecto…'}</Text>
          <Button key="actualizar" label="Actualizar" onPress={() => refrescar($)} />
        </Box>
      )
    }

    const a = s.actual
    const visibles = s.fichas.filter(f => todas || f.estado !== 'hecha')
    const hechas = s.fichas.filter(f => f.estado === 'hecha').length
    const listas = s.fichas.filter(f => f.lista).map(f => `T${f.n}`)

    return (
      <Box flexDirection="column" gap={1}>
        <Box flexDirection="row" justifyContent="space-between">
          <Text>
            <Text bold>{s.rama}</Text>
            <Text dimColor> · {s.generado}</Text>
          </Text>
          <Button key="actualizar" label="Actualizar" hotkey="r" plain dimColor onPress={() => refrescar($)} />
        </Box>
        {err !== '' && <Text color="error">{err}</Text>}

        {a ? (
          <Box flexDirection="column" borderStyle="round" paddingX={1}>
            <Text bold>T{a.n} · {a.titulo}</Text>
            <Text>
              {PASOS.map((p, i) => (
                <Text color={i < a.paso ? 'success' : i === a.paso ? 'suggestion' : 'inactive'}>
                  {i < a.paso ? '✓' : i === a.paso ? '▶' : '·'} {p}{i < PASOS.length - 1 ? '  ' : ''}
                </Text>
              ))}
            </Text>
            <Text color={a.presupuesto !== null && a.usadas > a.presupuesto ? 'error' : 'text'}>
              Presupuesto {barra(a.usadas, a.presupuesto)}
            </Text>
            <Text color={a.aprobada ? 'success' : 'warning'}>
              {a.aprobada ? 'Aprobada' : 'Sin «apruebo»'}
              <Text dimColor> · {a.commits} commits sobre {a.base} · {a.sinCommit} sin commit</Text>
            </Text>
            {a.fuera.length > 0 && <Text color="error">Fuera de Archivos: {a.fuera.join(', ')}</Text>}
            <Text>
              <Text dimColor>Siguiente: </Text>
              {a.siguiente}
            </Text>
          </Box>
        ) : (
          <Text dimColor>Sin ficha activa (las ramas de tarea se llaman {'<base>'}-T{'<n>'}).</Text>
        )}

        {s.siguientes.length > 0 && (
          <Box flexDirection="column">
            <Text bold>Siguientes pasos</Text>
            {s.siguientes.map((x, i) => (
              <Text wrap="truncate-end">
                {i + 1}. {x}
              </Text>
            ))}
          </Box>
        )}

        <Box flexDirection="column">
          <Box flexDirection="row" justifyContent="space-between">
            <Text>
              <Text bold>Fichas</Text>
              <Text dimColor>
                {' '}
                · {hechas}/{s.fichas.length} hechas · listas: {listas.join(' ') || '—'}
              </Text>
            </Text>
            <Button
              key="ver-todas"
              label={todas ? 'Ocultar hechas' : 'Ver todas'}
              hotkey="t"
              plain
              dimColor
              onPress={() => update($, verTodas, v => !v)}
            />
          </Box>
          {visibles.map(f => (
            <Text wrap="truncate-end">
              <Text color={COLOR[f.estado]}>{ICONO[f.estado]} T{f.n}</Text> {f.titulo}
              {f.espera.length > 0 && <Text dimColor> · espera {f.espera.map(d => `T${d}`).join(', ')}</Text>}
              {f.estado === 'bloqueada' && f.depende.length === 0 && <Text dimColor> · {f.detalle}</Text>}
              {f.lista && <Text color="success"> · lista</Text>}
            </Text>
          ))}
        </Box>

        {s.slurm !== null && (
          <Box flexDirection="column">
            <Text>
              <Text bold>SLURM</Text>
              <Text dimColor> · en cola y últimos 3 días</Text>
            </Text>
            {s.slurm.length === 0 && <Text dimColor>Sin trabajos.</Text>}
            {s.slurm.map(t => (
              <Text wrap="truncate-end">
                <Text color={colorTrabajo(t)}>
                  {t.fallido ? '✗' : t.estado === 'COMPLETED' ? '✓' : '●'} {t.estado}
                </Text>{' '}
                {t.id} {t.nombre}
                <Text dimColor> · {t.duracion}</Text>
                {t.fichas.length > 0 && <Text> → {t.fichas.map(n => `T${n}`).join(', ')}</Text>}
              </Text>
            ))}
          </Box>
        )}

        <Box flexDirection="column">
          <Text>
            <Text bold>Documentación</Text>
            <Text color={s.docs.length > 0 ? 'warning' : 'success'}>
              {s.docs.length > 0 ? ` · ${s.docs.length} avisos: corre /actualizar-docs` : ' · al día'}
            </Text>
          </Text>
          {s.docs.slice(0, 3).map(d => (
            <Text wrap="truncate-end" dimColor>
              {d.archivo}: {d.detalle}
            </Text>
          ))}
        </Box>

        {s.respaldo && (
          <Text color="warning">
            <Text bold>⚠ Copia en Drive</Text> · {s.respaldo}
          </Text>
        )}

        {s.autorizaciones.length > 0 && (
          <Box flexDirection="column">
            <Text bold>Autorizaciones vigentes</Text>
            {s.autorizaciones.map(x => (
              <Text>
                «{x.frase}»
                <Text dimColor>{x.restanHoras === null ? ' · sin caducidad' : ` · ${x.restanHoras} h`}</Text>
              </Text>
            ))}
          </Box>
        )}

        {s.ramas.length > 0 && (
          <Box flexDirection="column">
            <Text bold>Ramas de tarea</Text>
            {s.ramas.map(r => (
              <Text>
                {r.nombre}
                <Text color={r.integrada ? 'success' : 'warning'}>
                  {r.integrada ? ' · integrada, se puede borrar' : ` · ${r.adelante} commits sin integrar`}
                </Text>
              </Text>
            ))}
          </Box>
        )}

        <Box flexDirection="column">
          <Text>
            <Text bold>Actividad</Text>
            <Text dimColor> · commits por día, 14 días </Text>
            {chispa(s.commitsPorDia)}
          </Text>
          {s.eventos.map(ev => (
            <Text wrap="truncate-end">
              <Text dimColor>{ev.fecha.slice(5)}</Text> {ev.asunto}
            </Text>
          ))}
        </Box>
      </Box>
    )
  })
}
