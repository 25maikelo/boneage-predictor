import type { On } from 'claude-code'
import { expect, test } from 'claude-code/testing'
import type { Engine } from 'claude-code/testing'

import type { Actual, Estado } from '../types'

const BANDA = {
  plugin: 'boneage-fichas',
  component: 'AbovePrompt',
  props: {
    hasSurvey: false, isCollapsed: false, isWorking: false, maxRows: 3, bodyColumns: 100,
    scroll: { offset: 0, bodyRows: 3 }, view: {},
  },
} as const

function instantanea(usadas: number, aprobada = true): Estado {
  const actual: Actual = {
    n: 18, titulo: 'Panel', base: 'master', aprobada, usadas, presupuesto: 100, fuera: [],
    sinCommit: 0, commits: 1, paso: 2, siguiente: 'seguir',
  }
  return {
    generado: '2026-12-14 12:00', rama: 'master-T18', actual, fichas: [], ramas: [], autorizaciones: [],
    siguientes: [], commitsPorDia: [], eventos: [], slurm: null, docs: [],
  }
}

async function preparar($: Engine, on: On, datos: Estado, estados: (string | undefined)[]) {
  // Nada hay debajo del mod: cada hook hace de motor. El script responde con `datos`.
  on('command.register', () => ({ value: { command: 'fichas' } }))
  on('ui.open', () => ({ value: { isPlaced: true } }))
  on('session.cwd', () => ({ value: '/repo' }))
  on('process.run', () => ({
    value: { exitCode: 0, stdout: JSON.stringify(datos), stderr: '', isStdoutTruncated: false, isStderrTruncated: false },
  }))
  on('ui.status', (_, e) => {
    estados.push(e.text)
    return { value: undefined }
  })
  on('command.run', () => ({ text: '' }))
  // `/fichas` refresca y espera: el resto de los campos de la llamada no le importan al mod.
  await $.command.run({ command: 'fichas', args: '' } as Parameters<Engine['command']['run']>[0])
}

test('el aviso aparece al 85 % del presupuesto y la barra de estado lo resume', async ($, on) => {
  const estados: (string | undefined)[] = []
  await preparar($, on, instantanea(85), estados)

  const ui = await $.ui.mount({ ...BANDA, surface: 'terminal' })
  const fila = await ui.find({ type: 'Text', text: /85 %/ })
  expect(fila?.text).toContain('T18 usa 85/100 líneas (85 %)')
  await ui.unmount()
  expect(estados.at(-1)).toBe('T18 · 85/100 · aprobada')
})

test('al 50 % y con aprobación no hay aviso', async ($, on) => {
  const estados: (string | undefined)[] = []
  await preparar($, on, instantanea(50), estados)

  const ui = await $.ui.mount({ ...BANDA, surface: 'terminal' })
  expect(await ui.find({ type: 'Text', text: /⚠/ })).toBeUndefined()
  await ui.unmount()
  expect(estados.at(-1)).toBe('T18 · 50/100 · aprobada')
})

test('sin «apruebo» el aviso lo dice aunque el presupuesto vaya bien', async ($, on) => {
  const estados: (string | undefined)[] = []
  await preparar($, on, instantanea(10, false), estados)

  const ui = await $.ui.mount({ ...BANDA, surface: 'terminal' })
  const fila = await ui.find({ type: 'Text', text: /apruebo T18/ })
  expect(fila?.text).toContain('Falta «apruebo T18»')
  await ui.unmount()
  expect(estados.at(-1)).toBe('T18 · 10/100 · sin apruebo')
})
