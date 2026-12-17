// La forma del JSON que imprime scripts/estado_fichas.py.
export type Ficha = {
  n: number
  titulo: string
  fase: string
  estado: 'hecha' | 'en_curso' | 'bloqueada' | 'pendiente'
  detalle: string
  depende: number[]
  espera: number[]
  lista: boolean
}

export type Rama = { nombre: string; n: number; integrada: boolean; adelante: number }

export type Actual = {
  n: number
  titulo: string
  base: string
  aprobada: boolean
  usadas: number
  presupuesto: number | null
  fuera: string[]
  sinCommit: number
  commits: number
  paso: number
  siguiente: string
}

export type Autorizacion = { frase: string; restanHoras: number | null }

export type Trabajo = {
  id: string
  nombre: string
  estado: string
  duracion: string
  inicio: string
  fallido: boolean
  fichas: number[]
  script?: string
}

export type Estado = {
  generado: string
  rama: string
  actual: Actual | null
  fichas: Ficha[]
  ramas: Rama[]
  autorizaciones: Autorizacion[]
  siguientes: string[]
  commitsPorDia: number[]
  eventos: { fecha: string; asunto: string }[]
  slurm: Trabajo[] | null
  docs: { tipo: string; archivo: string; detalle: string }[]
  respaldo?: string | null
}

declare module 'claude-code' {
  interface PluginState {
    'boneage-fichas': {
      estado: Shaped<Estado | null>
      error: Shaped<string>
      verTodas: Shaped<boolean>
    }
  }
}
