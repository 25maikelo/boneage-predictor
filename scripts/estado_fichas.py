"""Instantánea de solo lectura del estado de las fichas para el panel boneage-fichas (T18).

Junta las fichas de docs/specs/*/tasks.md, la ficha activa (alcance, presupuesto y aprobación con
las mismas funciones del task-guard), las ramas de tarea, las autorizaciones vigentes, los siguientes
pasos de docs/README.md, la actividad de la rama base y los trabajos de SLURM. Imprime un JSON.
No escribe nada.

  python scripts/estado_fichas.py [raíz del repo]
"""

import datetime as dt
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, ".claude", "hooks"))
import guardlib as g  # noqa: E402

ICONOS = {"✅": "hecha", "🔄": "en_curso", "⛔": "bloqueada", "⬜": "pendiente"}
FRASES = {
    "apruebo": "apruebo T{}",
    "ficha": "autorizo ficha T{}",
    "todas": "autorizo todas las fichas",
    "especificacion": "autorizo especificación",
}
FALLIDOS = ("FAILED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "CANCELLED", "PREEMPTED")


def leer_fichas(root):
    """[{n, titulo, fase, estado, detalle, depende, espera, lista}] y {n: campos de la ficha}."""
    fichas, cards = [], {}
    for path in sorted(glob.glob(os.path.join(root, "docs/specs/*/tasks.md"))):
        fase = ""
        with open(path, encoding="utf-8") as f:
            lineas = f.read().splitlines()
        for linea in lineas:
            m = re.match(r"^## (.+)", linea)
            if m:
                fase = m.group(1).strip()
            m = re.match(r"^### T(\d+) · (.+)", linea)
            if not m:
                continue
            n = int(m.group(1))
            card = cards[n] = g.find_card(root, n) or {}
            est = card.get("Estado", "")
            clave = next((v for k, v in ICONOS.items() if est.startswith(k)), "pendiente")
            detalle = est.split(":", 1)[1].strip() if ":" in est else ""
            deps = sorted({int(x) for x in re.findall(r"T(\d+)", detalle)}) if clave == "bloqueada" else []
            fichas.append(
                {
                    "n": n,
                    "titulo": m.group(2).strip(),
                    "fase": fase,
                    "estado": clave,
                    "detalle": detalle,
                    "depende": deps,
                }
            )
    hechas = {f["n"] for f in fichas if f["estado"] == "hecha"}
    for f in fichas:
        f["espera"] = [d for d in f["depende"] if d not in hechas]
        f["lista"] = f["estado"] == "pendiente" or (
            f["estado"] == "bloqueada" and bool(f["depende"]) and not f["espera"]
        )
    return fichas, cards


def ficha_activa(root, fichas, cards, store):
    """Alcance, presupuesto, aprobación y siguiente paso de la ficha de la rama actual, o None."""
    task = g.active_task(root)
    if not task:
        return None
    base, n = task
    rama = g.git(root, "rev-parse", "--abbrev-ref", "HEAD")
    card = cards.get(n) or g.find_card(root, n) or {}
    aprobada = g.authorized(store, "apruebo", n)
    usadas = g.used_lines(root, base)
    fuera = g.scope_violations(root, base, card) if card else []
    sin_commit = len([x for x in g.git(root, "status", "--porcelain").splitlines() if x.strip()])
    hecha = card.get("Estado", "").startswith("✅")
    if not card:
        paso, sig = 0, f"No existe la ficha T{n}: créala o cambia de rama"
    elif not aprobada:
        paso, sig = 0, f"Escribe «apruebo T{n}»"
    elif usadas == 0:
        paso, sig = 1, "Empezar a escribir dentro de Archivos"
    elif fuera:
        paso, sig = 2, "Hay archivos fuera de Archivos: revertirlos o corregir la ficha"
    elif not hecha:
        paso, sig = 2, f"Cumplir criterios y pruebas; luego marcar T{n} como ✅"
    elif sin_commit:
        paso, sig = 3, f"Commit en {rama}"
    else:
        paso, sig = 3, f"git checkout {base} && git merge --ff-only {rama}"
    return {
        "n": n,
        "titulo": next((f["titulo"] for f in fichas if f["n"] == n), ""),
        "base": base,
        "aprobada": aprobada,
        "usadas": usadas,
        "presupuesto": g.card_budget(card),
        "fuera": fuera,
        "sinCommit": sin_commit,
        "commits": int(g.git(root, "rev-list", "--count", f"{base}..HEAD") or 0),
        "paso": paso,
        "siguiente": sig,
    }


def ramas_de_tarea(root):
    ramas = []
    for nombre in g.git(root, "for-each-ref", "--format=%(refname:short)", "refs/heads").splitlines():
        m = re.match(r"^(.+)-T(\d+)$", nombre)
        if not m:
            continue
        r = subprocess.run(["git", "merge-base", "--is-ancestor", nombre, m.group(1)], cwd=root, capture_output=True)
        adelante = g.git(root, "rev-list", "--count", f"{m.group(1)}..{nombre}")
        ramas.append(
            {"nombre": nombre, "n": int(m.group(2)), "integrada": r.returncode == 0, "adelante": int(adelante or 0)}
        )
    return ramas


def autorizaciones(store, hechas, ahora=None):
    """Frases vigentes, sin las `apruebo` de fichas ya hechas; restanHoras None si no caducan."""
    ahora, caduca, out = ahora or time.time(), {k: e for _, k, e in g.PHRASES}, []
    for kind, entradas in store.items():
        for key, ts in entradas.items():
            if (kind == "apruebo" and key.isdigit() and int(key) in hechas) or not g.authorized(
                store, kind, key, ahora
            ):
                continue
            resta = round((g.TTL - (ahora - ts)) / 3600, 1) if caduca.get(kind) else None
            out.append({"frase": FRASES.get(kind, kind).format(key), "restanHoras": resta})
    return out


def siguientes_pasos(root):
    path = os.path.join(root, "docs", "README.md")
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        m = re.search(r"^## Siguientes pasos\s*\n(.*?)(?=^## |\Z)", f.read(), re.S | re.M)
    pasos = [re.match(r"\s*\d+\.\s+(.*)", x) for x in (m.group(1) if m else "").splitlines()]
    return [p.group(1).replace("**", "") for p in pasos if p]


def actividad(root, base, hoy):
    """Commits por día de los últimos 14 días (el último es hoy) y los 6 más recientes."""
    log = g.git(root, "log", base, "--since=15 days ago", "--date=format:%Y-%m-%d", "--format=%ad|%s")
    filas = [x.split("|", 1) for x in log.splitlines() if "|" in x]
    por_dia = [sum(1 for d, _ in filas if d == (hoy - dt.timedelta(days=i)).isoformat()) for i in range(13, -1, -1)]
    return por_dia, [{"fecha": d, "asunto": s} for d, s in filas[:6]]


# ---- SLURM ------------------------------------------------------------------------------------------


def leer_slurm(texto):
    """Filas `id|nombre|estado|duración|inicio` de squeue o sacct (-P) a [{id, nombre, estado, ...}]."""
    trabajos = []
    for linea in texto.splitlines():
        cols = [c.strip() for c in linea.split("|")]
        if len(cols) < 4 or not cols[0] or "." in cols[0]:
            continue
        estado = cols[2].split()[0] if cols[2] else ""
        trabajos.append(
            {
                "id": cols[0],
                "nombre": cols[1],
                "estado": estado,
                "duracion": cols[3],
                "inicio": cols[4] if len(cols) > 4 else "",
                "fallido": estado in FALLIDOS,
                "fichas": [],
            }
        )
    return trabajos


def nombres_slurm(root):
    """{nombre del trabajo: 'slurm/<archivo>.slurm'} según el `#SBATCH -J` o `--job-name` de cada script."""
    nombres = {}
    for path in sorted(glob.glob(os.path.join(root, "slurm", "*.slurm"))):
        rel = os.path.relpath(path, root)
        nombres[os.path.splitext(os.path.basename(path))[0]] = rel
        with open(path, encoding="utf-8", errors="replace") as f:
            m = re.search(r"^#SBATCH\s+(?:-J\s*|--job-name[= ])(\S+)", f.read(), re.M)
        if m:
            nombres[m.group(1)] = rel
    return nombres


def asociar(trabajos, nombres, fichas, cards):
    """Pone en cada trabajo las fichas cuyos Archivos incluyen su script; si ninguna, las no hechas
    que mencionan su número de paso (`04_…`)."""
    abiertas = {f["n"] for f in fichas if f["estado"] != "hecha"}
    for t in trabajos:
        script = nombres.get(t["nombre"])
        if not script:
            continue
        t["script"] = script
        t["fichas"] = sorted(n for n, c in cards.items() if g.matches(script, g.card_patterns(c)))
        prefijo = re.match(r"(\d+_)", os.path.basename(script))
        if not t["fichas"] and prefijo:
            t["fichas"] = sorted(
                n
                for n, c in cards.items()
                if n in abiertas and re.search(r"\b" + prefijo.group(1), " ".join(c.values()))
            )
    return trabajos


def trabajos_slurm(root, fichas, cards):
    """Trabajos en cola y de los últimos 3 días, o None si no hay SLURM."""
    if not (shutil.which("squeue") and shutil.which("sacct")):
        return None
    usuario = os.environ.get("USER", "")

    def correr(*cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=15).stdout
        except (OSError, subprocess.TimeoutExpired):
            return ""

    cola = leer_slurm(correr("squeue", "-u", usuario, "-h", "-o", "%i|%j|%T|%M|%S"))
    hechos = leer_slurm(
        correr("sacct", "-u", usuario, "-S", "now-3days", "-n", "-X", "-P", "-o", "JobID,JobName,State,Elapsed,Start")
    )
    en_cola = {t["id"] for t in cola}
    todos = cola + [t for t in reversed(hechos) if t["id"] not in en_cola]
    return asociar(todos[:12], nombres_slurm(root), fichas, cards)


def avisos_docs(root):
    """Avisos de scripts/revisar_docs.py (T20) para el panel; [] si no se puede revisar."""
    try:
        import revisar_docs  # noqa: PLC0415 (revisar_docs importa este módulo)

        return revisar_docs.revisar(root)
    except Exception:  # noqa: BLE001 (el panel no debe caer por la revisión de docs)
        return []


def aviso_respaldo(root):
    """Aviso de scripts/respaldo.py (T24) si la copia en Drive falló o se atrasó; None si va bien."""
    try:
        import respaldo  # noqa: PLC0415 (el panel no debe caer por el respaldo)

        return respaldo.aviso(root)
    except Exception as e:  # noqa: BLE001
        return f"no se pudo leer el estado de la copia: {e}"


def estado(root, hoy=None):
    fichas, cards = leer_fichas(root)
    store = g.load_store(root)
    task = g.active_task(root)
    por_dia, eventos = actividad(root, task[0] if task else "master", hoy or dt.date.today())
    return {
        "generado": dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "rama": g.git(root, "rev-parse", "--abbrev-ref", "HEAD"),
        "actual": ficha_activa(root, fichas, cards, store),
        "fichas": fichas,
        "ramas": ramas_de_tarea(root),
        "autorizaciones": autorizaciones(store, {f["n"] for f in fichas if f["estado"] == "hecha"}),
        "siguientes": siguientes_pasos(root),
        "commitsPorDia": por_dia,
        "eventos": eventos,
        "slurm": trabajos_slurm(root, fichas, cards),
        "docs": avisos_docs(root),
        "respaldo": aviso_respaldo(root),
    }


if __name__ == "__main__":
    print(json.dumps(estado(os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else ROOT), ensure_ascii=False))
