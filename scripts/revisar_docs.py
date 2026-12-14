"""Revisión de solo lectura de la documentación (T20): dice qué está desactualizado, no lo corrige.

Avisa de enlaces relativos rotos, archivos de lectura que pasan su límite de líneas (T10), commits de
código (`src/`, `config/`) cuyo hash no aparece en docs/cambios.md, carpetas de resultados del
doctorado sin enlace desde docs/experimentos.md, fichas terminadas que siguen en "Siguientes pasos"
del README, fichas citadas en el README que no existen y rutas citadas que no existen (en los .md y en
las líneas Entrada:/Salida: de los docstrings de src/, T21). La skill actualizar-docs lo corrige.

  python scripts/revisar_docs.py [--json] [raíz]     sale con 1 si hay avisos
"""
import ast
import glob
import json
import os
import re
import subprocess
import sys

DESDE = "2026-10-11"
LIMITES = {"docs/README.md": 40, "docs/experimentos.md": 80, "docs/cambios.md": 30}
ENLACE = re.compile(r"\]\(([^)\s]+)\)")


def _leer(root, rel):
    try:
        with open(os.path.join(root, rel), encoding="utf-8") as f:
            return f.read()
    except OSError:
        return ""


def enlaces_rotos(root):
    archivos = sorted(glob.glob(os.path.join(root, "docs", "**", "*.md"), recursive=True))
    avisos = []
    for path in archivos + [os.path.join(root, "README.md")]:
        rel = os.path.relpath(path, root)
        for destino in ENLACE.findall(_leer(root, rel)):
            ruta = destino.split("#")[0]
            if not ruta or re.match(r"^[a-z]+:", ruta):
                continue
            if not os.path.exists(os.path.normpath(os.path.join(os.path.dirname(path), ruta))):
                avisos.append(("enlace", rel, f"enlace roto a {destino}"))
    return avisos


def largos(root):
    avisos = []
    for rel, limite in LIMITES.items():
        n = len(_leer(root, rel).splitlines())
        if n > limite:
            avisos.append(("largo", rel, f"{n} líneas (límite {limite})"))
    return avisos


def commits_sin_fila(root):
    """Commits de código sin su hash en cambios.md (como fila C## o en la nota de sin efecto)."""
    out = subprocess.run(["git", "log", f"--since={DESDE}", "--abbrev=7", "--format=%h|%s", "--", "src", "config"],
                         cwd=root, capture_output=True, text=True).stdout
    cambios = _leer(root, "docs/cambios.md")
    return [("cambio", "docs/cambios.md", f"{h} sin registrar: {s}")
            for h, s in (x.split("|", 1) for x in out.splitlines() if "|" in x) if h not in cambios]


def resultados_sin_enlace(root):
    texto = _leer(root, "docs/experimentos.md")
    carpetas = sorted(glob.glob(os.path.join(root, "docs", "results", "doctorado", "*", "")))
    return [("resultado", "docs/experimentos.md", f"results/doctorado/{os.path.basename(c[:-1])}/ sin enlace")
            for c in carpetas if f"results/doctorado/{os.path.basename(c[:-1])}/" not in texto]


def fichas_del_readme(root, fichas):
    """Fichas citadas en docs/README.md que no existen, y terminadas que siguen en Siguientes pasos."""
    texto, estado = _leer(root, "docs/README.md"), {f["n"]: f["estado"] for f in fichas}
    citadas = set()
    for a, b in re.findall(r"\bT(\d+)(?:[–-]T(\d+))?\b", texto):
        citadas.update(range(int(a), int(b or a) + 1))
    avisos = [("ficha", "docs/README.md", f"T{n} citada pero no existe") for n in sorted(citadas - set(estado))]
    m = re.search(r"^## Siguientes pasos\s*\n(.*?)(?=^## |\Z)", texto, re.S | re.M)
    for n in sorted({int(x) for x in re.findall(r"\bT(\d+)\b", m.group(1) if m else "")}):
        if estado.get(n) == "hecha":
            avisos.append(("ficha", "docs/README.md", f"T{n} está terminada y sigue en Siguientes pasos"))
    return avisos


PREFIJOS = ("src/", "config/", "scripts/", "slurm/", "tests/", "docs/", "experiments/", ".claude/", ".githooks/",
            "data/", "models/")
MARCADOR = re.compile(r"[<>{}*$]|^(N|NN|N\d)$|_NN$")


def _rutas_git(root):
    archivos = subprocess.run(["git", "ls-files"], cwd=root, capture_output=True, text=True).stdout.split()
    return set(archivos) | {a[:i] for a in archivos for i, c in enumerate(a) if c == "/"}


def _existe(root, ruta, git):
    """Comprueba la ruta hasta su primer marcador (`N`, `{a,b}`, `<x>`…); data/ y models/ van al disco."""
    partes = []
    for p in ruta.removeprefix("./").strip("/").split("/"):
        if MARCADOR.search(p):
            break
        partes.append(p)
    if not partes:
        return True
    rel = "/".join(partes)
    if partes[0] in ("data", "models"):
        return not os.path.isdir(os.path.join(root, partes[0])) or os.path.exists(os.path.join(root, rel))
    return rel in git


def _docstring_rutas(texto):
    """(línea, ruta) de las líneas Entrada:/Salida: (y sus continuaciones) del docstring del módulo."""
    try:
        cuerpo = ast.parse(texto).body
    except SyntaxError:
        return []
    if not cuerpo or not isinstance(getattr(cuerpo[0], "value", None), ast.Constant):
        return []
    doc = cuerpo[0].value.value if isinstance(cuerpo[0].value.value, str) else ""
    salida, activo = [], False
    for i, linea in enumerate(doc.splitlines(), cuerpo[0].lineno):
        etiqueta = re.match(r"(Entrada|Salida):", linea)
        activo = bool(etiqueta) or (activo and linea[:1].isspace() and linea.strip() != "")
        if activo:
            salida += [(i, r) for r in re.findall(r"[\w.{},-]*/[\w./{},-]*", linea[etiqueta.end() if etiqueta else 0:])]
    return salida


def rutas_inexistentes(root):
    git, avisos = _rutas_git(root), []
    docs = [p for p in glob.glob(os.path.join(root, "docs", "**", "*.md"), recursive=True)
            if not re.search(r"^docs/(results|specs)/", os.path.relpath(p, root))]
    for path in sorted(docs) + [os.path.join(root, "README.md")]:
        rel = os.path.relpath(path, root)
        for i, linea in enumerate(_leer(root, rel).splitlines(), 1):
            for ruta in re.findall(r"`([^`\s]+)`", linea):
                ruta = ruta.split(":")[0]
                if ruta.removeprefix("./").startswith(PREFIJOS) and not _existe(root, ruta, git):
                    avisos.append(("ruta", rel, f"ruta inexistente: {ruta} (línea {i})"))
    for path in sorted(glob.glob(os.path.join(root, "src", "**", "*.py"), recursive=True)):
        rel = os.path.relpath(path, root)
        for i, ruta in _docstring_rutas(_leer(root, rel)):
            if not _existe(root, ruta, git):
                avisos.append(("ruta", rel, f"ruta inexistente en el docstring: {ruta} (línea {i})"))
    return avisos


def revisar(root):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import estado_fichas  # noqa: PLC0415 (evita la importación circular con estado_fichas)

    fichas, _ = estado_fichas.leer_fichas(root)
    avisos = (enlaces_rotos(root) + largos(root) + commits_sin_fila(root) + resultados_sin_enlace(root)
              + fichas_del_readme(root, fichas) + rutas_inexistentes(root))
    return [{"tipo": t, "archivo": a, "detalle": d} for t, a, d in avisos]


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--json"]
    avisos = revisar(os.path.abspath(args[0]) if args else os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if "--json" in sys.argv:
        print(json.dumps(avisos, ensure_ascii=False))
    else:
        for x in avisos:
            print(f"{x['archivo']}: {x['detalle']}")
        print(f"{len(avisos)} avisos" if avisos else "Documentación al día.")
    sys.exit(1 if avisos else 0)
