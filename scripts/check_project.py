"""Reglas propias del proyecto que ruff no cubre (ficha T11).

Uso:
    python scripts/check_project.py              # todos los .py versionados de src/, scripts/, config/
    python scripts/check_project.py ARCHIVO...   # solo esos archivos (lo usa el hook de pre-commit)

Reglas:
  ruta-absoluta   Ninguna ruta absoluta (/lustre, /home, /tmp, C:\\) en el código: usar config/paths.py.
  random-state    train_test_split() y DataFrame.sample() llevan random_state (reproducibilidad).
  param-preproc   Los parámetros de config/preprocessing.py no se redefinen en otro archivo,
                  y cv2.createCLAHE no recibe clipLimit/tileGridSize literales.
  archivo         No se versiona nada de data/ ni models/, ni archivos de más de 5 MB fuera de la
                  lista permitida. Solo se evalúa sobre los archivos indicados explícitamente.

Excepción explícita: un comentario `# check: ignore[regla] motivo` en la línea señalada la omite.
El motivo es obligatorio; sin él la excepción no cuenta.
"""

import ast
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE_DIRS = ("src/", "scripts/", "config/")
PREPROC_CONFIG = "config/preprocessing.py"
MAX_BYTES = 5 * 1024 * 1024
LARGE_ALLOWED = (
    re.compile(r"^results/02_articulo/[^/]+\.pdf$"),
    re.compile(r"^models/hand-detector/hand_detector_experiments\.pdf$"),
)
ABS_PATH = re.compile(r"^(/lustre/|/home/|/tmp/|/scratch/|[A-Za-z]:\\)")
IGNORE = re.compile(r"#\s*check:\s*ignore\[([a-z-]+)\]\s*(\S.*)?$")


def _ignored(lines, line, rule):
    if not 1 <= line <= len(lines):
        return False
    m = IGNORE.search(lines[line - 1])
    return bool(m and m.group(1) == rule and m.group(2))


def _preproc_names():
    path = os.path.join(ROOT, PREPROC_CONFIG)
    if not os.path.exists(path):
        return set()
    with open(path, encoding="utf-8") as f:
        tree = ast.parse(f.read())
    return {t.id for n in tree.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}


def _docstring_nodes(tree):
    nodes = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.body:
            first = n.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                nodes.add(id(first.value))
    return nodes


def check_python(rel, source, preproc_names):
    """Devuelve una lista de (línea, regla, mensaje) para un archivo de código."""
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        return [(e.lineno or 0, "sintaxis", str(e))]
    out = []
    docstrings = _docstring_nodes(tree)
    for n in ast.walk(tree):
        is_code_str = isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docstrings
        if is_code_str and ABS_PATH.match(n.value):
            out.append((n.lineno, "ruta-absoluta", f"{n.value!r}: usar config/paths.py"))
        if isinstance(n, ast.Call):
            func = n.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            kw = {k.arg for k in n.keywords}
            is_random_module = isinstance(func, ast.Attribute) and getattr(func.value, "id", "") == "random"
            if name in ("train_test_split", "sample") and not is_random_module and "random_state" not in kw:
                out.append((n.lineno, "random-state", f"{name}() sin random_state"))
            if name == "createCLAHE":
                literal = [k.arg for k in n.keywords if isinstance(k.value, (ast.Constant, ast.Tuple))]
                if literal or any(isinstance(a, (ast.Constant, ast.Tuple)) for a in n.args):
                    out.append(
                        (n.lineno, "param-preproc", "createCLAHE con valores literales: usar config/preprocessing.py")
                    )
    if rel != PREPROC_CONFIG:
        for n in tree.body:
            if isinstance(n, ast.Assign):
                for t in n.targets:
                    if isinstance(t, ast.Name) and t.id in preproc_names:
                        out.append((n.lineno, "param-preproc", f"{t.id} se redefine: vive en {PREPROC_CONFIG}"))
    lines = source.splitlines()
    return [p for p in out if not _ignored(lines, p[0], p[1])]


def check_file_rules(rel):
    out = []
    if rel.startswith(("data/", "models/")) and not any(p.match(rel) for p in LARGE_ALLOWED):
        out.append((0, "archivo", "data/ y models/ no se versionan"))
    path = os.path.join(ROOT, rel)
    if os.path.isfile(path) and os.path.getsize(path) > MAX_BYTES and not any(p.match(rel) for p in LARGE_ALLOWED):
        out.append((0, "archivo", f"{os.path.getsize(path) / 2**20:.1f} MB > 5 MB"))
    return out


def tracked_code_files():
    res = subprocess.run(["git", "ls-files", *CODE_DIRS], cwd=ROOT, capture_output=True, text=True, check=True)
    return [f for f in res.stdout.splitlines() if f.endswith(".py")]


def main(argv):
    explicit = [os.path.relpath(os.path.abspath(a), ROOT) for a in argv]
    files = explicit or tracked_code_files()
    preproc_names = _preproc_names()
    problems = []
    for rel in files:
        if explicit:
            problems += [(rel, *p) for p in check_file_rules(rel)]
        path = os.path.join(ROOT, rel)
        if rel.endswith(".py") and rel.startswith(CODE_DIRS) and os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                source = f.read()
            problems += [(rel, *p) for p in check_python(rel, source, preproc_names)]
    for rel, line, rule, msg in problems:
        print(f"{rel}:{line}: [{rule}] {msg}")
    if problems:
        print(f"{len(problems)} problema(s)")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
