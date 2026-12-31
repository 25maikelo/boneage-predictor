"""Puerta de calidad (T12), usada por el hook pre-commit de git y por el hook Stop de Claude.

  quality.py --staged   archivos del commit contra HEAD (pre-commit; salida 1 si falla)
  quality.py --stop     cambios de la rama de tarea contra su base (Stop; JSON por stdin, salida 2)

Revisa: ruff, el formato de ruff en src/, scripts/ y config/ (T15), check_project.py, que no aumente la duplicación (pylint) y, en --stop, además que
los archivos estén en la ficha, el presupuesto y la suite de pytest. Fuera de una rama de tarea,
--stop no revisa nada. Si Claude ya fue detenido una vez (stop_hook_active), informa sin bloquear
para no entrar en un ciclo.
"""
import json
import os
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import guardlib as g

CODE = ("src/", "scripts/", "config/")


def run(root, *cmd):
    r = subprocess.run(list(cmd), cwd=root, capture_output=True, text=True)
    return r.returncode, (r.stdout + r.stderr).strip()


def duplicates(root, py, tree=None):
    code, out = run(tree or root, py, "-m", "pylint", "--rcfile", os.path.join(root, "pyproject.toml"), *CODE)
    return len(re.findall(r"R0801", out))


def duplicates_at(root, py, rev):
    with tempfile.TemporaryDirectory() as tmp:
        archive = subprocess.run(["git", "archive", rev, *CODE], cwd=root, capture_output=True)
        subprocess.run(["tar", "-x", "-C", tmp], input=archive.stdout, check=True)
        return duplicates(root, py, tmp)


def gate(root, files, base, stop):
    py = os.path.join(root, "venv", "bin", "python")
    files = [f for f in files if os.path.exists(os.path.join(root, f))]
    pyfiles = [f for f in files if f.endswith(".py")]
    errors = []
    if pyfiles:
        code, out = run(root, py, "-m", "ruff", "check", "--quiet", *pyfiles)
        if code:
            errors.append("ruff:\n" + out)
    fmt = [f for f in pyfiles if f.startswith(CODE)]
    if fmt:  # T15: el código ya está formateado; se exige en cada archivo que cambie
        code, out = run(root, py, "-m", "ruff", "format", "--check", *fmt)
        if code:
            errors.append("formato (corrige con venv/bin/ruff format <archivo>):\n" + out)
    if files:
        code, out = run(root, py, "scripts/check_project.py", *files)
        if code:
            errors.append("check_project:\n" + out)
    if any(f.startswith(CODE) for f in pyfiles):
        before, after = duplicates_at(root, py, base), duplicates(root, py)
        if after > before:
            errors.append(f"duplicación: {before} → {after} bloques repetidos (pylint R0801)")
    if stop:
        task = g.active_task(root)
        card = g.find_card(root, task[1])
        outside = g.scope_violations(root, base, card)
        if outside:
            errors.append(f"fuera de los Archivos de T{task[1]}: " + ", ".join(outside))
        budget, used = g.card_budget(card), g.used_lines(root, base)
        if budget is not None and used > budget:
            errors.append(f"presupuesto de T{task[1]}: {used} > {budget} líneas")
        if os.path.isdir(os.path.join(root, "tests")) and pyfiles:
            code, out = run(root, py, "-m", "pytest", "-q")
            if code:
                errors.append("pytest:\n" + out[-2000:])
    return errors


def main(argv):
    if "--staged" in argv:
        root = g.repo_root(os.getcwd())
        files = g.git(root, "diff", "--cached", "--name-only", "--diff-filter=ACMR").splitlines()
        errors = gate(root, files, "HEAD", stop=False)
        for e in errors:
            print(e, file=sys.stderr)
        return 1 if errors else 0
    data = json.load(sys.stdin)
    root = g.repo_root(data.get("cwd") or os.getcwd())
    task = g.active_task(root) if root else None
    if not task or g.find_card(root, task[1]) is None:
        return 0
    errors = gate(root, g.changed_files(root, task[0]), task[0], stop=True)
    if not errors:
        return 0
    print(f"T{task[1]} no pasa la revisión de calidad:\n" + "\n".join(errors), file=sys.stderr)
    return 0 if data.get("stop_hook_active") else 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
