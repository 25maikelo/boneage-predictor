"""Comprueba que un formateo no cambia la lógica: el AST de cada .py cambiado es idéntico al de la base (T15).

Uso: venv/bin/python scripts/comparar_ast.py [base]   (por defecto, master). Sale con 1 si alguno difiere.
"""

import ast
import subprocess
import sys


def main(base="master"):
    archivos = subprocess.run(
        ["git", "diff", "--name-only", base, "--", "*.py"], capture_output=True, text=True, check=True
    ).stdout.split()
    distintos = []
    for ruta in archivos:
        try:
            antes = subprocess.run(["git", "show", f"{base}:{ruta}"], capture_output=True, text=True, check=True).stdout
        except subprocess.CalledProcessError:
            print(f"nuevo, sin comparar: {ruta}")
            continue
        with open(ruta, encoding="utf-8") as f:
            despues = f.read()
        if ast.dump(ast.parse(antes)) != ast.dump(ast.parse(despues)):
            distintos.append(ruta)
    print(f"{len(archivos)} archivos comparados; AST distinto en {len(distintos)}: {distintos}")
    return 1 if distintos else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
