"""Hook PostToolUse (T12): revisa con ruff y check_project.py el .py recién editado.

Salida 2 = hay errores; se devuelven a Claude para que los corrija.
"""
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import guardlib as g


def main():
    data = json.load(sys.stdin)
    root = g.repo_root(data.get("cwd") or os.getcwd())
    path = data.get("tool_input", {}).get("file_path", "")
    if not root or not path.endswith(".py") or not os.path.isfile(path):
        return 0
    rel = os.path.relpath(os.path.abspath(path), root)
    if rel.startswith(".."):
        return 0
    py = os.path.join(root, "venv", "bin", "python")
    out = []
    for cmd in ([py, "-m", "ruff", "check", "--quiet", rel], [py, "scripts/check_project.py", rel]):
        r = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
        if r.returncode != 0:
            out.append((r.stdout + r.stderr).strip())
    if out:
        print("Revisión de calidad:\n" + "\n".join(out), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
