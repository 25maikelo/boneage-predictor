"""Hook PostToolUse (T12): revisa con ruff y check_project.py el .py recién editado; en src/, scripts/
y config/, también su formato (T15).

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
    cmds = [[py, "-m", "ruff", "check", "--quiet", rel], [py, "scripts/check_project.py", rel]]
    if rel.startswith(("src/", "scripts/", "config/")):  # T15: formato exigido donde ya se aplicó
        cmds.append([py, "-m", "ruff", "format", "--check", rel])
    for cmd in cmds:
        r = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
        if r.returncode != 0:
            out.append((r.stdout + r.stderr).strip())
    if out:
        print("Revisión de calidad:\n" + "\n".join(out), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
