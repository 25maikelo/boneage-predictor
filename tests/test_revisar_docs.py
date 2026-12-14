"""Pruebas de scripts/revisar_docs.py (T20) sobre un repositorio git temporal."""
import os
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import revisar_docs as rd  # noqa: E402

TASKS = ("### T1 · Hecha\n\n| Campo | Valor |\n|---|---|\n| **Estado** | ✅ Terminada |\n\n"
         "### T2 · Abierta\n\n| Campo | Valor |\n|---|---|\n| **Estado** | ⬜ Pendiente |\n")
LIMPIO = {
    "docs/specs/x/tasks.md": TASKS,
    "docs/README.md": "# Docs\n\nVer [cambios](cambios.md).\n\n## Siguientes pasos\n\n1. **T2:** seguir.\n",
    "docs/experimentos.md": "| D01 | [diag](results/doctorado/diag/x.md) |\n",
    "docs/results/doctorado/diag/x.md": "evidencia\n",
    "README.md": "# Repo\n",
}


def sh(root, *cmd):
    return subprocess.run(cmd, cwd=root, check=True, capture_output=True, text=True).stdout.strip()


def commit(root, msg):
    sh(root, "git", "add", ".")
    sh(root, "git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", msg,
       "--date=2026-12-01T00:00:00")
    return sh(root, "git", "rev-parse", "--short=7", "HEAD")


@pytest.fixture
def repo(tmp_path):
    for rel, texto in {**LIMPIO, "src/a.py": "x = 1\n"}.items():
        os.makedirs(os.path.dirname(tmp_path / rel), exist_ok=True)
        (tmp_path / rel).write_text(texto, encoding="utf-8")
    sh(tmp_path, "git", "init", "-q")
    h = commit(tmp_path, "base")
    (tmp_path / "docs/cambios.md").write_text(f"| C01 | `{h}` |\n", encoding="utf-8")
    commit(tmp_path, "docs: cambios")
    return str(tmp_path)


def escribir(repo, rel, texto):
    os.makedirs(os.path.dirname(os.path.join(repo, rel)), exist_ok=True)
    with open(os.path.join(repo, rel), "w", encoding="utf-8") as f:
        f.write(texto)


def detalles(repo):
    return [x["detalle"] for x in rd.revisar(repo)]


def test_repositorio_limpio_sin_avisos(repo):
    assert rd.revisar(repo) == []


def test_cada_aviso_aparece(repo):
    escribir(repo, "src/a.py", "x = 2\n")
    h = commit(repo, "fix: cambia a")
    escribir(repo, "docs/README.md", "Ver [nada](nada.md). T9\n\n## Siguientes pasos\n\n1. **T1:** hecha.\n"
             + "relleno\n" * 40)
    escribir(repo, "docs/results/doctorado/nuevo/y.md", "z\n")
    d = detalles(repo)
    assert "enlace roto a nada.md" in d
    assert any(x.startswith("4") and "límite 40" in x for x in d)
    assert f"{h} sin registrar: fix: cambia a" in d
    assert "results/doctorado/nuevo/ sin enlace" in d
    assert "T9 citada pero no existe" in d
    assert "T1 está terminada y sigue en Siguientes pasos" in d


def test_hash_en_nota_de_sin_efecto_cuenta_como_registrado(repo):
    escribir(repo, "src/a.py", "x = 1  # comentario\n")
    h = commit(repo, "T11: lint")
    assert any("sin registrar" in x for x in detalles(repo))
    with open(os.path.join(repo, "docs/cambios.md"), "a", encoding="utf-8") as f:
        f.write(f"\nSin cambio de comportamiento: `{h}` (lint).\n")
    assert rd.revisar(repo) == []


def test_rango_de_fichas_en_readme(repo):
    escribir(repo, "docs/README.md", "Fichas T1–T3\n")
    assert detalles(repo) == ["T3 citada pero no existe"]


def test_rutas_inexistentes_en_docs(repo):
    escribir(repo, "docs/notas.md", "Ver `src/a.py`, `src/b.py`, `src/N/config.py` y `src/{x,y}.py`.\n")
    escribir(repo, "docs/specs/x/otra.md", "Crear `src/nuevo.py`.\n")
    commit(repo, "docs: notas")
    assert detalles(repo) == ["ruta inexistente: src/b.py (línea 1)"]


def test_rutas_inexistentes_en_docstrings(repo):
    escribir(repo, "src/p.py", '"""Paso.\n\nEntrada:  src/a.py\nSalida:   src/\n          salida_vieja/{x,y}/\n'
             '\nUso: otro/no/cuenta\n"""\n')
    commit(repo, "src: p")
    assert [x for x in detalles(repo) if "ruta" in x] == ["ruta inexistente en el docstring: salida_vieja/{x,y}/ (línea 5)"]


def test_data_y_models_solo_si_existe_la_carpeta(repo):
    escribir(repo, "docs/notas.md", "`data/images/raw/` y `models/x.h5`\n")
    commit(repo, "docs: notas")
    assert detalles(repo) == []
    os.makedirs(os.path.join(repo, "data", "images", "raw"))
    os.makedirs(os.path.join(repo, "models"))
    assert detalles(repo) == ["ruta inexistente: models/x.h5 (línea 1)"]
