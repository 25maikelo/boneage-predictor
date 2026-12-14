"""Pruebas de scripts/estado_fichas.py (T18) sobre un repositorio git temporal."""
import json
import os
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import estado_fichas as ef  # noqa: E402

FILA = "| **{}** | {} |\n"
TASKS = "## Fase 1. Primera\n\n" + "".join(
    f"### T{n} · {titulo}\n\n| Campo | Valor |\n|---|---|\n" + FILA.format("Estado", est)
    + FILA.format("Presupuesto", "10 líneas") + FILA.format("Archivos", arch) + extra + "\n"
    for n, titulo, est, arch, extra in [
        (1, "Segmentar", "⬜ Pendiente", "`src/a.py`, `slurm/04_segment.slurm`", ""),
        (2, "Entrenar", "⛔ Bloqueada: espera T1", "`src/b.py`", FILA.format("Pruebas", "Correr `05_x.py`")),
        (3, "Hecha", "✅ Terminada", "`src/c.py`", "")])
SQUEUE = "900|boneage_04_segment|RUNNING|1:02:03|2026-12-14T10:00\n"
SACCT = ("880|boneage_05|COMPLETED|00:05:00|2026-12-13T09:00\n880.batch|batch|COMPLETED|00:05:00|x\n"
         "881|test_gpu|FAILED|00:00:03|x\n882|otro|CANCELLED by 123|00:00:01|x\n")


def sh(root, *cmd):
    subprocess.run(cmd, cwd=root, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    archivos = {"docs/specs/x/tasks.md": TASKS, "src/a.py": "x = 1\n",
                "docs/README.md": "## Siguientes pasos\n\n1. **T1:** segmentar.\n2. **T2:** entrenar.\n",
                "slurm/04_segment.slurm": "#SBATCH -J boneage_04_segment\n",
                "slurm/05_dataset.slurm": "#SBATCH --job-name=boneage_05\n"}
    for rel, texto in archivos.items():
        os.makedirs(os.path.dirname(tmp_path / rel), exist_ok=True)
        (tmp_path / rel).write_text(texto, encoding="utf-8")
    sh(tmp_path, "git", "init", "-q")
    sh(tmp_path, "git", "symbolic-ref", "HEAD", "refs/heads/master")
    sh(tmp_path, "git", "add", ".")
    sh(tmp_path, "git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "T3: base")
    monkeypatch.setattr(ef.shutil, "which", lambda _: None)  # sin SLURM real en las pruebas
    return str(tmp_path)


def test_fichas_siguientes_y_actividad(repo):
    datos = ef.estado(repo)
    json.dumps(datos)
    f = {x["n"]: x for x in datos["fichas"]}
    assert [f[n]["estado"] for n in (1, 2, 3)] == ["pendiente", "bloqueada", "hecha"]
    assert f[2]["espera"] == [1] and not f[2]["lista"] and f[1]["lista"] and f[1]["fase"] == "Fase 1. Primera"
    assert datos["siguientes"] == ["T1: segmentar.", "T2: entrenar."]
    assert datos["actual"] is None and datos["slurm"] is None
    assert len(datos["commitsPorDia"]) == 14 and datos["commitsPorDia"][-1] == 1


def test_ficha_activa_paso_aprobacion_y_presupuesto(repo):
    sh(repo, "git", "checkout", "-q", "-b", "master-T1")
    a = ef.estado(repo)["actual"]
    assert (a["n"], a["aprobada"], a["paso"], a["presupuesto"]) == (1, False, 0, 10)
    ef.g.record_prompt(repo, "apruebo T1")
    assert (ef.estado(repo)["actual"]["paso"], ef.estado(repo)["actual"]["usadas"]) == (1, 0)
    with open(os.path.join(repo, "src/a.py"), "a") as fh:
        fh.write("y = 2\nz = 3\n")
    with open(os.path.join(repo, "src/fuera.py"), "w") as fh:
        fh.write("w = 4\n")
    a = ef.estado(repo)["actual"]
    assert (a["usadas"], a["fuera"], a["paso"], a["sinCommit"]) == (3, ["src/fuera.py"], 2, 2)


def test_autorizaciones_omite_apruebo_de_fichas_hechas():
    frases = ef.autorizaciones({"apruebo": {"3": 0, "1": 0}, "ficha": {"2": 1000}}, {3}, ahora=4600)
    assert frases == [{"frase": "apruebo T1", "restanHoras": None},
                      {"frase": "autorizo ficha T2", "restanHoras": 11.0}]


def test_slurm_lectura_y_asociacion(repo):
    trabajos = ef.leer_slurm(SQUEUE + SACCT)
    assert [(t["id"], t["fallido"]) for t in trabajos] == [("900", False), ("880", False), ("881", True),
                                                           ("882", True)]
    assert trabajos[3]["estado"] == "CANCELLED"
    fichas, cards = ef.leer_fichas(repo)
    por_id = {t["id"]: t for t in ef.asociar(trabajos, ef.nombres_slurm(repo), fichas, cards)}
    assert por_id["900"]["fichas"] == [1]  # su script está en los Archivos de T1
    assert por_id["880"]["fichas"] == [2]  # ninguna lo tiene en Archivos; T2 menciona 05_
    assert por_id["881"]["fichas"] == [] and "script" not in por_id["881"]
