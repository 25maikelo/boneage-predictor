"""Pruebas del hook task-guard (T12) sobre un repositorio git temporal con una ficha de ejemplo."""
import os
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".claude", "hooks"))
import guardlib as g

TASKS = """# Ejemplo — Tareas

### T1 · Tarea de prueba

| Campo | Valor |
|---|---|
| **ID** | T1 |
| **Estado** | 🔄 En curso |
| **Presupuesto** | 5 líneas |
| **Archivos** | `src/a.py`, `docs/specs/x/tasks.md` (solo el estado) |
"""


def sh(root, *cmd):
    subprocess.run(cmd, cwd=root, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    os.makedirs(tmp_path / "docs/specs/x")
    os.makedirs(tmp_path / "src")
    (tmp_path / "docs/specs/x/tasks.md").write_text(TASKS, encoding="utf-8")
    (tmp_path / "src/a.py").write_text("x = 1\n")
    sh(tmp_path, "git", "init", "-q")
    sh(tmp_path, "git", "symbolic-ref", "HEAD", "refs/heads/master")  # git del clúster no tiene init -b
    sh(tmp_path, "git", "add", ".")
    sh(tmp_path, "git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "base")
    sh(tmp_path, "git", "checkout", "-q", "-b", "master-T1")
    return str(tmp_path)


def test_sin_aprobacion_bloquea(repo):
    assert "apruebo T1" in g.check_write(repo, "src/a.py", "x = 2\n")


def test_aprobada_dentro_de_archivos_pasa(repo):
    g.record_prompt(repo, "sí, apruebo T1")
    assert g.check_write(repo, "src/a.py", "x = 2\n") is None


def test_fuera_de_archivos_bloquea(repo):
    g.record_prompt(repo, "apruebo T1")
    assert "no está en los Archivos" in g.check_write(repo, "src/b.py", "y = 1\n")


def test_presupuesto_excedido_bloquea(repo):
    g.record_prompt(repo, "apruebo T1")
    assert "presupuesto" in g.check_write(repo, "src/a.py", "".join(f"v{i} = {i}\n" for i in range(10)))


@pytest.fixture
def movido(repo):
    """Repositorio con src/a.py (20 líneas) y un binario en la base, los dos movidos con git mv."""
    sh(repo, "git", "checkout", "-q", "master")
    with open(os.path.join(repo, "src/a.py"), "w") as f:
        f.write(LARGO)
    with open(os.path.join(repo, "src/b.bin"), "wb") as f:
        f.write(b"\xff\xfe\x00\n" * 50)
    sh(repo, "git", "add", ".")
    sh(repo, "git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "largo")
    sh(repo, "git", "checkout", "-q", "-B", "master-T1")
    sh(repo, "git", "mv", "src/a.py", "src/c.py")
    sh(repo, "git", "mv", "src/b.bin", "src/d.bin")
    return repo


LARGO = "".join(f"v{i} = {i}\n" for i in range(20))


def test_archivo_movido_cuenta_solo_lo_que_cambia(movido):
    assert g.used_lines(movido, "master") == 0
    assert g.used_lines(movido, "master", ("src/c.py", LARGO.replace("v3 = 3", "v3 = 0"))) == 2
    with open(os.path.join(movido, "src/c.py"), "w") as f:
        f.write(LARGO.replace("v3 = 3", "v3 = 0"))
    assert g.used_lines(movido, "master") == 2


def test_archivo_nuevo_o_sin_agregar_cuenta_completo(movido):
    assert g.used_lines(movido, "master", ("src/nuevo.py", LARGO)) == 20
    sh(movido, "git", "reset", "-q")  # git ya no ve el movimiento: 20 borradas y 20 nuevas
    assert g.used_lines(movido, "master") == 40


def test_escribir_sobre_movido_respeta_presupuesto_y_origen_fuera_se_detecta(movido):
    g.record_prompt(movido, "apruebo T1")
    card = g.find_card(movido, 1)
    card["Archivos"] = "`src/c.py`, `src/d.bin`"
    assert g.scope_violations(movido, "master", card) == ["src/a.py", "src/b.bin"]
    path = os.path.join(movido, "docs/specs/x/tasks.md")
    with open(path, encoding="utf-8") as f:
        texto = f.read().replace("`src/a.py`", "`src/*`").replace("5 líneas", "8 líneas")
    with open(path, "w", encoding="utf-8") as f:
        f.write(texto)  # la propia ficha ya suma 4 líneas
    assert g.check_write(movido, "src/c.py", LARGO.replace("v3 = 3", "v3 = 0")) is None
    assert "presupuesto" in g.check_write(movido, "src/c.py", LARGO.replace(" = 1", " = 9"))


def test_tasks_md_por_shell_bloquea():
    assert g.check_bash("sed -i 's/⬜/✅/' docs/specs/x/tasks.md")
    assert g.check_bash("echo hola >> docs/specs/x/tasks.md")
    assert g.check_bash("grep -n T1 docs/specs/x/tasks.md 2>/dev/null") is None


COMMIT_HEREDOC = """git add docs/specs/x/tasks.md && git commit -q -F - <<'EOF'
docs: cambia tasks.md

Co-Authored-By: Alguien <correo@dominio>
EOF
git log --oneline -1"""


@pytest.mark.parametrize("cmd", [
    'grep -n "pylint" .claude/hooks/quality.py 2>/dev/null | head',
    "python scripts/check_project.py >/dev/null 2>&1; cat docs/specs/x/tasks.md >&2",
    COMMIT_HEREDOC,
    "git add docs/specs/x/tasks.md",
    'git commit -m "edita tasks.md y .claude/hooks > nada"',
    "cp docs/specs/x/tasks.md.bak /tmp/copia.md && echo ok > /tmp/log",
])
def test_shell_sin_escritura_protegida_pasa(cmd):
    assert g.check_bash(cmd) is None


@pytest.mark.parametrize("cmd, motivo", [
    ("echo x > docs/specs/x/tasks.md", "tasks.md"),
    ("echo x >> docs/specs/x/tasks.md", "tasks.md"),
    ("tee -a docs/specs/x/tasks.md", "tasks.md"),
    ("cp a.md docs/specs/x/tasks.md", "tasks.md"),
    ("git checkout -- docs/specs/x/tasks.md", "tasks.md"),
    ("python -c \"open('docs/specs/x/tasks.md','w')\"", "tasks.md"),
    ("cat <<EOF > docs/specs/x/tasks.md\nhola\nEOF", "tasks.md"),
    ("rm docs/specs/*/task*", "tasks.md"),
    ("echo $(cat docs/specs/x/tasks.md)", "tasks.md"),
    ("mv a.py .claude/hooks/x.py", "hooks"),
    ("rm .claude/hooks/guardlib.py", "hooks"),
    ("cd .claude && rm -r hooks", "hooks"),
    ("cp -t .claude/hooks x.py", "hooks"),
])
def test_shell_con_escritura_protegida_bloquea(cmd, motivo):
    assert motivo in (g.check_bash(cmd) or "")


@pytest.fixture
def raiz(tmp_path):
    for d in (".claude/hooks", "docs/specs/x", "src"):
        os.makedirs(tmp_path / d)
    (tmp_path / "docs/specs/x/tasks.md").write_text(TASKS, encoding="utf-8")
    return os.path.realpath(tmp_path)


@pytest.mark.parametrize("cmd, sub", [
    ("echo x > ~/.claude/dev-mods/x/hooks/a.ts", ""),
    ("rm -r /tmp/otro/.claude/hooks", ""),
    ("echo x > /tmp/tasks.md", ""),
    ("cd /tmp && echo x > hooks/a", ""),
    ("rm *.pyc", ""),
    ("mv src/a.py ..", "src"),
])
def test_rutas_fuera_del_repo_pasan(raiz, cmd, sub):
    assert g.check_bash(cmd, os.path.join(raiz, sub), raiz) is None


@pytest.mark.parametrize("cmd, sub, motivo", [
    ("echo x > .claude/hooks/a.py", "", "hooks"),
    ("rm ../.claude/hooks/guardlib.py", "src", "hooks"),
    ("echo x > {raiz}/.claude/hooks/x.py", "/tmp", "hooks"),
    ("cd .claude && rm -r hooks", "", "hooks"),
    ("rm -r .claude", "", "hooks"),
    ("rm -r ..", "src", "tasks.md"),
    ("rm -r docs/specs", "", "tasks.md"),
    ("rm docs/specs/*/task*", "", "tasks.md"),
    ("cp a.md docs/specs/x/tasks.md", "", "tasks.md"),
    ("cd - && rm -r hooks", "", "hooks"),
])
def test_rutas_protegidas_del_repo_bloquean(raiz, cmd, sub, motivo):
    assert motivo in (g.check_bash(cmd.format(raiz=raiz), os.path.join(raiz, sub), raiz) or "")


def test_hooks_bloqueados(repo):
    g.record_prompt(repo, "apruebo T1")
    assert "hooks" in g.check_write(repo, ".claude/hooks/x.py", "pass\n")
    assert g.check_bash("rm .claude/hooks/task_guard.py")


def test_estado_propio_permitido_pero_no_otros_campos(repo):
    path = os.path.join(repo, "docs/specs/x/tasks.md")
    assert g.check_write(repo, "docs/specs/x/tasks.md", TASKS.replace("🔄 En curso", "✅ Terminada")) is None
    assert g.check_write(repo, "docs/specs/x/tasks.md", TASKS.replace("5 líneas", "50 líneas"))
    g.record_prompt(repo, "autorizo ficha T1")
    assert g.check_write(repo, "docs/specs/x/tasks.md", TASKS.replace("5 líneas", "50 líneas")) is None
    assert os.path.exists(path)


def test_frases_exactas_y_vigencia(repo):
    store = g.record_prompt(repo, "autorizo especificacion", now=1000)
    assert not g.authorized(store, "especificacion", now=1000)
    store = g.record_prompt(repo, "autorizo especificación", now=1000)
    assert g.authorized(store, "especificacion", now=1000 + 3600)
    assert not g.authorized(store, "especificacion", now=1000 + 13 * 3600)
