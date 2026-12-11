"""Lógica común de los hooks de fichas (T12). Solo biblioteca estándar."""
import difflib
import fnmatch
import glob
import json
import os
import re
import subprocess
import time

TTL = 12 * 3600
PHRASES = [  # (patrón exacto, tipo, caduca)
    (re.compile(r"\bapruebo T(\d+)\b"), "apruebo", False),
    (re.compile(r"\bautorizo ficha T(\d+)\b"), "ficha", True),
    (re.compile(r"\bautorizo todas las fichas\b"), "todas", True),
    (re.compile(r"\bautorizo especificación\b"), "especificacion", True),
]
WRITE_CMD = re.compile(r"(?<![\d&])>|\btee\b|\bsed\s+-i|\bperl\s+-i|\bmv\b|\bcp\b|\brm\b|\bdd\b|\bln\b|"
                       r"\btruncate\b|open\(|write_text|git\s+(checkout|restore)\b")


def git(root, *args):
    r = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else ""


def repo_root(start):
    return git(start, "rev-parse", "--show-toplevel") or None


def active_task(root):
    """(rama base, n) si la rama actual es <base>-T<n>; si no, None."""
    m = re.match(r"^(.+)-T(\d+)$", git(root, "rev-parse", "--abbrev-ref", "HEAD"))
    return (m.group(1), int(m.group(2))) if m else None


def find_card(root, n):
    """Devuelve {campo: valor} de la ficha T<n>, buscando en docs/specs/*/tasks.md."""
    for path in sorted(glob.glob(os.path.join(root, "docs/specs/*/tasks.md"))):
        with open(path, encoding="utf-8") as f:
            text = f.read()
        m = re.search(rf"^### T{n} ·.*?(?=^### |\Z)", text, re.S | re.M)
        if m:
            return dict(re.findall(r"^\| \*\*(.+?)\*\* \| (.*) \|$", m.group(0), re.M))
    return None


def card_patterns(card):
    return re.findall(r"`([^`]+)`", card.get("Archivos", "").split("<br>")[0])


def card_budget(card):
    m = re.match(r"([\d,]+)\s*líneas", card.get("Presupuesto", ""))
    return int(m.group(1).replace(",", "")) if m else None


def matches(rel, patterns):
    for p in patterns:
        rx = re.escape(p).replace(r"\*\*/", "(?:.*/)?").replace(r"\*\*", ".*").replace(r"\*", "[^/]*")
        if re.fullmatch(rx, rel) or fnmatch.fnmatch(rel, p):
            return True
    return False


# ---- autorizaciones -------------------------------------------------------------------------------

def _store_path(root):
    return os.path.join(root, ".git", "claude-task-guard.json")


def load_store(root):
    try:
        with open(_store_path(root), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def record_prompt(root, prompt, now=None):
    store, now = load_store(root), now or time.time()
    for rx, kind, _ in PHRASES:
        for m in rx.finditer(prompt):
            key = m.group(1) if m.groups() else "*"
            store.setdefault(kind, {})[key] = now
    with open(_store_path(root), "w", encoding="utf-8") as f:
        json.dump(store, f)
    return store


def authorized(store, kind, n="*", now=None):
    ts = store.get(kind, {}).get(str(n))
    expires = next(e for _, k, e in PHRASES if k == kind)
    return ts is not None and (not expires or (now or time.time()) - ts < TTL)


# ---- presupuesto ------------------------------------------------------------------------------------

def _diff_lines(a, b):
    return sum(1 for d in difflib.ndiff(a.splitlines(), b.splitlines()) if d[:1] in "+-")


def _base_text(root, base, rel):
    return git(root, "show", f"{base}:{rel}")


def _current_text(root, rel):
    try:
        with open(os.path.join(root, rel), encoding="utf-8") as f:
            return f.read()
    except (OSError, UnicodeDecodeError):
        return ""


def changed_files(root, base):
    tracked = git(root, "diff", "--name-only", base).splitlines()
    untracked = git(root, "ls-files", "--others", "--exclude-standard").splitlines()
    return sorted(set(tracked + untracked))


def used_lines(root, base, override=None):
    """Líneas +/- contra la rama base; override = (rel, contenido nuevo) para proyectar una escritura."""
    files = set(changed_files(root, base)) | ({override[0]} if override else set())
    total = 0
    for rel in files:
        new = override[1] if override and rel == override[0] else _current_text(root, rel)
        total += _diff_lines(_base_text(root, base, rel), new)
    return total


# ---- decisiones -------------------------------------------------------------------------------------

def _only_state_lines(old, new):
    changed = [d for d in difflib.ndiff(old.splitlines(), new.splitlines()) if d[:1] in "+-"]
    return all(d[2:].startswith("| **Estado** |") for d in changed)


def check_write(root, rel, new_content, now=None):
    """None si se permite escribir new_content en rel; si no, el motivo del bloqueo."""
    store, task = load_store(root), active_task(root)
    card = find_card(root, task[1]) if task else None
    approved = bool(task) and authorized(store, "apruebo", task[1], now)
    if rel.startswith(".claude/hooks/") and not (card and approved and matches(rel, card_patterns(card))):
        return "Los hooks no se modifican fuera de una ficha aprobada que los incluya en Archivos."
    if re.fullmatch(r"docs/specs/[^/]+/tasks\.md", rel):
        any_card = authorized(store, "todas", now=now) or any(
            authorized(store, "ficha", k, now) for k in store.get("ficha", {}))
        if any_card or _only_state_lines(_current_text(root, rel), new_content):
            return None
        return "Cambiar fichas requiere `autorizo ficha T<n>` o `autorizo todas las fichas` (12 h)."
    if re.fullmatch(r"docs/specs/[^/]+/(requirements|design)\.md", rel) and not authorized(
            store, "especificacion", now=now):
        return "Editar la especificación requiere `autorizo especificación` (12 h)."
    if not task:
        return None
    if card is None:
        return f"No existe la ficha T{task[1]}."
    if not approved:
        return f"La tarea T{task[1]} no está aprobada: falta `apruebo T{task[1]}`."
    if "Por definir" in card.get("Archivos", "") + card.get("Presupuesto", ""):
        return f"La ficha T{task[1]} tiene campos «Por definir»: no se puede empezar."
    if not matches(rel, card_patterns(card)):
        return f"{rel} no está en los Archivos de T{task[1]}. Propón la ficha corregida."
    budget, used = card_budget(card), used_lines(root, task[0], (rel, new_content))
    if budget is not None and used > budget:
        return f"Se pasaría el presupuesto de T{task[1]}: {used} > {budget} líneas."
    return None


def check_bash(cmd):
    if WRITE_CMD.search(cmd) and re.search(r"tasks\.md", cmd):
        return "tasks.md solo se edita con Edit o Write, no desde el shell."
    if WRITE_CMD.search(cmd) and ".claude/hooks" in cmd:
        return "No se escribe en .claude/hooks desde el shell."
    return None


def scope_violations(root, base, card):
    pats = card_patterns(card)
    return [f for f in changed_files(root, base) if not matches(f, pats)]
