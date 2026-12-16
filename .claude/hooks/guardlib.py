"""Lógica común de los hooks de fichas (T12). Solo biblioteca estándar."""
import difflib
import fnmatch
import glob
import json
import os
import re
import shlex
import subprocess
import time

TTL = 12 * 3600
PHRASES = [  # (patrón exacto, tipo, caduca)
    (re.compile(r"\bapruebo T(\d+)\b"), "apruebo", False),
    (re.compile(r"\bautorizo ficha T(\d+)\b"), "ficha", True),
    (re.compile(r"\bautorizo todas las fichas\b"), "todas", True),
    (re.compile(r"\bautorizo especificación\b"), "especificacion", True),
]
MSG_TASKS = "tasks.md solo se edita con Edit o Write, no desde el shell."
MSG_HOOKS = "No se escribe en .claude/hooks desde el shell."
HEREDOC = re.compile(r"<<-?\s*(['\"]?)(\w+)\1[^\n]*\n.*?^\s*\2\s*$", re.S | re.M)
OPAQUE = {"python", "python3", "perl", "ruby", "node", "bash", "sh", "zsh", "eval", "xargs", "find", "awk",
          "source", "."}
SEPARATORS = {";", "&&", "||", "|", "&", "(", ")", "|&"}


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
    try:
        return git(root, "show", f"{base}:{rel}")
    except UnicodeDecodeError:  # binario: como en _current_text, no aporta líneas
        return ""


def _current_text(root, rel):
    try:
        with open(os.path.join(root, rel), encoding="utf-8") as f:
            return f.read()
    except (OSError, UnicodeDecodeError):
        return ""


def changed_files(root, base):
    """Archivos distintos de la base; de uno movido salen las dos rutas, la de origen y la de destino."""
    tracked = git(root, "diff", "--no-renames", "--name-only", base).splitlines()
    untracked = git(root, "ls-files", "--others", "--exclude-standard").splitlines()
    return sorted(set(tracked + untracked))


def _moved(root, base):
    """{destino: origen} de los archivos que git reconoce como movidos y cuyo origen ya no existe."""
    out = git(root, "diff", "-M", "--diff-filter=R", "--name-status", base).splitlines()
    pairs = [line.split("\t")[1:] for line in out]
    return {new: old for old, new in pairs if not os.path.exists(os.path.join(root, old))}


def used_lines(root, base, override=None):
    """Líneas +/- contra la rama base; override = (rel, contenido nuevo) para proyectar una escritura.
    Un archivo movido se compara con su contenido en la ruta de origen, que ya no se cuenta aparte."""
    moved, target = _moved(root, base), override[0] if override else None
    files = (set(changed_files(root, base)) - set(moved.values())) | ({target} if target else set())
    total = 0
    for rel in files:
        new = override[1] if rel == target else _current_text(root, rel)
        total += _diff_lines(_base_text(root, base, moved.get(rel, rel)), new)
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


def _mention(text):
    """Motivo de bloqueo según la ruta protegida que aparece en text, o None si no aparece ninguna."""
    return MSG_TASKS if "tasks.md" in text else MSG_HOOKS if ".claude" in text else None


def _protected(path, root, destructive):
    """Motivo de bloqueo si la ruta absoluta path es una protegida de root (o la contiene, si destructive)."""
    hooks = os.path.realpath(os.path.join(root, ".claude", "hooks"))
    specs = os.path.realpath(os.path.join(root, "docs", "specs"))
    if os.path.dirname(os.path.dirname(path)) == specs and os.path.basename(path) == "tasks.md":
        return MSG_TASKS
    if path == hooks or path.startswith(hooks + os.sep):
        return MSG_HOOKS
    if destructive and (path == specs or specs.startswith(path + os.sep) or (
            path.startswith(specs + os.sep) and glob.glob(os.path.join(path, "**", "tasks.md"), recursive=True))):
        return MSG_TASKS
    if destructive and hooks.startswith(path + os.sep):
        return MSG_HOOKS
    return None


def _resolve(target, cwd, root, destructive):
    """Motivo de bloqueo de escribir en target desde cwd. Un comodín se expande como bash: si no
    coincide con nada, queda literal. Con cwd desconocido, una ruta relativa se juzga por su texto."""
    target = os.path.expanduser(target)
    if cwd is None and not os.path.isabs(target):
        return _mention(target) or (MSG_HOOKS if "hooks" in target else None)
    pattern = os.path.join(cwd or "/", target)
    for path in (glob.glob(pattern) if re.search(r"[*?\[]", target) else []) or [pattern]:
        reason = _protected(os.path.realpath(path), root, destructive)
        if reason:
            return reason
    return None


def _split(cmd):
    """Comandos simples de cmd como listas de tokens, sin cuerpos de heredoc. ValueError si no se puede."""
    cmd = HEREDOC.sub(lambda m: m.group(0).split("\n", 1)[0], cmd)
    cmd = cmd.replace("\\\n", " ").replace("\n", " ; ")
    if "$(" in cmd or "`" in cmd:
        raise ValueError("sustitución de comandos")
    lex = shlex.shlex(cmd, posix=True, punctuation_chars=";&|()<>")
    lex.whitespace_split, lex.commenters = True, ""
    commands = [[]]
    for tok in lex:
        if tok in SEPARATORS:
            commands.append([])
        else:
            commands[-1].append(tok)
    return [c for c in commands if c]


def _write_targets(toks):
    """(nombre del programa, argumentos, [(destino de escritura, si borra lo que contiene)]) de un comando."""
    argv, targets, i = [], [], 0
    while i < len(toks):
        tok, nxt = toks[i], toks[i + 1] if i + 1 < len(toks) else ""
        if set(tok) <= set("<>&|") and ">" in tok:
            if not (tok.endswith("&") and (nxt.isdigit() or nxt == "-")) and nxt != "/dev/null":
                targets.append((nxt, False))
            i += 2
        elif set(tok) <= set("<>&|") and "<" in tok:
            i += 2
        else:
            argv.append(tok)
            i += 1
    while argv and (re.match(r"^\w+=", argv[0]) or argv[0] in ("sudo", "command", "nohup", "time", "env", "exec")):
        argv.pop(0)
    if not argv:
        return "", [], targets
    name, args = os.path.basename(argv[0]), argv[1:]
    paths = [a for a in args if not a.startswith("-")]
    if name in ("rm", "rmdir", "unlink"):
        targets += [(p, True) for p in paths]
    elif name in ("tee", "truncate", "shred"):
        targets += [(p, False) for p in paths]
    elif name == "sed" and any(re.match(r"^-[a-zA-Z]*i|^--in-place", a) for a in args):
        targets += [(a, False) for a in args]
    elif name == "dd":
        targets += [(a[3:], False) for a in args if a.startswith("of=")]
    elif name in ("cp", "ln", "install", "mv") and paths:
        dest = args[args.index("-t") + 1] if "-t" in args[:-1] else paths[-1]
        srcs = [p for p in paths if p != dest]
        is_dir = dest.endswith("/") or "." not in os.path.basename(dest)
        targets += [(dest, False)] + [(os.path.join(dest, os.path.basename(p)), False) for p in srcs if is_dir]
        targets += [(p, True) for p in srcs if name == "mv"]
    elif name == "git" and paths and paths[0] in ("checkout", "restore", "rm", "mv"):
        targets += [(a, True) for a in args if a != "--"]
    return name, args, targets


def check_bash(cmd, cwd=None, root=None):
    """None si el comando, corrido en cwd, no escribe en tasks.md ni en .claude/hooks de root; si no, el motivo."""
    cwd = os.path.realpath(cwd or os.getcwd())
    root = os.path.realpath(root or repo_root(cwd) or cwd)
    try:
        commands = _split(cmd)
    except ValueError:
        return _mention(HEREDOC.sub("", cmd)) or _mention(cmd)
    for toks in commands:
        name, args, targets = _write_targets(toks)
        if name == "cd":
            dest = os.path.expanduser(args[0] if args else "~")
            known = (cwd is not None or os.path.isabs(dest)) and dest != "-" and not re.search(r"[$*?\[]", dest)
            cwd = os.path.realpath(os.path.join(cwd or "/", dest)) if known else None
            continue
        if (name in OPAQUE or re.fullmatch(r"python[\d.]*", name)) and _mention(" ".join(toks)):
            return _mention(" ".join(toks))
        for target, destructive in targets:
            reason = _mention(cmd) if "$" in target else _resolve(target, cwd, root, destructive)
            if reason:
                return reason
    return None


def scope_violations(root, base, card):
    pats = card_patterns(card)
    return [f for f in changed_files(root, base) if not matches(f, pats)]
