"""Hook task-guard (T12): registra frases de autorización y bloquea escrituras fuera de la ficha.

UserPromptSubmit: guarda `apruebo T<n>`, `autorizo ficha T<n>`, `autorizo todas las fichas` y
`autorizo especificación` (escritas tal cual) en .git/claude-task-guard.json.
PreToolUse: Edit/Write/MultiEdit/NotebookEdit y Bash. Salida 2 = bloquear; el motivo va a stderr.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import guardlib as g


def new_content(root, tool, inp):
    rel = os.path.relpath(os.path.abspath(inp.get("file_path") or inp.get("notebook_path", "")), root)
    if tool == "Write":
        return rel, inp.get("content", "")
    text = g._current_text(root, rel)
    edits = inp.get("edits") or [inp]
    for e in edits:
        old, new = e.get("old_string", ""), e.get("new_string", "")
        text = text.replace(old, new) if e.get("replace_all") else text.replace(old, new, 1)
    return rel, text


def main():
    data = json.load(sys.stdin)
    root = g.repo_root(data.get("cwd") or os.getcwd())
    if not root:
        return 0
    if data.get("hook_event_name") == "UserPromptSubmit":
        g.record_prompt(root, data.get("prompt", ""))
        return 0
    tool, inp = data.get("tool_name", ""), data.get("tool_input", {})
    if tool == "Bash":
        reason = g.check_bash(inp.get("command", ""), data.get("cwd") or os.getcwd(), root)
    elif tool in ("Edit", "Write", "MultiEdit", "NotebookEdit"):
        rel, text = new_content(root, tool, inp)
        reason = None if rel.startswith("..") else g.check_write(root, rel, text)
    else:
        reason = None
    if reason:
        print(f"task-guard: {reason}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
