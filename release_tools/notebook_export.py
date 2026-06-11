import json
from pathlib import Path


def _to_lines(value):
    def _expand_text(text):
        text = str(text)
        text = text.replace("\\n", "\n")
        lines = text.splitlines(keepends=True)
        if not lines:
            return ["\n"]
        return lines

    if isinstance(value, list):
        lines = []
        for item in value:
            lines.extend(_expand_text(item))
        return lines
    if isinstance(value, str):
        return _expand_text(value)
    return _expand_text(value)


def notebook_to_script(notebook_path, script_path):
    """Convert a notebook into a plain executable Python script.

    Markdown cells are preserved as commented sections, and code cells are
    emitted directly in order.
    """
    notebook_path = Path(notebook_path)
    script_path = Path(script_path)
    script_path.parent.mkdir(parents=True, exist_ok=True)

    with notebook_path.open("r", encoding="utf-8") as f:
        nb = json.load(f)

    cells = nb.get("cells", [])
    out = [
        "# Auto-generated from notebook: {}\n".format(notebook_path.as_posix()),
        "# Keep notebook for exploration; use this script for reproducible runs.\n\n",
    ]

    for idx, cell in enumerate(cells, start=1):
        cell_type = cell.get("cell_type", "")
        source_lines = _to_lines(cell.get("source", []))
        if cell_type == "markdown":
            out.append("# %% [markdown] cell {}\n".format(idx))
            for line in source_lines:
                line = line.rstrip("\n")
                out.append("# {}\n".format(line))
            out.append("\n")
        elif cell_type == "code":
            out.append("# %% cell {}\n".format(idx))
            if not source_lines:
                out.append("pass\n")
            else:
                sanitized = []
                for line in source_lines:
                    stripped = line.lstrip()
                    if stripped.startswith("%") or stripped.startswith("!") or stripped.startswith("?"):
                        safe_line = line.rstrip("\n")
                        sanitized.append("# {}\n".format(safe_line))
                    elif line.endswith("\n"):
                        sanitized.append(line)
                    else:
                        sanitized.append(line + "\n")

                cell_code = "".join(sanitized)
                try:
                    compile(cell_code, str(notebook_path), "exec")
                    out.extend(sanitized)
                except SyntaxError:
                    out.append("# Non-executable notebook cell kept as comments for traceability.\n")
                    for line in sanitized:
                        out.append("# {}".format(line if line.endswith("\n") else line + "\n"))
            out.append("\n")

    with script_path.open("w", encoding="utf-8") as f:
        f.writelines(out)
