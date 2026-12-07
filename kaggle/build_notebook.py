"""Rebuild jarvis_train.ipynb from jarvis_train.py (edit the .py, then run this)."""
import json
import pathlib
import re

HERE = pathlib.Path(__file__).resolve().parent
src = (HERE / "jarvis_train.py").read_text(encoding="utf-8")
parts = re.split(r"^# %%(.*)$", src, flags=re.M)
cells = []
for i in range(1, len(parts), 2):
    kind, body = parts[i].strip(), parts[i + 1].strip("\n")
    if kind == "[markdown]":
        text = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.splitlines())
        cells.append({"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)})
    else:
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                      "source": body.splitlines(True)})
nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}}}
for out in (HERE / "jarvis_train.ipynb", HERE / "kernel" / "jarvis_train.ipynb"):
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print(f"{len(cells)} cells written")
