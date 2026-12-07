r"""
Pack YOUR training data into one small zip to upload to Kaggle as a private dataset.

    .\.venv\Scripts\python.exe kaggle\prepare_upload.py

Creates kaggle\jarvis-data.zip containing:
  generated.jsonl    - answers the local Qwen model wrote in JARVIS style (make_data_local.py)
  my_examples.jsonl  - your own example chats (only the ones that actually answer; see below)
  identity.jsonl     - JARVIS's core identity examples
No internet is used. Upload the zip on kaggle.com -> Datasets -> New Dataset, and keep it PRIVATE.
"""

import json
import pathlib
import re
import zipfile

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE.parent / "data"
OUT = HERE / "jarvis-data.zip"

# Replies that only PROMISE to do something ("I'll explain...") teach the model to promise instead of
# delivering, so they are left out. Replies that actually answer are kept.
PROMISE = re.compile(r"^(sure|absolutely|got it|yes|no problem|no worries|understood)?[.,!]?\s*i[’']ll\b", re.I)


def load(path: pathlib.Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8-sig").splitlines() if l.strip()]


def about_me() -> str:
    p = DATA / "personal" / "about_me.txt"
    if not p.exists():
        return ""
    return " ".join(l.strip() for l in p.read_text(encoding="utf-8-sig").splitlines()
                    if l.strip() and not l.lstrip().startswith("#"))


def main():
    system = "You are JARVIS, a personal AI assistant." + (f" About the user: {about_me()}" if about_me() else "")

    generated = load(DATA / "generated.jsonl")
    mine_all = load(DATA / "personal" / "my_examples.jsonl")
    mine = [ex for ex in mine_all if not PROMISE.match(ex["messages"][-1]["content"].strip())]
    identity = load(DATA / "identity.jsonl")

    def with_system(rows):
        out = []
        for ex in rows:
            msgs = [m for m in ex["messages"] if m["role"] != "system"]
            out.append({"messages": [{"role": "system", "content": system}] + msgs})
        return out

    tool_examples = load(DATA / "tool_examples.jsonl")  # full JARVIS system prompt + tools, from make_tool_data.py
    files = {
        "tool_examples.jsonl": tool_examples,
        "generated.jsonl": generated,  # already has the system prompt
        "my_examples.jsonl": with_system(mine),
        "identity.jsonl": with_system(identity),
    }
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for name, rows in files.items():
            z.writestr(name, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))

    print(f"generated answers : {len(generated)}")
    print(f"your examples     : {len(mine)} kept, {len(mine_all) - len(mine)} left out (they only promise, don't answer)")
    print(f"identity examples : {len(identity)}")
    print(f"tool examples     : {len(tool_examples)}")
    print(f"Wrote {OUT} ({OUT.stat().st_size / 1024:.0f} KB)")
    if len(generated) < 100:
        print("NOTE: fewer than 100 generated answers. Run make_data_local.py to finish them first for a better JARVIS.")


if __name__ == "__main__":
    main()
