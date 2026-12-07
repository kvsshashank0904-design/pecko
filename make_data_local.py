r"""
Make JARVIS training data on this laptop, using the local Qwen model in Ollama (no internet, no cost).

    .\.venv\Scripts\python.exe make_data_local.py            # all prompts (takes a few hours on a CPU)
    .\.venv\Scripts\python.exe make_data_local.py --limit 3  # quick test

The model answers every question in data/prompts.txt plus the questions from your
data/personal/my_examples.jsonl, in the JARVIS style described by persona.txt and your about_me.txt.
Results go to data/generated.jsonl. It is safe to stop (Ctrl-C) and run again: it continues where it left off.
Read the file afterwards and delete any line with a bad answer before training.
"""

import json
import pathlib
import sys
import time

import httpx

HERE = pathlib.Path(__file__).parent
DATA = HERE / "data"
OUT = DATA / "generated.jsonl"
MODEL = "qwen3:4b-instruct"
URL = "http://localhost:11434/v1/chat/completions"
SKIP_SECTIONS = ("tools and computer tasks",)  # need real tools; can't be answered without them
BANNED = ("qwen", "alibaba", "system prompt", "as an ai language model")


def read_about_me() -> str:
    p = DATA / "personal" / "about_me.txt"
    if not p.exists():
        return ""
    lines = [l.strip() for l in p.read_text(encoding="utf-8-sig").splitlines()
             if l.strip() and not l.lstrip().startswith("#")]
    return " ".join(lines)


def read_prompts() -> list[str]:
    prompts, skipping = [], False
    for line in (DATA / "prompts.txt").read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith("# ---"):
            skipping = any(k in s for k in SKIP_SECTIONS)
            continue
        if s and not s.startswith("#") and not skipping:
            prompts.append(s)
    mine = DATA / "personal" / "my_examples.jsonl"
    if mine.exists():
        for line in mine.read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                prompts.append(json.loads(line)["messages"][0]["content"])
    return list(dict.fromkeys(prompts))  # remove duplicates, keep order


def train_system_prompt(about: str) -> str:
    # The short system prompt stored with each training example (what the model will see at chat time).
    return "You are JARVIS, a personal AI assistant." + (f" About the user: {about}" if about else "")


def main():
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    about = read_about_me()
    persona = (DATA / "persona.txt").read_text(encoding="utf-8")
    gen_system = persona + (f"\n\nAbout the user (follow their preferred tone and style):\n{about}" if about else "") + (
        "\n\nAnswer the user's message directly and completely, as JARVIS would. "
        "Actually do the task (explain, write the code, give the plan); don't just describe what you would do.")

    prompts = read_prompts()
    done = set()
    if OUT.exists():
        for line in OUT.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["messages"][1]["content"])
    todo = [p for p in prompts if p not in done][:limit]
    print(f"{len(prompts)} prompts, {len(done)} already done, doing {len(todo)} now.", flush=True)

    with OUT.open("a", encoding="utf-8") as f:
        for i, p in enumerate(todo, 1):
            t = time.time()
            try:
                r = httpx.post(URL, timeout=1200, json={
                    "model": MODEL, "temperature": 0.7, "top_p": 0.9, "max_tokens": 1500,
                    "messages": [{"role": "system", "content": gen_system}, {"role": "user", "content": p}],
                })
                r.raise_for_status()
                choice = r.json()["choices"][0]
                answer = (choice["message"].get("content") or "").strip()
            except Exception as e:
                print(f"[{i}/{len(todo)}] ERROR on {p[:50]!r}: {e}", flush=True)
                continue
            if not answer or choice.get("finish_reason") == "length" or any(b in answer.lower() for b in BANNED):
                print(f"[{i}/{len(todo)}] dropped (cut off or off-character): {p[:50]!r}", flush=True)
                continue
            f.write(json.dumps({"messages": [
                {"role": "system", "content": train_system_prompt(about)},
                {"role": "user", "content": p},
                {"role": "assistant", "content": answer},
            ]}, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{i}/{len(todo)}] {time.time() - t:.0f}s  {p[:60]!r}", flush=True)
    print(f"Done. Training data is in {OUT}", flush=True)


if __name__ == "__main__":
    main()
