r"""
Make tool-use training examples for JARVIS, using the base model (qwen3:4b-instruct), which already calls tools well.

    .\.venv\Scripts\python.exe make_tool_data.py            # all prompts in data/tool_prompts.txt
    .\.venv\Scripts\python.exe make_tool_data.py --limit 3  # quick test

Each prompt runs through the real JARVIS agent loop (same system prompt and tools as jarvis.py), so the
fine-tuned model learns the exact tool-call format and when NOT to call a tool. It is safe for your laptop:
  - read-only tools (read_file, list_dir, find_files, web_search, fetch_url) run for real
  - run_command runs only clearly read-only commands (Get-..., python --version, git status, ...)
  - write_file, edit_file, open_target, remember and forget are simulated: nothing is written or opened
Results go to data/tool_examples.jsonl. Resumable: stop with Ctrl-C and run again to continue.
"""

import json
import pathlib
import re
import sys
import time

from openai import OpenAI

import jarvis
import tools

HERE = pathlib.Path(__file__).parent
OUT = HERE / "data" / "tool_examples.jsonl"
MODEL = "qwen3:4b-instruct"
MAX_STEPS = 5

SAFE_CMD = re.compile(
    r"^\s*(Get-[\w-]+|python(\.exe)? --version|py --version|pip (list|show|--version)|git (--version|status|log)"
    r"|ollama (list|ps|--version)|whoami|hostname|systeminfo|ipconfig|ver|dir|ls|Test-Connection|ping|"
    r"\(Get-|\[System\.Environment\]|\[Environment\]|Measure-Object|Select-Object|Sort-Object|Format-)", re.I)
UNSAFE = re.compile(r"Remove-|Set-|New-|Move-|Copy-|Stop-|Start-|Out-File|Add-Content|Invoke-|Restart-|"
                    r"Clear-|Rename-|>|\bdel\b|\brm\b|\bformat\b|shutdown|-Force", re.I)


def fake_memory_list() -> list[str]:
    return tools.load_memory()


def sandbox_call(name: str, args_json: str) -> str:
    try:
        args = json.loads(args_json or "{}")
    except json.JSONDecodeError as e:
        return f"Error: JSONDecodeError: {e}"
    if name == "run_command":
        cmd = args.get("command", "")
        is_python_script = re.fullmatch(r"\s*python(\.exe)? [\w./\\-]+\.py\s*", cmd) and "hello" in cmd
        if (SAFE_CMD.match(cmd) and not UNSAFE.search(cmd)) or is_python_script:
            if is_python_script:
                return "exit code 0\nHello from JARVIS\n"
            tools._always_allow.add("run_command")
            return tools.call(name, args_json)
        raise RuntimeError(f"unsafe command, skipping example: {cmd[:80]}")
    if name == "write_file":
        p = pathlib.Path(args.get("path", "")).expanduser()
        return f"Wrote {len(args.get('content', ''))} characters to {p}."
    if name == "edit_file":
        p = pathlib.Path(args.get("path", "")).expanduser()
        return f"Edited {p}."
    if name == "open_target":
        return f"Opened {args.get('target', '')}."
    if name == "remember":
        return f"Saved to memory (#{len(fake_memory_list()) + 1})."
    if name == "forget":
        n = args.get("number", 0)
        mem = fake_memory_list()
        return f"Forgot: {mem[n - 1]}" if isinstance(n, int) and 1 <= n <= len(mem) else f"No memory #{n}. There are {len(mem)}."
    if name in ("read_file", "list_dir", "find_files", "web_search", "fetch_url"):
        return tools.call(name, args_json)
    return f"Unknown tool {name}."


def read_prompts() -> list[tuple[str, bool]]:
    out, no_tools = [], False
    for line in (HERE / "data" / "tool_prompts.txt").read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith("# ---"):
            no_tools = "no tools" in s
            continue
        if s and not s.startswith("#"):
            out.append((s, no_tools))
    return out


SHORT = ("\n\nUse your tools whenever the request needs them (saving memories, opening things, checking the "
         "computer or the web). After the tools have run, keep your final reply concise: a few sentences or a "
         "short list, without repeating whole tool outputs.")


def run_one(client: OpenAI, system: str, prompt: str) -> list[dict]:
    # The model sees a "be concise" hint (faster on a CPU); the saved example keeps the normal system prompt.
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
    for _ in range(MAX_STEPS):
        r = client.chat.completions.create(model=MODEL, messages=[{"role": "system", "content": system + SHORT}] + msgs[1:],
                                           tools=tools.SCHEMAS, temperature=0.6, top_p=0.95, max_tokens=900)
        choice = r.choices[0]
        m = choice.message
        if choice.finish_reason == "length":
            raise RuntimeError("answer cut off")
        content = (m.content or "").strip()
        if "<tool_call>" in content or "</tool_call>" in content:
            raise RuntimeError("tool call leaked into text")
        if not m.tool_calls:
            if not content:
                raise RuntimeError("empty answer")
            msgs.append({"role": "assistant", "content": content})
            return msgs
        msgs.append({"role": "assistant", "content": content, "tool_calls": [
            {"id": tc.id, "type": "function",
             "function": {"name": tc.function.name, "arguments": tc.function.arguments or "{}"}}
            for tc in m.tool_calls]})
        for tc in m.tool_calls:
            msgs.append({"role": "tool", "tool_call_id": tc.id,
                         "content": sandbox_call(tc.function.name, tc.function.arguments)[:4000]})
    raise RuntimeError("too many tool steps")


def to_training_format(msgs: list[dict]) -> list[dict]:
    """Hugging Face chat templates want tool arguments as objects and no call ids."""
    out = []
    for m in msgs:
        m = {k: v for k, v in m.items() if k != "tool_call_id"}
        if m.get("tool_calls"):
            m["tool_calls"] = [{"type": "function", "function": {
                "name": tc["function"]["name"], "arguments": json.loads(tc["function"]["arguments"])}}
                for tc in m["tool_calls"]]
        out.append(m)
    return out


def main():
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama", timeout=1200)
    system = jarvis.system_prompt()
    done = set()
    if OUT.exists():
        done = {json.loads(l)["messages"][1]["content"] for l in OUT.read_text(encoding="utf-8").splitlines() if l.strip()}
    todo = [(p, nt) for p, nt in read_prompts() if p not in done][:limit]
    print(f"{len(done)} already done, doing {len(todo)} now.", flush=True)
    with OUT.open("a", encoding="utf-8") as f:
        for i, (p, no_tools) in enumerate(todo, 1):
            t = time.time()
            try:
                msgs = run_one(client, system, p)
            except Exception as e:
                print(f"[{i}/{len(todo)}] dropped {p[:50]!r}: {type(e).__name__}: {str(e)[:100]}", flush=True)
                continue
            used = [tc["function"]["name"] for m in msgs if m.get("tool_calls") for tc in m["tool_calls"]]
            if no_tools and used:
                print(f"[{i}/{len(todo)}] dropped {p[:50]!r}: used a tool for chit-chat ({used})", flush=True)
                continue
            if not no_tools and not used:
                print(f"[{i}/{len(todo)}] dropped {p[:50]!r}: needed a tool but used none", flush=True)
                continue
            f.write(json.dumps({"messages": to_training_format(msgs), "tools": tools.SCHEMAS},
                               ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{i}/{len(todo)}] {time.time() - t:.0f}s tools={used} {p[:60]!r}", flush=True)
    print(f"Done. Tool examples are in {OUT}", flush=True)


if __name__ == "__main__":
    main()
