"""
JARVIS - chat with your own model, with tools to act on your computer.

    python jarvis.py            # normal
    python jarvis.py --think    # also show JARVIS's reasoning

Commands inside the chat: /exit  /reset  /memory  /think
Needs JARVIS_URL and JARVIS_API_KEY in a .env file next to this script (see .env.example).
"""

import datetime
import json
import os
import pathlib
import platform
import re
import sys
import uuid
from types import SimpleNamespace

from openai import OpenAI

import tools

HERE = pathlib.Path(__file__).parent
MAX_TOOL_STEPS = 30

DIM, CYAN, YELLOW, RESET = "\033[2m", "\033[96m", "\033[93m", "\033[0m"


def load_env():
    env = HERE / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8-sig").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"'))


def system_prompt() -> str:
    persona = (HERE / "data" / "persona.txt").read_text(encoding="utf-8")
    memory = tools.load_memory()
    mem_text = "\n".join(f"{i}. {m}" for i, m in enumerate(memory, 1)) or "(nothing saved yet)"
    about = HERE / "data" / "personal" / "about_me.txt"
    about_lines = [l.strip() for l in about.read_text(encoding="utf-8-sig").splitlines()
                   if l.strip() and not l.lstrip().startswith("#")] if about.exists() else []
    about_text = " ".join(about_lines) or "(not filled in yet)"
    # Date only (no clock time): keeping this text identical between messages lets the model
    # reuse its work on the prompt instead of re-reading it all, which is much faster on a CPU.
    now = datetime.date.today().strftime("%A %d %B %Y")
    return f"""{persona}

Environment:
- Today's date: {now} (for the exact time, run the command Get-Date)
- Operating system: {platform.system()} {platform.release()} (shell commands run in {"PowerShell" if platform.system() == "Windows" else "bash"})
- Working folder: {os.getcwd()}
- Home folder: {pathlib.Path.home()}

About the user (written by the user; trust this over guesses):
{about_text}

Long-term memory (things the user told you to remember):
{mem_text}

Using tools - work like an expert engineer:
- You have real tools. When a task needs facts about files, the web, or the computer, USE A TOOL instead of guessing.
- Look before you act: read a file before editing it; list a folder before assuming what is in it.
- Work step by step. After changing code, run it or its tests to check it works. If something fails, read the error, fix it, and try again.
- For current events, prices, weather, or anything that may have changed, use web_search and then fetch_url on the best result.
- When the user tells you something worth keeping (deadlines, preferences, project details), save it with remember.
- The user approves risky actions; if they deny one, don't retry it - ask what they'd prefer.
- Report results honestly. If a command failed or you are unsure, say so.
- When finished, give a short summary of what you did and what (if anything) the user still needs to do.

Remember: your name is JARVIS. Follow the user's preferred tone from "About the user" (it overrides the default formal style); you may still say "sir" now and then. Keep simple answers short."""


def warm_up():
    """Load the model into memory in the background while the user types, and keep it there for an hour,
    so the first reply doesn't wait 1-3 minutes for loading. Only for a local Ollama server."""
    import threading
    url = os.environ.get("JARVIS_URL", "")
    if "localhost" not in url and "127.0.0.1" not in url:
        return

    def go():
        try:
            import httpx
            httpx.post(url.replace("/v1", "") + "/api/generate", timeout=600,
                       json={"model": os.environ.get("JARVIS_MODEL", "jarvis"), "keep_alive": "1h"})
        except Exception:
            pass
    threading.Thread(target=go, daemon=True).start()


def main():
    load_env()
    warm_up()
    url, key = os.environ.get("JARVIS_URL"), os.environ.get("JARVIS_API_KEY")
    if not url or not key:
        sys.exit("Missing JARVIS_URL or JARVIS_API_KEY. Copy .env.example to .env and fill it in.")
    if platform.system() == "Windows":
        os.system("")  # turn on colour codes in the Windows terminal

    client = OpenAI(base_url=url, api_key=key, timeout=600)
    show_thinking = "--think" in sys.argv
    history: list[dict] = []

    print(f"{CYAN}JARVIS online.{RESET} {DIM}(first message after a break can take 1-3 minutes while the server wakes up){RESET}")
    while True:
        try:
            user = input(f"\n{YELLOW}You:{RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user == "/exit":
            break
        if user == "/reset":
            history = []
            print(f"{DIM}Conversation cleared.{RESET}")
            continue
        if user == "/memory":
            mem = tools.load_memory()
            print("\n".join(f"{i}. {m}" for i, m in enumerate(mem, 1)) or "(memory is empty)")
            continue
        if user == "/think":
            show_thinking = not show_thinking
            print(f"{DIM}Show reasoning: {show_thinking}{RESET}")
            continue

        history.append({"role": "user", "content": user})
        try:
            run_turn(client, history, show_thinking)
        except KeyboardInterrupt:
            print(f"\n{DIM}(interrupted){RESET}")
        except Exception as e:
            print(f"\n{DIM}Error talking to the model: {e}{RESET}")
            history.pop()


def clean_reply(text: str | None) -> str | None:
    """Drop leftover tags the fine-tuned model sometimes prints: empty <think></think> and lone <tool_call> lines."""
    if not text:
        return text
    text = re.sub(r"<think>\s*</think>", "", text)
    text = re.sub(r"^\s*</?tool_call>\s*$", "", text, flags=re.M)
    return text.strip()


def rescue_tool_calls(text: str | None) -> tuple[str | None, list]:
    """The fine-tuned model sometimes writes a tool call as plain text with a broken tag
    (e.g. '</tool_call> {"name": ..., "arguments": {...}}'). Turn those back into real tool calls."""
    if not text or '"name"' not in text:
        return text, []
    calls, keep, i, dec = [], [], 0, json.JSONDecoder()
    while i < len(text):
        j = text.find("{", i)
        if j < 0:
            keep.append(text[i:])
            break
        keep.append(text[i:j])
        try:
            obj, end = dec.raw_decode(text, j)
        except ValueError:
            keep.append("{")
            i = j + 1
            continue
        if isinstance(obj, dict) and obj.get("name") in tools.FUNCTIONS:
            args = obj.get("arguments", {})
            calls.append(SimpleNamespace(
                id=f"call_{uuid.uuid4().hex[:8]}", type="function",
                function=SimpleNamespace(name=obj["name"],
                                         arguments=args if isinstance(args, str) else json.dumps(args))))
        else:
            keep.append(text[j:end])
        i = end
    return ("".join(keep) if calls else text), calls


LEADING_EMPTY_THINK = re.compile(r"^\s*<think>\s*</think>\s*")


def stream_reply(client: OpenAI, messages: list[dict], on_text=None):
    """Ask the model and print its words as they arrive (much snappier than waiting for the whole reply).
    Text that looks like a tool call written as plain text is held back instead of printed.
    Returns (content, tool_calls, reasoning, printed)."""
    stream = client.chat.completions.create(
        model=os.environ.get("JARVIS_MODEL", "jarvis"), messages=messages, tools=tools.SCHEMAS,
        temperature=0.6, top_p=0.95, max_tokens=8192, stream=True)
    text, reasoning, calls = "", "", {}
    mode, shown = None, 0  # mode: None = undecided, "stream" = printing live, "hold" = print at the end
    for chunk in stream:
        if not chunk.choices:
            continue
        d = chunk.choices[0].delta
        reasoning += getattr(d, "reasoning_content", None) or getattr(d, "reasoning", None) or ""
        for tc in d.tool_calls or []:
            c = calls.setdefault(tc.index, {"id": None, "name": "", "args": ""})
            c["id"] = tc.id or c["id"]
            if tc.function:
                c["name"] += tc.function.name or ""
                c["args"] += tc.function.arguments or ""
        if not d.content:
            continue
        text += d.content
        visible = LEADING_EMPTY_THINK.sub("", text)
        if mode is None and len(visible.strip()) >= 12:
            mode = "hold" if visible.lstrip()[:1] in "<{" else "stream"
            if mode == "stream":
                print(f"\n{CYAN}JARVIS:{RESET} ", end="", flush=True)
                visible = visible.lstrip()
                text = visible
                shown = 0
        if mode == "stream":
            new = text[shown:]
            print(new, end="", flush=True)
            if on_text:
                on_text(new)
            shown = len(text)
    if mode == "stream":
        print()
    tool_calls = [SimpleNamespace(id=c["id"] or f"call_{uuid.uuid4().hex[:8]}", type="function",
                                  function=SimpleNamespace(name=c["name"], arguments=c["args"] or "{}"))
                  for _, c in sorted(calls.items())]
    return text, tool_calls, reasoning, mode == "stream"


def run_turn(client: OpenAI, history: list[dict], show_thinking: bool, extra_system: str = "", on_text=None) -> str:
    """Run one user turn (with any tool steps). Returns JARVIS's final reply text.
    on_text(chunk) is called with reply text as it streams in (voice mode uses it to start talking early)."""
    for _ in range(MAX_TOOL_STEPS):
        messages = [{"role": "system", "content": system_prompt() + extra_system}] + history
        content, tool_calls, reasoning, printed = stream_reply(client, messages, on_text)
        if show_thinking and reasoning:
            print(f"\n{DIM}[thinking] {reasoning.strip()}{RESET}")

        if not tool_calls:
            content, tool_calls = rescue_tool_calls(content)
        content = clean_reply(content)
        entry = {"role": "assistant", "content": content or ""}
        if tool_calls:
            entry["tool_calls"] = [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                for tc in tool_calls
            ]
        history.append(entry)

        if content and content.strip() and not printed:
            print(f"\n{CYAN}JARVIS:{RESET} {content.strip()}")
            if on_text:
                on_text(content.strip())
        if not tool_calls:
            return content or ""

        for tc in tool_calls:
            print(f"{DIM}  -> {tc.function.name} {tc.function.arguments[:150]}{RESET}")
            result = tools.call(tc.function.name, tc.function.arguments)
            history.append({"role": "tool", "tool_call_id": tc.id, "content": result})
    print(f"\n{DIM}(stopped after {MAX_TOOL_STEPS} tool steps - say 'continue' to let JARVIS keep going){RESET}")
    return "I stopped after many steps. Say continue to let me keep going."


if __name__ == "__main__":
    main()
