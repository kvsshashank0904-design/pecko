"""Tools JARVIS can use on your computer. Anything that changes things asks you first."""

import datetime
import fnmatch
import html
import json
import os
import pathlib
import platform
import re
import subprocess
import urllib.parse

import httpx

HERE = pathlib.Path(__file__).parent
MEMORY_FILE = HERE / "memory.json"
MAX_OUT = 12000
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) JARVIS-assistant"}

# Set to True for the rest of the session when you answer "a" (always) at a prompt.
_always_allow: set[str] = set()


def _confirm(tool: str, detail: str) -> bool:
    if tool in _always_allow:
        return True
    print(f"\n  JARVIS wants to {tool}:\n    {detail}")
    ans = input("  Allow? [y]es / [n]o / [a]lways this session: ").strip().lower()
    if ans == "a":
        _always_allow.add(tool)
        return True
    return ans in ("y", "yes")


def _clip(text: str) -> str:
    if len(text) <= MAX_OUT:
        return text
    return text[:MAX_OUT] + f"\n... [cut, {len(text) - MAX_OUT} more characters]"


# ---------------------------------------------------------------- files
def read_file(path: str, offset: int = 1, limit: int = 400) -> str:
    p = pathlib.Path(path).expanduser()
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    start = max(1, offset)
    chunk = lines[start - 1:start - 1 + limit]
    body = "\n".join(f"{i:>5}  {l}" for i, l in enumerate(chunk, start))
    more = len(lines) - (start - 1 + len(chunk))
    return _clip(body + (f"\n... [{more} more lines; read again with a higher offset]" if more > 0 else ""))


def write_file(path: str, content: str) -> str:
    p = pathlib.Path(path).expanduser()
    action = "overwrite" if p.exists() else "create"
    if not _confirm("write_file", f"{action} {p} ({len(content)} characters)"):
        return "User denied the write."
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return f"Wrote {len(content)} characters to {p}."


def edit_file(path: str, old_text: str, new_text: str) -> str:
    p = pathlib.Path(path).expanduser()
    text = p.read_text(encoding="utf-8")
    count = text.count(old_text)
    if count == 0:
        return "old_text was not found. Read the file again and copy the exact text, including spaces."
    if count > 1:
        return f"old_text appears {count} times. Include more surrounding lines so it is unique."
    preview = f"{p}\n    - {old_text[:200]!r}\n    + {new_text[:200]!r}"
    if not _confirm("edit_file", preview):
        return "User denied the edit."
    p.write_text(text.replace(old_text, new_text, 1), encoding="utf-8")
    return f"Edited {p}."


def list_dir(path: str = ".") -> str:
    p = pathlib.Path(path).expanduser()
    rows = []
    for e in sorted(p.iterdir(), key=lambda e: (not e.is_dir(), e.name.lower()))[:300]:
        if e.is_dir():
            rows.append(f"[dir]  {e.name}")
        else:
            rows.append(f"       {e.name}  ({e.stat().st_size:,} bytes)")
    return f"{p.resolve()}\n" + ("\n".join(rows) or "(empty)")


def find_files(pattern: str, path: str = ".", contains: str = "") -> str:
    """Find files whose name matches pattern (e.g. *.py); optionally only those containing text."""
    root = pathlib.Path(path).expanduser()
    skip = {".git", "node_modules", ".venv", "venv", "__pycache__"}
    hits = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in skip]
        for name in filenames:
            if not fnmatch.fnmatch(name, pattern):
                continue
            fp = pathlib.Path(dirpath) / name
            if contains:
                try:
                    for n, line in enumerate(fp.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                        if contains.lower() in line.lower():
                            hits.append(f"{fp}:{n}: {line.strip()[:200]}")
                except OSError:
                    pass
            else:
                hits.append(str(fp))
            if len(hits) >= 200:
                return "\n".join(hits) + "\n... [stopped at 200 results]"
    return "\n".join(hits) or "No matches."


# ---------------------------------------------------------------- shell
def run_command(command: str, timeout: int = 120) -> str:
    shell = "PowerShell" if platform.system() == "Windows" else "bash"
    if not _confirm("run_command", f"({shell}) {command}"):
        return "User denied running the command."
    if platform.system() == "Windows":
        args = ["powershell", "-NoProfile", "-NonInteractive", "-Command", command]
    else:
        args = ["bash", "-lc", command]
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=timeout,
                           encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired:
        return f"Command timed out after {timeout} seconds."
    out = f"exit code {r.returncode}\n{r.stdout}"
    if r.stderr.strip():
        out += f"\n[stderr]\n{r.stderr}"
    return _clip(out)


def open_target(target: str) -> str:
    """Open a website, file, folder or app with its default program."""
    if not _confirm("open", target):
        return "User denied opening it."
    if platform.system() == "Windows":
        os.startfile(target)  # noqa: works for URLs, files, folders and app names
    else:
        subprocess.Popen(["xdg-open", target])
    return f"Opened {target}."


# ---------------------------------------------------------------- web
def web_search(query: str, max_results: int = 8) -> str:
    r = httpx.post("https://html.duckduckgo.com/html/", data={"q": query}, headers=UA,
                   timeout=20, follow_redirects=True)
    r.raise_for_status()
    links = re.findall(r'class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', r.text, re.S)
    snippets = re.findall(r'class="result__snippet"[^>]*>(.*?)</a>', r.text, re.S)
    results = []
    for i, (href, title) in enumerate(links[:max_results]):
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(html.unescape(href)).query)
        url = qs.get("uddg", [href])[0]
        snip = _strip_tags(snippets[i]) if i < len(snippets) else ""
        results.append(f"{i + 1}. {_strip_tags(title)}\n   {url}\n   {snip}")
    return "\n".join(results) or "No results. Try different words."


def fetch_url(url: str) -> str:
    r = httpx.get(url, headers=UA, timeout=30, follow_redirects=True)
    r.raise_for_status()
    if "html" not in r.headers.get("content-type", "html"):
        return _clip(r.text)
    body = re.sub(r"(?is)<(script|style|noscript|svg|head)[^>]*>.*?</\1>", " ", r.text)
    return _clip(f"{r.url}\n\n" + _strip_tags(body))


def _strip_tags(s: str) -> str:
    s = re.sub(r"(?s)<br\s*/?>|</p>|</div>|</li>|</h\d>", "\n", s)
    s = html.unescape(re.sub(r"(?s)<[^>]+>", " ", s))
    s = re.sub(r"[ \t]+", " ", s)
    return re.sub(r"\n\s*\n+", "\n\n", s).strip()


# ---------------------------------------------------------------- memory
def load_memory() -> list[str]:
    if MEMORY_FILE.exists():
        return json.loads(MEMORY_FILE.read_text(encoding="utf-8"))
    return []


def remember(fact: str) -> str:
    mem = load_memory()
    mem.append(f"{datetime.date.today().isoformat()}: {fact}")
    MEMORY_FILE.write_text(json.dumps(mem, indent=2, ensure_ascii=False), encoding="utf-8")
    return f"Saved to memory (#{len(mem)})."


def forget(number: int) -> str:
    mem = load_memory()
    if not 1 <= number <= len(mem):
        return f"No memory #{number}. There are {len(mem)}."
    removed = mem.pop(number - 1)
    MEMORY_FILE.write_text(json.dumps(mem, indent=2, ensure_ascii=False), encoding="utf-8")
    return f"Forgot: {removed}"


# ---------------------------------------------------------------- registry
def _fn(name, desc, props, required):
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "properties": props, "required": required}}}


S = {"type": "string"}
I = {"type": "integer"}

SCHEMAS = [
    _fn("read_file", "Read a text file, with line numbers. Use offset/limit for long files.",
        {"path": S, "offset": I, "limit": I}, ["path"]),
    _fn("write_file", "Create or completely overwrite a file.", {"path": S, "content": S}, ["path", "content"]),
    _fn("edit_file", "Replace one exact, unique snippet of text in a file. Read the file first.",
        {"path": S, "old_text": S, "new_text": S}, ["path", "old_text", "new_text"]),
    _fn("list_dir", "List the files and folders in a directory.", {"path": S}, []),
    _fn("find_files", "Find files by name pattern like *.py, optionally only those containing some text.",
        {"pattern": S, "path": S, "contains": S}, ["pattern"]),
    _fn("run_command", "Run a shell command (PowerShell on Windows) and get its output. "
        "Use for running scripts, tests, git, pip, etc.", {"command": S, "timeout": I}, ["command"]),
    _fn("open_target", "Open a URL, file, folder or app on the user's computer.", {"target": S}, ["target"]),
    _fn("web_search", "Search the web. Returns titles, URLs and snippets.", {"query": S}, ["query"]),
    _fn("fetch_url", "Download a web page and return its readable text.", {"url": S}, ["url"]),
    _fn("remember", "Save a lasting fact about the user or their projects to long-term memory.",
        {"fact": S}, ["fact"]),
    _fn("forget", "Delete a memory by its number.", {"number": I}, ["number"]),
]

FUNCTIONS = {
    "read_file": read_file, "write_file": write_file, "edit_file": edit_file, "list_dir": list_dir,
    "find_files": find_files, "run_command": run_command, "open_target": open_target,
    "web_search": web_search, "fetch_url": fetch_url, "remember": remember, "forget": forget,
}


def call(name: str, args_json: str) -> str:
    fn = FUNCTIONS.get(name)
    if fn is None:
        return f"Unknown tool {name}."
    try:
        args = json.loads(args_json or "{}")
        return str(fn(**args))
    except Exception as e:  # report errors back to the model so it can fix its approach
        return f"Error: {type(e).__name__}: {e}"
