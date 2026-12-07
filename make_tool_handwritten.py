r"""
Hand-written tool examples for questions the base model answers by GUESSING (time, RAM, Windows version...).
Each runs one real read-only PowerShell command and builds the reply from its actual output, so the
fine-tuned JARVIS learns to check instead of guess. Appends to data/tool_examples.jsonl.

    .\.venv\Scripts\python.exe make_tool_handwritten.py
"""

import json
import pathlib
import re

import jarvis
import tools

HERE = pathlib.Path(__file__).parent
OUT = HERE / "data" / "tool_examples.jsonl"


def first(out: str) -> str:
    lines = [l.strip() for l in out.splitlines()[1:] if l.strip() and not l.startswith("[stderr]")]
    return lines[0] if lines else ""


def lines(out: str) -> list[str]:
    return [l.rstrip() for l in out.splitlines()[1:] if l.strip() and not l.startswith("[stderr]")]


# (user prompt, command, function(output) -> reply)
CASES = [
    ("What time is it?", "Get-Date -Format 'h:mm tt'",
     lambda o: f"It's {first(o)}."),
    ("Hey JARVIS, what's the time?", "Get-Date -Format 'h:mm tt'",
     lambda o: f"It's {first(o)} right now."),
    ("What's today's date and day?", "Get-Date -Format 'dddd, d MMMM yyyy'",
     lambda o: f"Today is {first(o)}."),
    ("What day is it today?", "(Get-Date).DayOfWeek",
     lambda o: f"It's {first(o)}."),
    ("What's my computer's name?", "hostname",
     lambda o: f"Your computer's name is {first(o)}."),
    ("How much RAM does this laptop have?",
     "[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 1)",
     lambda o: f"Your laptop has about {first(o)} GB of RAM."),
    ("How much free memory do I have right now?",
     "$os = Get-CimInstance Win32_OperatingSystem; '{0:N1} GB free of {1:N1} GB' -f ($os.FreePhysicalMemory/1MB), ($os.TotalVisibleMemorySize/1MB)",
     lambda o: f"Right now you have {first(o)}. If things feel slow, closing some browser tabs helps."),
    ("What's my Windows version?", "(Get-CimInstance Win32_OperatingSystem).Caption + ' ' + (Get-CimInstance Win32_OperatingSystem).Version",
     lambda o: f"You're on {first(o)}."),
    ("How long has my laptop been on?",
     "$u = (Get-Date) - (Get-CimInstance Win32_OperatingSystem).LastBootUpTime; '{0} days {1} hours {2} minutes' -f $u.Days, $u.Hours, $u.Minutes",
     lambda o: f"Your laptop has been on for {first(o)} since the last restart."),
    ("Which processor do I have?", "(Get-CimInstance Win32_Processor).Name",
     lambda o: f"Your processor is {first(o)}."),
    ("How many CPU cores do I have?", "(Get-CimInstance Win32_Processor).NumberOfCores",
     lambda o: f"You have {first(o)} CPU cores."),
    ("Is Ollama running? Which models do I have?", "ollama list",
     lambda o: "Yes, Ollama is running. Your models:\n" + "\n".join(
         f"- {l.split()[0]} ({' '.join(l.split()[2:4])})" for l in lines(o)[1:] if l.split())),
    ("Which Ollama models are installed?", "ollama list",
     lambda o: "Installed models:\n" + "\n".join(
         f"- {l.split()[0]} ({' '.join(l.split()[2:4])})" for l in lines(o)[1:] if l.split())),
    ("What's the battery status?",
     "Get-CimInstance Win32_Battery | ForEach-Object { '{0}% ({1})' -f $_.EstimatedChargeRemaining, @{1='on battery';2='plugged in'}[[int]$_.BatteryStatus] }",
     lambda o: f"Battery is at {first(o)}." if first(o) else "I couldn't find a battery, so this is probably a desktop."),
    ("How much free space is on my C drive?",
     "$d = Get-PSDrive C; '{0:N1} GB free of {1:N1} GB' -f ($d.Free/1GB), (($d.Used+$d.Free)/1GB)",
     lambda o: f"Your C drive has {first(o)}."),
    ("Which Python version do I have?", "python --version",
     lambda o: f"You have {first(o)}."),
    ("Which version of git do I have?", "git --version",
     lambda o: f"You have {first(o)}."),
    ("Who am I logged in as?", "whoami",
     lambda o: f"You're logged in as {first(o)}."),
    ("Show me the top 5 processes using the most memory.",
     "Get-Process | Sort-Object WorkingSet64 -Descending | Select-Object -First 5 | ForEach-Object { '{0}: {1:N0} MB' -f $_.Name, ($_.WorkingSet64/1MB) }",
     lambda o: "Top 5 by memory:\n" + "\n".join(f"- {l.strip()}" for l in lines(o)[:5])),
    ("Which pip packages are installed in this venv?",
     r".\.venv\Scripts\python.exe -m pip list --format=freeze",
     lambda o: f"There are {len(lines(o))} packages. Some of the main ones: " + ", ".join(
         l.split("==")[0] for l in lines(o) if l.split("==")[0].lower() in
         {"openai", "httpx", "numpy", "sounddevice", "edge-tts", "onnx-asr", "onnxruntime", "kaggle", "modal"}) + "."),
]


def main():
    system = jarvis.system_prompt()
    tools._always_allow.add("run_command")
    done = set()
    if OUT.exists():
        done = {json.loads(l)["messages"][1]["content"] for l in OUT.read_text(encoding="utf-8").splitlines() if l.strip()}
    n = 0
    with OUT.open("a", encoding="utf-8") as f:
        for prompt, cmd, reply in CASES:
            if prompt in done:
                continue
            out = tools.run_command(cmd, timeout=240)
            if not out.startswith("exit code 0"):
                print(f"skipped {prompt!r}: {out[:120]!r}")
                continue
            try:
                answer = reply(out)
            except Exception as e:
                print(f"skipped {prompt!r}: {e}")
                continue
            if re.search(r":\s*\.?$|\(\s*\)", answer):
                print(f"skipped {prompt!r}: empty reply {answer!r}")
                continue
            msgs = [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"type": "function", "function": {"name": "run_command", "arguments": {"command": cmd}}}]},
                {"role": "tool", "content": out[:4000]},
                {"role": "assistant", "content": answer},
            ]
            f.write(json.dumps({"messages": msgs, "tools": tools.SCHEMAS}, ensure_ascii=False) + "\n")
            n += 1
            print(f"ok  {prompt!r} -> {answer[:90]!r}")
        n += other_cases(f, system, done)
    print(f"Added {n} hand-written tool examples.")


# Other tools. (prompt, tool, args, reply). reply = fixed text, or None to let the base model write the
# final answer from the real tool output (used for web results). Writes/opens/memory are simulated.
OTHER = [
    ("Remember that my exam is on Monday.", "remember", {"fact": "User's exam is on Monday."},
     "Got it, I'll remember your exam is on Monday. All the best, bro!"),
    ("Remember I prefer Python over Java.", "remember", {"fact": "User prefers Python over Java."},
     "Noted: Python over Java. I'll keep that in mind for code examples."),
    ("Note that I'm working on a project called MineGuard.", "remember",
     {"fact": "User is working on a project called MineGuard."}, "Saved. MineGuard is on my radar now."),
    ("Remember my hackathon is on the 20th.", "remember", {"fact": "User's hackathon is on the 20th."},
     "Done, your hackathon is on the 20th. Want a prep checklist closer to the date?"),
    ("Remember that I sleep around 1 am, so don't schedule things early.", "remember",
     {"fact": "User sleeps around 1 am; avoid scheduling things early in the morning."},
     "Saved. I won't suggest early-morning plans."),
    ("Save this: my favourite language is Python.", "remember", {"fact": "User's favourite language is Python."},
     "Saved to memory."),
    ("Open YouTube.", "open_target", {"target": "https://www.youtube.com"}, "Opening YouTube."),
    ("Play some lofi music on YouTube.", "open_target",
     {"target": "https://www.youtube.com/results?search_query=lofi+hip+hop+music"},
     "Opening lofi music on YouTube. Enjoy, bro."),
    ("Open GitHub for me.", "open_target", {"target": "https://github.com"}, "Opening GitHub."),
    ("Open Notepad.", "open_target", {"target": "notepad"}, "Notepad is open."),
    ("Open calculator.", "open_target", {"target": "calc"}, "Calculator is open."),
    ("Open my Downloads folder.", "open_target", {"target": str(pathlib.Path.home() / "Downloads")},
     "Opened your Downloads folder."),
    ("Open the Kaggle website.", "open_target", {"target": "https://www.kaggle.com"}, "Opening Kaggle."),
    ("Open ChatGPT.", "open_target", {"target": "https://chat.openai.com"}, "Opening ChatGPT in your browser."),
    ("Open Spotify.", "open_target", {"target": "spotify:"}, "Opening Spotify."),
    ("What is the weather in Dharwad today?", "web_search", {"query": "Dharwad weather today"}, None),
    ("Find out what LoRA fine-tuning is and summarize it.", "web_search", {"query": "LoRA fine-tuning explained"}, None),
    ("What's the latest version of Python?", "web_search", {"query": "latest Python version release"}, None),
    ("Who is the CEO of OpenAI right now?", "web_search", {"query": "OpenAI CEO"}, None),
    ("Any big AI news today?", "web_search", {"query": "AI news today"}, None),
]


def other_cases(f, system: str, done: set) -> int:
    from openai import OpenAI
    import make_tool_data
    client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama", timeout=1200)
    n = 0
    for prompt, tool, args, reply in OTHER:
        if prompt in done:
            continue
        result = make_tool_data.sandbox_call(tool, json.dumps(args))[:4000]
        msgs = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": "", "tool_calls": [
                {"type": "function", "function": {"name": tool, "arguments": args}}]},
            {"role": "tool", "content": result},
        ]
        if reply is None:
            api_msgs = [{"role": "system", "content": system + make_tool_data.SHORT}, {"role": "user", "content": prompt},
                        {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function",
                         "function": {"name": tool, "arguments": json.dumps(args)}}]},
                        {"role": "tool", "tool_call_id": "call_1", "content": result}]
            try:
                r = client.chat.completions.create(model=make_tool_data.MODEL, messages=api_msgs,
                                                   temperature=0.6, max_tokens=600)
                reply = (r.choices[0].message.content or "").strip()
            except Exception as e:
                print(f"skipped {prompt!r}: {e}")
                continue
            if not reply or "tool_call" in reply:
                print(f"skipped {prompt!r}: bad reply")
                continue
        msgs.append({"role": "assistant", "content": reply})
        f.write(json.dumps({"messages": msgs, "tools": tools.SCHEMAS}, ensure_ascii=False) + "\n")
        f.flush()
        n += 1
        print(f"ok  {prompt!r} -> {reply[:90]!r}")
    return n


if __name__ == "__main__":
    main()
