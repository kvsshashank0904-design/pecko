"""Make a secret API key for your JARVIS server, store it in Modal and in .env (run once, after `modal setup`)."""

import pathlib
import secrets
import subprocess
import sys

HERE = pathlib.Path(__file__).parent
env = HERE / ".env"

lines = env.read_text(encoding="utf-8-sig").splitlines() if env.exists() else []
key = next((l.split("=", 1)[1].strip() for l in lines if l.startswith("JARVIS_API_KEY=")), None)
if not key or key == "paste-your-key-here":
    key = secrets.token_urlsafe(32)
    lines = [l for l in lines if not l.startswith("JARVIS_API_KEY=")] + [f"JARVIS_API_KEY={key}"]
if not any(l.startswith("JARVIS_URL=") for l in lines):
    lines.insert(0, "JARVIS_URL=https://YOUR-WORKSPACE--jarvis-llm-serve.modal.run/v1")
env.write_text("\n".join(lines) + "\n", encoding="utf-8")

subprocess.run([sys.executable, "-m", "modal", "secret", "create", "jarvis-api-key", f"JARVIS_API_KEY={key}", "--force"], check=True)
print("API key saved in Modal (secret 'jarvis-api-key') and in .env. After deploying, put the URL in .env.")
