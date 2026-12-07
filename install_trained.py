r"""
Install the JARVIS model you trained on Kaggle into Ollama.

1. Download jarvis-q4_k_m.gguf from your Kaggle notebook's Output tab.
2. Put it in this jarvis_llm folder.
3. Run:  .\.venv\Scripts\python.exe install_trained.py

It copies the chat format (incl. tool calling) from qwen3:4b-instruct, points it at your trained file,
and rebuilds the "jarvis" model. Your old model stays available as "qwen3:4b-instruct" if you want to go back:
just edit Modelfile's FROM line back to qwen3:4b-instruct and run "ollama create jarvis -f Modelfile".
"""

import os
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
OLLAMA = pathlib.Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"
if not OLLAMA.exists():
    OLLAMA = pathlib.Path("ollama")


def main():
    ggufs = sorted(HERE.glob("*.gguf"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not ggufs:
        sys.exit("No .gguf file found in this folder. Download jarvis-q4_k_m.gguf from Kaggle and put it here.")
    gguf = ggufs[0]
    print(f"Using {gguf.name} ({gguf.stat().st_size / 1e9:.2f} GB)")

    base = subprocess.run([str(OLLAMA), "show", "--modelfile", "qwen3:4b-instruct"],
                          capture_output=True, text=True, encoding="utf-8")
    if base.returncode != 0:
        sys.exit("Couldn't read qwen3:4b-instruct from Ollama. Open Ollama from the Start menu and try again.\n"
                 + base.stderr)

    ours = ("FROM ", "PARAMETER num_ctx", "PARAMETER temperature", "PARAMETER top_p")
    lines = [l for l in base.stdout.splitlines() if not l.startswith(ours)]
    modelfile = HERE / "Modelfile.trained"
    # Relative path: the folder name has spaces, and Ollama resolves FROM relative to the Modelfile.
    modelfile.write_text("\n".join([f"FROM ./{gguf.name}"] + lines + [
        "PARAMETER num_ctx 8192", "PARAMETER temperature 0.6", "PARAMETER top_p 0.95"]) + "\n", encoding="utf-8")

    r = subprocess.run([str(OLLAMA), "create", "jarvis", "-f", modelfile.name], cwd=HERE)
    if r.returncode != 0:
        sys.exit("ollama create failed (see above).")
    print("\nDone! 'jarvis' is now your trained model. Start JARVIS as usual:\n"
          "  .\\.venv\\Scripts\\python.exe jarvis.py")


if __name__ == "__main__":
    main()
