# Pecko: JARVIS, your own LLM

A personal AI assistant that runs on your own laptop: a fine-tuned Qwen3-4B model in Ollama, with tools
(files, PowerShell, web search, opening apps, long-term memory), voice, and a "Hey JARVIS" wake word.

| Part | File |
|------|------|
| Chat agent (streams replies, tools, memory) | `jarvis.py`, `tools.py` |
| Voice mode + hands-free wake word | `voice.py`, `wakeword.py` |
| Training data generation (on the laptop) | `make_data_local.py`, `make_tool_data.py`, `make_tool_handwritten.py` |
| Fine-tuning on Kaggle's free GPU | `kaggle/` |
| Install the trained model into Ollama | `install_trained.py` |

## Voice

```powershell
.\.venv\Scripts\python.exe voice.py          # press Enter, speak, hear the answer
.\.venv\Scripts\python.exe voice.py --wake   # hands-free: say "Hey JARVIS", then your request
```

Setup: `pip install -r requirements.txt` then `pip install openwakeword --no-deps`.
Speech-to-text is Whisper (via onnx-asr, offline); the voice is Microsoft's free neural "Ryan" voice
(online), falling back to the built-in Windows voice offline.

Your personal files (`data/personal/`, `memory.json`, generated training data) are never committed.

## Run JARVIS on this laptop (free, no internet needed except web search)

JARVIS runs locally in **Ollama**. `.env` already points at it (`http://localhost:11434/v1`, model `jarvis`).

```powershell
.\.venv\Scripts\python.exe jarvis.py
```

- If you get a connection error, open **Ollama** from the Start menu first and try again.
- The `jarvis` model is built from `Modelfile`. To change the base model (for example to `qwen3:4b-instruct`, which is faster because it doesn't think before answering), edit the `FROM` line, then run:
  ```powershell
  & "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe" create jarvis -f Modelfile
  ```
- Close Chrome and other heavy apps while using JARVIS. He needs about 3 GB of free RAM.

The rest of this README covers the Modal cloud version, which needs a card on file at Modal.

---

# Cloud version: fine-tuned and hosted on Modal

```
Your laptop (jarvis.py)  ──chat + tool calls──►  Modal GPU (vLLM server)  ──►  your JARVIS model
   reads/edits files, runs commands,                 private URL + API key        Qwen3-8B base,
   web search, opens apps, memory                    sleeps when idle             fine-tuned as JARVIS
```

- **Brain:** an open-source base model (`Qwen/Qwen3-8B`), fine-tuned with LoRA into JARVIS: his personality, his name, and the habit of thinking step by step.
- **Body:** `jarvis.py` on your laptop. It gives the brain tools: read, write and edit files, run PowerShell commands, find files, search the web, read web pages, open apps or sites, and keep a long-term memory. Every action that changes something asks you first.

## One-time setup

Run these in PowerShell, inside this folder. The `.venv` is already created and installed.

1. Log in to Modal (opens your browser; you claim the free credits there):
   ```powershell
   .\.venv\Scripts\python.exe -m modal setup
   ```
2. Create your secret API key (saved in Modal and in `.env`):
   ```powershell
   .\.venv\Scripts\python.exe setup_key.py
   ```

## Build JARVIS (about 1 hour, a few dollars of credit)

```powershell
.\.venv\Scripts\python.exe -m modal run jarvis_modal.py::download
```
Copies the base model (about 16 GB) into your Modal storage.

```powershell
.\.venv\Scripts\python.exe -m modal run jarvis_modal.py::generate
```
The base model answers every line of `data/prompts.txt` as JARVIS, which creates `data/generated.jsonl`. **Open that file and skim it.** Delete any line with a bad answer; this is your model's education.

```powershell
.\.venv\Scripts\python.exe -m modal run jarvis_modal.py::finetune
```
Trains JARVIS on that data plus `data/identity.jsonl`, then saves the finished model.

```powershell
.\.venv\Scripts\python.exe -m modal deploy jarvis_modal.py
```
Hosts it. The output shows a URL like `https://<you>--jarvis-llm-serve.modal.run`. Put it in `.env` as `JARVIS_URL=` and **add `/v1` at the end**.

> Tip: you can deploy straight after `download` to chat with the plain base model first. Once training finishes, run `deploy` again and it switches to the JARVIS model.

## Talk to him

```powershell
.\.venv\Scripts\python.exe jarvis.py
```
In the chat: `/think` shows his reasoning, `/memory` lists what he remembers, `/reset` clears the conversation, and `/exit` quits.
The first message after a quiet spell takes 1–3 minutes while the GPU server wakes up.

## Credits, roughly

Check modal.com/pricing for current rates.

| Step | GPU | Time | Cost |
|---|---|---|---|
| generate | L40S | ~15 min | < $1 |
| finetune | A100-80GB | ~20–40 min | ~$1–2 |
| chatting | L40S | while awake + 5 min | ~$2 per hour |

The server switches itself off after 5 idle minutes, so it costs nothing while you aren't using it. To stop it right away:
```powershell
.\.venv\Scripts\python.exe -m modal app stop jarvis-llm
```

## Making him smarter

- **Better data:** add more lines to `data/prompts.txt`, especially the kinds of tasks you do. Add hand-written examples to `data/identity.jsonl`. Then run generate and finetune again.
- **Bigger brain:** in `jarvis_modal.py`, set `BASE_MODEL` to `Qwen/Qwen3-14B` or `Qwen/Qwen3-32B` and use a bigger GPU (see the comments there). It will be much smarter, but it will use up your credits faster.
- **More tools:** add a function in `tools.py`, then add it to `SCHEMAS` and `FUNCTIONS`.

## Files

| File | What it is |
|---|---|
| `jarvis_modal.py` | Everything that runs on Modal: download, generate, finetune, serve |
| `jarvis.py` | The chat app on your laptop |
| `tools.py` | What JARVIS can do on your computer |
| `data/persona.txt` | Who JARVIS is (used for training and in the app) |
| `data/prompts.txt` | Questions used to create training data |
| `data/identity.jsonl` | Hand-written core examples (name, creator, honesty) |
| `setup_key.py` | Creates your private API key |
| `.env` | Your URL and key. **Never share it.** |
