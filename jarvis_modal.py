"""
JARVIS on Modal: build, train and host your own language model.

Steps (run from this folder; "modal" means .\.venv\Scripts\python.exe -m modal):
    modal run jarvis_modal.py::download        # 1. copy the base model into your Modal volume
    modal run jarvis_modal.py::generate        # 2. make training data -> data/generated.jsonl
    modal run jarvis_modal.py::finetune        # 3. LoRA fine-tune + merge -> your JARVIS model
    modal deploy jarvis_modal.py               # 4. host it as a private API (scales to zero)

Everything heavy runs on Modal GPUs. Your laptop only sends commands.
"""

import json
import os
import pathlib

import modal

# ---------------------------------------------------------------------------
# Settings. Change BASE_MODEL to use a bigger/smarter brain (costs more):
#   "Qwen/Qwen3-8B"   -> default, good balance, serve on L40S
#   "Qwen/Qwen3-14B"  -> smarter, train on H100, serve on L40S/A100-80GB
#   "Qwen/Qwen3-32B"  -> much smarter, train and serve on H100 (burns credits fast)
# After changing it, run all four steps again.
# ---------------------------------------------------------------------------
BASE_MODEL = "Qwen/Qwen3-8B"
TRAIN_GPU = "L40S"           # 48 GB; "A100-80GB"/"H100" are faster but need a card on file at Modal
SERVE_GPU = "L40S"
MAX_CONTEXT = 32768          # tokens of conversation the served model can see
SAMPLES_PER_PROMPT = 2       # how many answers to generate per line of prompts.txt
EPOCHS = 2
LEARNING_RATE = 1e-4
LORA_RANK = 16
IDLE_SHUTDOWN_SECONDS = 300  # server switches off after 5 idle minutes (saves credits)

APP_NAME = "jarvis-llm"
VOL_PATH = "/vol"
BASE_DIR = f"{VOL_PATH}/models/base"
ADAPTER_DIR = f"{VOL_PATH}/models/jarvis-lora"
MERGED_DIR = f"{VOL_PATH}/models/jarvis-merged"

HERE = pathlib.Path(__file__).parent
DATA_DIR = HERE / "data"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name("jarvis-vol", create_if_missing=True)

download_image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub")

vllm_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .pip_install("vllm", "huggingface_hub")
)

train_image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "torch", "transformers", "peft", "accelerate", "huggingface_hub", "safetensors"
)


# ---------------------------------------------------------------------------
# 1. Download the base model into the volume (once).
# ---------------------------------------------------------------------------
@app.function(image=download_image, volumes={VOL_PATH: vol}, timeout=60 * 60)
def download_base():
    from huggingface_hub import snapshot_download

    if os.path.exists(f"{BASE_DIR}/config.json") and _base_matches():
        print(f"Base model already present: {BASE_MODEL}")
        return
    snapshot_download(BASE_MODEL, local_dir=BASE_DIR, ignore_patterns=["*.pth", "original/*"])
    pathlib.Path(f"{BASE_DIR}/SOURCE").write_text(BASE_MODEL)
    vol.commit()
    print(f"Downloaded {BASE_MODEL} to {BASE_DIR}")


def _base_matches() -> bool:
    src = pathlib.Path(f"{BASE_DIR}/SOURCE")
    return src.exists() and src.read_text().strip() == BASE_MODEL


@app.local_entrypoint()
def download():
    download_base.remote()


# ---------------------------------------------------------------------------
# 2. Generate training data: the base model answers prompts.txt *as JARVIS*
#    (with the persona as a system prompt). We then train WITHOUT the system
#    prompt, so the JARVIS personality becomes the model's default nature.
#    Its step-by-step reasoning is kept, so the model keeps its ability to think.
# ---------------------------------------------------------------------------
@app.function(image=vllm_image, gpu=SERVE_GPU, volumes={VOL_PATH: vol}, timeout=2 * 60 * 60)
def generate_data(persona: str, prompts: list[str], samples: int) -> list[dict]:
    from vllm import LLM, SamplingParams

    vol.reload()
    llm = LLM(model=BASE_DIR, max_model_len=8192, gpu_memory_utilization=0.90)
    convs, users = [], []
    for p in prompts:
        for _ in range(samples):
            convs.append([{"role": "system", "content": persona}, {"role": "user", "content": p}])
            users.append(p)

    params = SamplingParams(temperature=0.7, top_p=0.9, max_tokens=4096)
    outs = llm.chat(convs, params, chat_template_kwargs={"enable_thinking": True})

    banned = ("system prompt", "the instructions say", "i was told to", "qwen", "alibaba", "tongyi")
    examples, dropped = [], 0
    for user, out in zip(users, outs):
        o = out.outputs[0]
        text = o.text
        if o.finish_reason == "length" or "</think>" not in text:
            dropped += 1
            continue
        reasoning, answer = text.split("</think>", 1)
        reasoning = reasoning.replace("<think>", "").strip()
        answer = answer.strip()
        if not answer or any(b in (reasoning + answer).lower() for b in banned):
            dropped += 1
            continue
        examples.append({"messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": answer, "reasoning_content": reasoning},
        ]})
    print(f"Kept {len(examples)} examples, dropped {dropped}.")
    return examples


@app.local_entrypoint()
def generate():
    persona = (DATA_DIR / "persona.txt").read_text(encoding="utf-8")
    prompts = [
        line.strip()
        for line in (DATA_DIR / "prompts.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    print(f"Generating {len(prompts) * SAMPLES_PER_PROMPT} answers on Modal...")
    examples = generate_data.remote(persona, prompts, SAMPLES_PER_PROMPT)
    out = DATA_DIR / "generated.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(f"Saved {len(examples)} examples to {out}. Read a few, delete bad lines, then run finetune.")


# ---------------------------------------------------------------------------
# 3. LoRA fine-tune, then merge the adapter into a full standalone model.
# ---------------------------------------------------------------------------
@app.function(image=train_image, gpu=TRAIN_GPU, volumes={VOL_PATH: vol}, timeout=4 * 60 * 60)
def train_lora(examples: list[dict]):
    import math
    import random
    import shutil

    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    vol.reload()
    torch.manual_seed(0)
    random.seed(0)
    max_len = 4096

    tok = AutoTokenizer.from_pretrained(BASE_DIR)

    def encode(ex):
        msgs = ex["messages"]
        full = tok.apply_chat_template(msgs, tokenize=False)
        prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
        ids = tok(full, add_special_tokens=False)["input_ids"][:max_len]
        labels = list(ids)
        if full.startswith(prompt):  # only learn the assistant's reply, not the question
            n = len(tok(prompt, add_special_tokens=False)["input_ids"])
            labels[:n] = [-100] * min(n, len(labels))
        return ids, labels

    data = [encode(ex) for ex in examples]
    data = [d for d in data if any(l != -100 for l in d[1])]
    print(f"Training on {len(data)} examples for {EPOCHS} epochs.")

    model = AutoModelForCausalLM.from_pretrained(BASE_DIR, dtype=torch.bfloat16, device_map="cuda")
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=LORA_RANK, lora_alpha=LORA_RANK * 2, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    ))
    model.print_trainable_parameters()

    accum = 8
    steps = math.ceil(len(data) * EPOCHS / accum)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LEARNING_RATE, weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, max(1, steps // 20), steps)

    model.train()
    step, running = 0, 0.0
    for epoch in range(EPOCHS):
        random.shuffle(data)
        for i, (ids, labels) in enumerate(data):
            x = torch.tensor([ids], device="cuda")
            y = torch.tensor([labels], device="cuda")
            loss = model(input_ids=x, labels=y).loss / accum
            loss.backward()
            running += loss.item()
            if (i + 1) % accum == 0 or i == len(data) - 1:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                step += 1
                if step % 5 == 0 or step == steps:
                    print(f"epoch {epoch + 1} step {step}/{steps} loss {running / 5:.4f}")
                    running = 0.0

    model.save_pretrained(ADAPTER_DIR)
    del model, opt
    torch.cuda.empty_cache()

    print("Merging LoRA into the base model...")
    base = AutoModelForCausalLM.from_pretrained(BASE_DIR, dtype=torch.bfloat16, device_map="cuda")
    merged = PeftModel.from_pretrained(base, ADAPTER_DIR).merge_and_unload()
    if os.path.exists(MERGED_DIR):
        shutil.rmtree(MERGED_DIR)
    merged.save_pretrained(MERGED_DIR, safe_serialization=True)
    tok.save_pretrained(MERGED_DIR)
    for extra in ("generation_config.json",):
        if os.path.exists(f"{BASE_DIR}/{extra}"):
            shutil.copy(f"{BASE_DIR}/{extra}", f"{MERGED_DIR}/{extra}")
    vol.commit()
    print(f"JARVIS model saved to {MERGED_DIR}")


@app.local_entrypoint()
def finetune(identity_repeats: int = 3):
    examples = []
    gen = DATA_DIR / "generated.jsonl"
    if not gen.exists():
        raise SystemExit("data/generated.jsonl not found. Run the generate step first.")
    for path, repeat in ((gen, 1), (DATA_DIR / "identity.jsonl", identity_repeats)):
        rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        examples += rows * repeat
    print(f"Sending {len(examples)} examples to Modal for training...")
    train_lora.remote(examples)


# ---------------------------------------------------------------------------
# 4. Serve JARVIS as an OpenAI-compatible API, protected by your API key.
#    URL looks like: https://<your-workspace>--jarvis-llm-serve.modal.run/v1
#    Uses the fine-tuned model if it exists, otherwise the plain base model.
# ---------------------------------------------------------------------------
@app.function(
    image=vllm_image,
    gpu=SERVE_GPU,
    volumes={VOL_PATH: vol},
    secrets=[modal.Secret.from_name("jarvis-api-key")],
    scaledown_window=IDLE_SHUTDOWN_SECONDS,
    timeout=60 * 60,
)
@modal.concurrent(max_inputs=16)
@modal.web_server(port=8000, startup_timeout=20 * 60)
def serve():
    import subprocess

    model = MERGED_DIR if os.path.exists(f"{MERGED_DIR}/config.json") else BASE_DIR
    print(f"Serving {model}")
    subprocess.Popen([
        "vllm", "serve", model,
        "--served-model-name", "jarvis",
        "--host", "0.0.0.0", "--port", "8000",
        "--api-key", os.environ["JARVIS_API_KEY"],
        "--max-model-len", str(MAX_CONTEXT),
        "--gpu-memory-utilization", "0.90",
        "--enable-auto-tool-choice", "--tool-call-parser", "hermes",
        "--reasoning-parser", "qwen3",
    ])
