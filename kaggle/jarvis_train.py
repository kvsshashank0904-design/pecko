# %% [markdown]
# # JARVIS training notebook (Kaggle, free GPU)
#
# Fine-tunes **Qwen3-4B-Instruct-2507** (the same model JARVIS runs on in Ollama) with LoRA on:
# - **your data** (uploaded as the private Kaggle dataset `jarvis-data`), counted 3x so your style wins
# - **public data**: Tulu 3 (instruction following), SQuAD and HotpotQA (answering from documents)
#
# Output: `jarvis-q4_k_m.gguf` (~2.5 GB) in the Output tab. Download it and run `install_trained.py` on your laptop.
#
# **Before running** (right-hand panel → Settings): Accelerator = **GPU T4 x2** (or P100), Internet = **On**.
# Then **Run All**. It takes roughly 1–2 hours. All downloads here use Kaggle's internet, not yours.

# %%
# 1. Check internet (Kaggle turns it off until your phone number is verified), then install Unsloth.
import socket
try:
    socket.create_connection(("pypi.org", 443), timeout=10).close()
except OSError:
    raise SystemExit("No internet in this notebook. Verify your phone number at kaggle.com -> Settings, "
                     "then turn Internet On (right panel) and run again.")
!pip install -q unsloth

# %%
# 2. Settings: change these if you like.
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # use one GPU; the trainer here doesn't need two
BASE_MODEL = "unsloth/Qwen3-4B-Instruct-2507"
MAX_LEN = 4096          # longest example (in tokens); tool examples carry the tool list, so they are long
MY_DATA_REPEAT = 3      # your data is shown this many times, so it outweighs the public data
SAMPLES = {"tulu3": 1500, "squad": 300, "hotpotqa": 300}  # how many public examples to take
EPOCHS = 1
LEARNING_RATE = 2e-4
LORA_RANK = 16
SEED = 3407

# %%
# 3. Data helpers: turn each public dataset's records into chat examples.
import glob, json, random

def from_tulu(rec):
    msgs = [m for m in rec.get("messages", []) if m.get("role") in ("system", "user", "assistant")]
    if len(msgs) < 2 or msgs[-1]["role"] != "assistant":
        return None
    text = " ".join(m["content"] for m in msgs)
    if len(text) > 6000 or not text.isascii():  # keep it short and English-ish
        return None
    return {"messages": msgs}

def from_squad(rec):
    answers = rec.get("answers", {}).get("text", [])
    if not answers:
        return None
    user = (f"Answer the question using only this passage.\n\nPassage: {rec['context']}\n\n"
            f"Question: {rec['question']}")
    return {"messages": [{"role": "user", "content": user},
                         {"role": "assistant", "content": f"According to the passage: {answers[0]}."}]}

def from_hotpot(rec, extra_paragraphs=2):
    ctx = rec.get("context", {})
    titles, sentences = ctx.get("title", []), ctx.get("sentences", [])
    needed = set(rec.get("supporting_facts", {}).get("title", []))
    paras, extras = [], 0
    for t, sents in zip(titles, sentences):
        if t in needed or extras < extra_paragraphs:
            extras += t not in needed
            paras.append(f"[{t}] " + "".join(sents))
    if not paras or not rec.get("answer"):
        return None
    user = ("Answer the question using these documents. Some may be irrelevant.\n\n" + "\n\n".join(paras)
            + f"\n\nQuestion: {rec['question']}")
    return {"messages": [{"role": "user", "content": user},
                         {"role": "assistant", "content": f"{rec['answer']}."}]}

def take(stream, fn, n, buffer=5000):
    out = []
    for rec in stream.shuffle(seed=SEED, buffer_size=buffer):
        ex = fn(rec)
        if ex:
            out.append(ex)
        if len(out) >= n:
            break
    return out

def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]

# %%
# 4. Load your data (from the jarvis-data dataset) and the public datasets.
from datasets import load_dataset, Dataset

mine = []
for path in glob.glob("/kaggle/input/**/*.jsonl", recursive=True):
    rows = load_jsonl(path)
    print(f"your data: {path} -> {len(rows)} examples")
    mine += rows
if not mine:
    raise SystemExit("Your jarvis-data dataset was not found. Click 'Add Input' and add it, then run again.")

public = []
sources = {
    "tulu3": (lambda: load_dataset("allenai/tulu-3-sft-mixture", split="train", streaming=True), from_tulu),
    "squad": (lambda: load_dataset("rajpurkar/squad", split="train", streaming=True), from_squad),
    "hotpotqa": (lambda: load_dataset("hotpotqa/hotpot_qa", "distractor", split="train", streaming=True), from_hotpot),
}
for name, (loader, fn) in sources.items():
    try:
        rows = take(loader(), fn, SAMPLES[name])
        print(f"public data: {name} -> {len(rows)} examples")
        public += rows
    except Exception as e:  # a dataset that moved or changed shouldn't stop the whole run
        print(f"public data: {name} SKIPPED ({type(e).__name__}: {e})")

all_examples = mine * MY_DATA_REPEAT + public
random.Random(SEED).shuffle(all_examples)
print(f"\nTotal training examples: {len(all_examples)} ({len(mine)} yours x{MY_DATA_REPEAT}, {len(public)} public)")

# %%
# 5. Load the base model in 4-bit and add LoRA adapters (only ~1% of the weights get trained).
from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained(model_name=BASE_MODEL, max_seq_length=MAX_LEN, load_in_4bit=True)
model = FastLanguageModel.get_peft_model(
    model, r=LORA_RANK, lora_alpha=LORA_RANK * 2, lora_dropout=0, bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    use_gradient_checkpointing="unsloth", random_state=SEED,
)

# %%
# 6. Turn the chats into training text using Qwen's chat format; drop any that are too long.
texts = []
for ex in all_examples:
    # Tool examples carry the tool list, so the model learns the exact tool-call format Ollama uses.
    t = tokenizer.apply_chat_template(ex["messages"], tools=ex.get("tools"), tokenize=False)
    if len(tokenizer(t, add_special_tokens=False)["input_ids"]) <= MAX_LEN:
        texts.append({"text": t})
dataset = Dataset.from_list(texts)
print(f"{len(dataset)} examples fit in {MAX_LEN} tokens")
print(dataset[0]["text"][:800])

# %%
# 7. Train. The model only learns from JARVIS's replies, not from the questions.
from trl import SFTTrainer, SFTConfig
from unsloth.chat_templates import train_on_responses_only

trainer = SFTTrainer(
    model=model, tokenizer=tokenizer, train_dataset=dataset,
    args=SFTConfig(
        dataset_text_field="text", per_device_train_batch_size=1, gradient_accumulation_steps=8,
        warmup_steps=10, num_train_epochs=EPOCHS, learning_rate=LEARNING_RATE, logging_steps=10,
        optim="adamw_8bit", weight_decay=0.01, lr_scheduler_type="linear", seed=SEED,
        output_dir="outputs", report_to="none",
    ),
)
trainer = train_on_responses_only(trainer, instruction_part="<|im_start|>user\n",
                                  response_part="<|im_start|>assistant\n")
stats = trainer.train()
print(stats)

# %%
# 8. Quick test: talk to the trained model.
FastLanguageModel.for_inference(model)
system = next((ex["messages"][0]["content"] for ex in mine if ex["messages"][0]["role"] == "system"),
              "You are JARVIS, a personal AI assistant.")
for q in ["Who are you?", "Bro, explain what an API is like I'm 10.", "What should I build for my next hackathon?"]:
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": q}]
    ids = tokenizer.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to("cuda")
    out = model.generate(input_ids=ids, max_new_tokens=300, temperature=0.7, top_p=0.9)
    print(f"Q: {q}\nA: {tokenizer.decode(out[0][ids.shape[1]:], skip_special_tokens=True)}\n")

# %%
# 9. Save: the small LoRA adapter (backup) and the ready-to-run GGUF file for Ollama (q4_k_m, ~2.5 GB).
import os, shutil
model.save_pretrained("jarvis_lora")
tokenizer.save_pretrained("jarvis_lora")
shutil.make_archive("/kaggle/working/jarvis_lora", "zip", "jarvis_lora")

model.save_pretrained_gguf("jarvis_gguf", tokenizer, quantization_method="q4_k_m")
ggufs = sorted(glob.glob("**/*.gguf", recursive=True), key=os.path.getsize, reverse=True)
q4 = [g for g in ggufs if "q4_k_m" in g.lower()] or ggufs
shutil.move(q4[0], "/kaggle/working/jarvis-q4_k_m.gguf")
for d in ("jarvis_gguf", "outputs"):  # free space so the Output tab only shows what you need
    shutil.rmtree(d, ignore_errors=True)
print("Saved:")
for f in os.listdir("/kaggle/working"):
    p = os.path.join("/kaggle/working", f)
    if os.path.isfile(p):
        print(f"  {f}  {os.path.getsize(p) / 1e9:.2f} GB")
print("\nDownload jarvis-q4_k_m.gguf from the Output tab, put it in your jarvis_llm folder, "
      "and run: .\\.venv\\Scripts\\python.exe install_trained.py")
