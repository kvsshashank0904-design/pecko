# Train JARVIS on Kaggle (free)

Training happens on Kaggle's GPU and Kaggle's internet. The only download on **your** data plan is the finished model (about 2.5 GB) at the end.

## Before training day

1. **Finish the training answers** on your laptop. Open Ollama from the Start menu, then:
   ```powershell
   .\.venv\Scripts\python.exe make_data_local.py
   ```
   It takes about 2–4 hours, uses no internet, and can be stopped and resumed.
2. **Skim `data\generated.jsonl`** and delete any line with a bad answer.
3. **Build the upload pack:**
   ```powershell
   .\.venv\Scripts\python.exe kaggle\prepare_upload.py
   ```
   This creates `kaggle\jarvis-data.zip` (a few hundred KB).

## On kaggle.com (one time)

4. **Sign up**, then go to **Settings → Phone verification**. You need this for GPU and internet access in notebooks.
5. **Datasets → New Dataset:** upload `jarvis-data.zip`, name it `jarvis-data`, and keep it **Private**. It contains your About Me.

## Training day

6. **Code → New Notebook → File → Import Notebook:** choose `kaggle\jarvis_train.ipynb`.
7. **Right-hand panel:**
   - **Add Input:** your `jarvis-data` dataset.
   - **Settings → Accelerator:** GPU T4 x2.
   - **Settings → Internet:** On.
8. **Run All.** It takes about 1–2 hours. Step 8 in the notebook prints a few test answers so you can see the new JARVIS.
9. **Output tab:** download `jarvis-q4_k_m.gguf` (about 2.5 GB, **check your daily data first**). Put it in the `jarvis_llm` folder.

## Back on your laptop

10. Open Ollama, then run:
    ```powershell
    .\.venv\Scripts\python.exe install_trained.py
    ```
    `jarvis` is now your own trained model. Start JARVIS as usual.

**To go back to the untrained model:** run `ollama create jarvis -f Modelfile`. It still uses `qwen3:4b-instruct`.

## What goes into training

| Data | Amount | Weight |
|---|---|---|
| Your generated answers (`generated.jsonl`) | ~180 | ×3 |
| Your own examples, those that answer directly | 28 | ×3 |
| JARVIS identity examples | 18 | ×3 |
| Tulu 3: instruction following | 1,500 | ×1 |
| SQuAD: answering from a passage | 300 | ×1 |
| HotpotQA: answering from several documents | 300 | ×1 |

Change the amounts in the notebook's **Settings** cell (`SAMPLES`, `MY_DATA_REPEAT`).
