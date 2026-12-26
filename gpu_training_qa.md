# GPU questions for training the local models

Written 2026-12-24. The numbers come from this machine, the two profiles and the sources at the end. Facts I have not tested are marked **(not tested)**.

## Question 1: Do we really need a rented GPU to train a model that later runs on my GPU?

**Short answer: yes, but only once, for a few hours, and only for the training itself. The trained result runs on your laptop exactly as the models do now.**

### Why training needs a big GPU
- The executor (`Qwen3-Coder-30B-A3B`) has 30.5 billion weights. In bf16, the precision used for training, those weights take **about 61 GB**. Your laptop has a 4 GB GPU and 32 GB of RAM, so it can't even hold the model for training.
- At inference we get away with a 4-bit quantized copy (18 GB) and keep most of it in RAM (`--n-cpu-moe`). Training can't work that way: it needs the full-precision weights plus memory for gradients and activations. Unsloth reports about 63 GB for this model and recommends against 4-bit training for MoE models.
- The planner (`Qwen3.6-35B-A3B`) is bigger still. Both profiles set `min_vram_gb: 80`.

### Why the result still runs on your GPU
- LoRA training doesn't change the 61 GB of weights. It produces a small **adapter**: at rank 16 on the attention layers, about **13 million numbers, roughly 27 MB**.
- llama.cpp can load that adapter on top of the Q4 file you already use: `llama-server -m Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf --lora adapter.gguf`. Your checkout has `convert_lora_to_gguf.py`, and its converter supports Qwen3 MoE (`conversion/qwen.py`).
- So RAM, VRAM and context size stay the same as today. Speed should be close to today's, but adapters add some work per token. **(not tested)** We measure that before using it daily, and if it is slow we merge the adapter into a new Q4 file on the rented machine.

### But first: we may not need training at all
- 5 of the 8 executor failures on the 10 real-commit tasks **made no edit**; the model stopped after lines like "Let me see the rest of this file:". That points to the loop, prompt or template, not missing skill. Fixing it is free.
- Training a few hundred examples mostly teaches *behaviour*: stay in scope, verify, recover. It adds little knowledge or raw intelligence, and it doesn't make tokens per second faster.
- The plan's order still holds: free fixes, then a proper benchmark, then train only if the remaining failures are behavioural. A newer base model may also beat a trained old one for free.

### Rough cost
- Rollouts plus a pilot training run take about 15–30 GPU-hours on one 80–96 GB card. At RunPod's listed $2.69–$2.89 per hour, that is **about $40–$90**. This is my estimate, so I suggest a hard cap of $100. Nothing runs until you approve it.

## Question 2: Is Google Colab's free GPU useful?

**For training these two models: no. For a free practice run of the whole route on a small model: yes.**

### Why free Colab can't train these models
| What training needs | What free Colab gives |
|---|---|
| About 61–63 GB of GPU memory for bf16 LoRA | A T4 with 16 GB, about 15 GB usable |
| RAM to load 61 GB of weights | About 12.7 GB of system RAM |
| bf16 support | The T4 is an older card without fast bf16 (fp16 only) |
| Training runs of many hours | Sessions of up to about 12 hours, which can disconnect early, and no guaranteed GPU |

- Even 4-bit QLoRA of the 30B model needs about 17.5 GB, which is more than the T4 has, and Unsloth says 4-bit MoE training isn't recommended yet.
- **Kaggle** (the other free option, about 30 GPU-hours a week, 2×T4 = 32 GB) is also far short of 63 GB.

### What free Colab is useful for
1. **A practice run of the whole route, for free.** Train a LoRA on a *small* model of the same chat format, convert it with `convert_lora_to_gguf.py`, load it in your llama-server with `--lora`, and check that its tool calls still parse. This proves the export route (plan Phase 4, item 21) before any money is spent. The small model's results don't carry over to the 30B model; only the plumbing is tested.
2. **Checking the real tokenizer.** `train.py --dry-run` with the model's real tokenizer, to confirm the loss masks line up token for token. This doesn't need a GPU; we can also just install `transformers` locally.

## Question 3: How do we connect this machine and Claude Code so training actually changes the local model?

The goal is the same for any GPU: **the adapter that comes out must be loaded by your local llama-server and then beat the stock model on the benchmark.** Only the way the GPU is controlled differs.

### Option A: rented GPU (RunPod or similar), recommended for the real training
Rented machines allow SSH, so Claude Code can run every step from this terminal:

1. **You:** approve a budget (for example $100), set `gpu_budget` in `config/sources.local.json`, start an 80–96 GB pod and give me its SSH address. Starting the pod is your action, every time.
2. **Claude, from here:**
   - `rsync` only the task clones, `data/train.jsonl`, `scripts/`, `profiles/`, `config/chat_templates/` and `config/opencode_tools.json`. Never whole project folders.
   - Install PyTorch, PEFT and Transformers on the pod, then run `python3 scripts/train.py --dry-run` and show you the loss masks.
   - Run the rollouts (`scripts/rollout.py`) and training (`scripts/train.py`) over SSH and watch the validation loss.
   - Copy back only `runs/pilot/best_adapter/`, which is tens of MB.
3. **Claude, locally:**
   - `python3 ~/llama.cpp/convert_lora_to_gguf.py runs/pilot/best_adapter --base-model-id Qwen/Qwen3-Coder-30B-A3B-Instruct --outfile runs/pilot/executor-lora.gguf`
   - Start the executor with `--lora runs/pilot/executor-lora.gguf` on a test port and rerun `scripts/run_eval.py` with the same settings as the baseline.
4. **Decide:** if the pass rate rises by 10+ points with no new scope violations, false pass claims or invalid tool calls, add `--lora` to `~/start-coder-30b.sh` so `addy` uses it. Otherwise delete the adapter; the stock model never changed.
5. **You:** stop the pod as soon as the files are copied back, so billing ends.

### Option B: free Colab, only for the small practice run
Colab's free tier **does not allow SSH or remote control**: Google's FAQ lists it as disallowed and may end such sessions. So Claude Code can't drive Colab directly. The safe route goes through files:

1. **Claude:** writes a notebook (`notebooks/colab_practice.ipynb`) that installs the tools, trains the small model on a small dataset with no private code, and saves the adapter.
2. **You:** open it in Colab and choose *Runtime → Run all*. Move the files with Google Drive or download them yourself. I can upload to and download from your Google Drive with the Drive connector, but only after you say yes, because that puts the files on Google's servers. Training data from your own repos must not go there without your explicit OK.
3. **Claude:** downloads the adapter, converts it, loads it with `--lora` on the matching small base model, and runs the smoke test.

### What I will not do
- Run the training, or start or stop anything that bills, without your yes for that run.
- Use SSH tunnels or other tricks to control free Colab; that breaks its terms.
- Upload your private repo code to any outside service without your explicit OK.
- Train on output from Claude, GPT, Gemini or an unknown model (AGENTS.md rule 1).

## Recommended order
1. **Free, local:** finish the benchmark reruns and loop fixes (plan Phases 0–2). This needs the llama server for a few hours.
2. **Free, optional:** the Colab practice run on a small model, to prove `--lora` works in your setup.
3. **Paid, only if 1 shows behavioural failures:** one RunPod pilot under a hard cap, driven over SSH as in Option A.

## Sources
- [Unsloth: faster MoE training (63 GB bf16 LoRA for Qwen3-30B-A3B; 4-bit MoE not recommended)](https://unsloth.ai/docs/basics/faster-moe)
- [Qwen docs: Unsloth fine-tuning (17.5 GB 4-bit figure)](https://qwen.readthedocs.io/en/latest/training/unsloth.html)
- [Google Colab FAQ (free-tier limits; SSH and remote desktop disallowed)](https://research.google.com/colaboratory/faq.html)
- [Colab GPU features (T4 has about 15 GB usable)](https://mccormickml.com/2024/04/23/colab-gpus-features-and-pricing/)
- [Free cloud GPUs in 2026 (Kaggle quota)](https://gpuperhour.com/blog/free-cloud-gpus-and-credits)
- [Introducing GGUF-my-LoRA (convert PEFT adapters, load with `--lora`)](https://huggingface.co/blog/ngxson/gguf-my-lora)
- [Example of `llama-server -m <Q4 base> --lora <adapter>.gguf`](https://huggingface.co/Extr/qwen36-blueprint-lora-gguf)
- [RunPod pricing](https://www.runpod.io/pricing)
- llama.cpp server README in your checkout: `~/llama.cpp/tools/server/README.md` (`--lora`, `--lora-scaled`, `POST /lora-adapters`)
