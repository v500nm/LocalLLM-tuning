#!/usr/bin/env bash
set -euo pipefail

# Export an untuned or LoRA-tuned Hugging Face model to GGUF and import into Ollama.
# Reads model names from config/active.json and profiles/<active>.json.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="roundtrip"
ADAPTER_DIR=""
GGUF_ONLY="0"
QUANT="${QUANT:-Q4_K_M}"
LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-$HOME/llama.cpp}"
WORK_DIR="${WORK_DIR:-$ROOT_DIR/runs/export}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --roundtrip)
      MODE="roundtrip"
      shift
      ;;
    --adapter)
      MODE="tuned"
      ADAPTER_DIR="${2:?missing adapter path}"
      shift 2
      ;;
    --gguf-only)
      GGUF_ONLY="1"  # stop after quantizing; llama.cpp serves the file directly
      shift
      ;;
    --quant)
      QUANT="${2:?missing quant type}"
      shift 2
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

read -r HF_ID OLLAMA_BASE OLLAMA_TUNED < <(
  python3 - "$ROOT_DIR" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
active = json.loads((root / "config" / "active.json").read_text(encoding="utf-8"))["profile"]
prof = json.loads((root / "profiles" / f"{active}.json").read_text(encoding="utf-8"))["model"]
print(prof["hf_id"], prof["ollama_base"], prof["ollama_tuned"])
PY
)

TARGET_OLLAMA_NAME="$OLLAMA_TUNED"
if [[ "$MODE" == "roundtrip" ]]; then
  TARGET_OLLAMA_NAME="tuning-roundtrip"
fi

if [[ "$GGUF_ONLY" == 0 ]] && ! command -v ollama >/dev/null 2>&1; then
  echo "BLOCKED: ollama binary not found on PATH" >&2
  exit 2
fi

CONVERT_PY="$LLAMA_CPP_DIR/convert_hf_to_gguf.py"
QUANT_BIN="$(command -v llama-quantize || echo "$LLAMA_CPP_DIR/build/bin/llama-quantize")"
if [[ ! -f "$CONVERT_PY" ]] || [[ ! -x "$QUANT_BIN" ]]; then
  echo "BLOCKED: llama.cpp tools not found (CONVERT_PY=$CONVERT_PY, QUANT_BIN=$QUANT_BIN)" >&2
  exit 2
fi

mkdir -p "$WORK_DIR"
HF_EXPORT_DIR="$WORK_DIR/hf_model"
F16_GGUF="$WORK_DIR/model-f16.gguf"
QUANT_GGUF="$WORK_DIR/model-${QUANT}.gguf"
GENERATED_MODELFILE="$WORK_DIR/Modelfile"

python3 - "$HF_ID" "$ADAPTER_DIR" "$HF_EXPORT_DIR" <<'PY'
import sys
from pathlib import Path
hf_id, adapter_dir, out_dir = sys.argv[1], sys.argv[2], Path(sys.argv[3])
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

out_dir.mkdir(parents=True, exist_ok=True)
tokenizer = AutoTokenizer.from_pretrained(hf_id)
model = AutoModelForCausalLM.from_pretrained(hf_id, torch_dtype=torch.bfloat16, device_map="cpu")
if adapter_dir:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, adapter_dir).merge_and_unload()
model.save_pretrained(out_dir)
tokenizer.save_pretrained(out_dir)
PY

python3 "$CONVERT_PY" "$HF_EXPORT_DIR" --outfile "$F16_GGUF" --outtype bf16
"$QUANT_BIN" "$F16_GGUF" "$QUANT_GGUF" "$QUANT"
rm -f "$F16_GGUF"

if [[ "$GGUF_ONLY" == 1 ]]; then
  echo "Wrote $QUANT_GGUF"
  exit 0
fi

{
  echo "FROM $QUANT_GGUF"
  ollama show --modelfile "$OLLAMA_BASE" | grep -E '^(TEMPLATE|RENDERER|PARSER|PARAMETER|SYSTEM) ' || true
} > "$GENERATED_MODELFILE"

cp "$GENERATED_MODELFILE" "$ROOT_DIR/Modelfile"
ollama create "$TARGET_OLLAMA_NAME" -f "$GENERATED_MODELFILE"
echo "Imported $TARGET_OLLAMA_NAME from $QUANT_GGUF"
