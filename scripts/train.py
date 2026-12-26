"""Train bf16 LoRA on verified rollouts with strict per-turn loss masking (Step 8)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.chat_render import load_template, render_with_loss_spans
from scripts.common import load_active_profile, load_jsonl
from scripts.guard import DEFAULT_CONFIG_PATH, load_sources

DEFAULT_TRAIN_PATH = REPO_ROOT / "data" / "train.jsonl"
DEFAULT_RUN_DIR = REPO_ROOT / "runs" / "pilot"
IGNORE_INDEX = -100


class WhitespaceDryRunTokenizer:
    """Deterministic lightweight tokenizer used only for --dry-run --mock-tokenizer tests."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [100 + (abs(hash(tok)) % 50000) for tok in text.split()] or [1]

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        del skip_special_tokens
        return f"<{len(token_ids)} tok(s)>"


def _render_turn(msg: dict[str, Any]) -> str:
    role = msg["role"]
    parts = [f"<|im_start|>{role}\n"]
    if msg.get("content"):
        parts.append(str(msg["content"]))
    if msg.get("tool_calls"):
        parts.append("\n" + json.dumps(msg["tool_calls"], ensure_ascii=False))
    parts.append("<|im_end|>\n")
    return "".join(parts)


def tokenize_with_template(row: dict[str, Any], tokenizer: Any, template: str) -> dict[str, Any]:
    """Render the row with the served chat template and put loss only on train=true assistant spans."""
    full, spans = render_with_loss_spans(row, template)
    enc = tokenizer(full, add_special_tokens=False, return_offsets_mapping=True)
    input_ids = list(enc["input_ids"])
    labels = [IGNORE_INDEX] * len(input_ids)
    for idx, (start, _end) in enumerate(enc["offset_mapping"]):
        if any(s <= start < e for s, e in spans):
            labels[idx] = input_ids[idx]
    span_info = [
        {"role": "assistant", "train": True, "num_tokens": sum(1 for (st, _) in enc["offset_mapping"] if s <= st < e),
         "preview": full[s : s + 120].replace("\n", "\\n")}
        for s, e in spans
    ]
    return {"id": row["id"], "input_ids": input_ids, "labels": labels, "spans": span_info}


def tokenize_and_mask_row(
    row: dict[str, Any],
    tokenizer: Any,
    template: str | None = None,
) -> dict[str, Any]:
    """Encode a row, placing loss ONLY on train=true assistant turns.

    With a template (real training) the served chat template is used. Without one, a simplified
    ChatML rendering is used; that path exists only for offline mask tests with a mock tokenizer.
    """
    if template is not None:
        return tokenize_with_template(row, tokenizer, template)
    input_ids: list[int] = []
    labels: list[int] = []
    spans: list[dict[str, Any]] = []

    for msg in row["messages"]:
        role = msg["role"]
        trainable = role == "assistant" and msg.get("train") is True
        text = _render_turn(msg)
        turn_ids = list(tokenizer.encode(text, add_special_tokens=False))
        turn_labels = list(turn_ids) if trainable else [IGNORE_INDEX] * len(turn_ids)

        input_ids.extend(turn_ids)
        labels.extend(turn_labels)
        spans.append(
            {
                "role": role,
                "train": trainable,
                "num_tokens": len(turn_ids),
                "preview": text[:120].replace("\n", "\\n"),
            }
        )

    return {"id": row["id"], "input_ids": input_ids, "labels": labels, "spans": spans}


def split_train_val_by_module(
    rows: list[dict[str, Any]],
    val_ratio: float = 0.10,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split rows into train/val grouped by (repo, primary_module) to avoid leakage."""
    if not rows:
        return [], []
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        mods = row.get("modules") or row.get("files_allowed") or ["root"]
        first_mod = str(mods[0]).split("/")[0]
        key = f"{row['repo']}::{first_mod}".lower()
        groups.setdefault(key, []).append(row)

    sorted_keys = sorted(
        groups.keys(),
        key=lambda k: hashlib.sha256(k.encode("utf-8")).hexdigest(),
    )
    target_val = max(1, round(len(rows) * val_ratio)) if len(sorted_keys) > 1 else 0
    val_rows: list[dict[str, Any]] = []
    train_rows: list[dict[str, Any]] = []

    for key in sorted_keys:
        bucket = groups[key]
        if len(val_rows) < target_val and len(train_rows) + len(bucket) < len(rows):
            val_rows.extend(bucket)
        else:
            train_rows.extend(bucket)
    return train_rows, val_rows


def filter_by_p90_length(
    encoded_rows: list[dict[str, Any]],
    percentile: float = 0.90,
) -> tuple[list[dict[str, Any]], int]:
    """Compute the 90th-percentile sequence length and drop rows longer than it."""
    if not encoded_rows:
        return [], 0
    lengths = sorted(len(r["input_ids"]) for r in encoded_rows)
    idx = min(len(lengths) - 1, max(0, math.ceil(len(lengths) * percentile) - 1))
    cap = lengths[idx]
    kept = [r for r in encoded_rows if len(r["input_ids"]) <= cap]
    return kept, cap


def summarize_mask_dry_run(encoded: dict[str, Any]) -> str:
    """Format a human-readable report proving loss is only on train=true assistant turns."""
    total = len(encoded["input_ids"])
    trained = sum(1 for tok in encoded["labels"] if tok != IGNORE_INDEX)
    masked = total - trained
    lines = [
        f"Row {encoded['id']}: total_tokens={total}, train_tokens={trained}, masked_tokens={masked}",
    ]
    for idx, span in enumerate(encoded["spans"]):
        tag = "TRAIN " if span["train"] else "MASKED"
        lines.append(f"  turn {idx:02d} [{tag}] role={span['role']} tokens={span['num_tokens']} :: {span['preview']}")
    return "\n".join(lines)


def freeze_matching_parameters(model: Any, freeze_names: list[str]) -> int:
    """Freeze parameters whose name contains any token in freeze_names (e.g. 'router')."""
    frozen = 0
    needles = [n.lower() for n in freeze_names]
    for name, param in model.named_parameters():
        if any(needle in name.lower() for needle in needles):
            param.requires_grad = False
            frozen += 1
    return frozen


def lr_multiplier(step: int, total_steps: int, warmup_steps: int) -> float:
    """Linear warmup, then cosine decay to 10% of the peak learning rate."""
    if total_steps <= 0:
        return 1.0
    if step < warmup_steps:
        return (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def run_training(
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    profile: dict[str, Any],
    profile_name: str,
    output_dir: Path,
) -> dict[str, Any]:
    """bf16 LoRA with the served chat template, gradient accumulation, warmup and periodic validation."""
    import random

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    train_cfg = profile["training"]
    hf_id = profile["model"]["hf_id"]
    template = load_template(profile_name)

    tokenizer = AutoTokenizer.from_pretrained(hf_id)
    encoded_train, p90_cap = filter_by_p90_length([tokenize_and_mask_row(r, tokenizer, template) for r in train_rows])
    encoded_val = [
        ex for ex in (tokenize_and_mask_row(r, tokenizer, template) for r in val_rows) if len(ex["input_ids"]) <= p90_cap
    ]
    if not encoded_train:
        raise ValueError("No training rows remain after sequence length filtering")

    model = AutoModelForCausalLM.from_pretrained(hf_id, torch_dtype=torch.bfloat16, device_map="auto")
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(
        model,
        LoraConfig(
            r=int(train_cfg["rank"]),
            lora_alpha=int(train_cfg["alpha"]),
            target_modules=list(train_cfg["target_modules"]),
            task_type="CAUSAL_LM",
            bias="none",
        ),
    )
    freeze_matching_parameters(model, list(train_cfg.get("freeze", [])))
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=float(train_cfg["learning_rate"]), weight_decay=0.0)

    accum = int(train_cfg["grad_accum_steps"])
    max_epochs = int(train_cfg["max_epochs"])
    steps_per_epoch = math.ceil(len(encoded_train) / accum)
    total_steps = steps_per_epoch * max_epochs
    warmup_steps = max(1, round(total_steps * float(train_cfg["warmup_ratio"])))
    eval_every = int(train_cfg["eval_every_steps"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda st: lr_multiplier(st, total_steps, warmup_steps))

    def token_loss(ex: dict[str, Any]) -> tuple[Any, int]:
        ids = torch.tensor([ex["input_ids"]], device=model.device)
        labels = torch.tensor([ex["labels"]], device=model.device)
        n = sum(1 for t in ex["labels"][1:] if t != IGNORE_INDEX)
        return model(input_ids=ids, labels=labels).loss, n

    def validate() -> float:
        if not encoded_val:
            return float("nan")
        model.eval()
        tot, cnt = 0.0, 0
        with torch.no_grad():
            for ex in encoded_val:
                loss, n = token_loss(ex)
                tot += float(loss) * n
                cnt += n
        model.train()
        return tot / max(1, cnt)

    output_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    history: list[dict[str, Any]] = []
    step = 0
    rng = random.Random(0)
    model.train()
    for epoch in range(1, max_epochs + 1):
        order = list(range(len(encoded_train)))
        rng.shuffle(order)
        for start in range(0, len(order), accum):
            batch = [encoded_train[i] for i in order[start : start + accum]]
            batch_tokens = sum(sum(1 for t in ex["labels"][1:] if t != IGNORE_INDEX) for ex in batch)
            train_loss = 0.0
            for ex in batch:
                loss, n = token_loss(ex)
                # Weight each row by its trained tokens so the step averages over tokens, not rows.
                (loss * n / max(1, batch_tokens)).backward()
                train_loss += float(loss.detach()) * n / max(1, batch_tokens)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if step % eval_every == 0 or step == total_steps:
                val = validate()
                history.append({"step": step, "epoch": epoch, "train_loss": train_loss, "val_loss": val,
                                "lr": scheduler.get_last_lr()[0]})
                print(json.dumps(history[-1]), flush=True)
                if val < best_val:
                    best_val = val
                    model.save_pretrained(output_dir / "best_adapter")
                    tokenizer.save_pretrained(output_dir / "best_adapter")

    summary = {
        "p90_seq_len": p90_cap,
        "train_rows": len(encoded_train),
        "val_rows": len(encoded_val),
        "total_steps": total_steps,
        "best_val_loss": best_val,
        "history": history,
    }
    (output_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train bf16 LoRA pilot from profile settings.")
    parser.add_argument("--data", type=Path, default=DEFAULT_TRAIN_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--dry-run", action="store_true", help="Decode one batch and print loss-masked spans")
    parser.add_argument("--mock-tokenizer", action="store_true", help="Use offline whitespace tokenizer for dry-run")
    parser.add_argument("--local", action="store_true", help="Train on this machine's own GPU (free, so gpu_budget does not apply)")
    args = parser.parse_args(argv)

    profile_name, profile = load_active_profile(REPO_ROOT)
    if not args.data.is_file():
        print(f"BLOCKED: training data not found: {args.data}")
        return 2

    rows = load_jsonl(args.data)
    if not rows:
        print(f"BLOCKED: training data is empty: {args.data}")
        return 2

    train_rows, val_rows = split_train_val_by_module(rows)
    if args.dry_run:
        template: str | None = None
        if args.mock_tokenizer:
            tokenizer: Any = WhitespaceDryRunTokenizer()
        else:
            try:
                from transformers import AutoTokenizer
                tokenizer = AutoTokenizer.from_pretrained(profile["model"]["hf_id"])
            except Exception as exc:
                print(f"BLOCKED: failed to load tokenizer for {profile['model']['hf_id']}: {exc}")
                return 2
            template = load_template(profile_name)
        encoded = [tokenize_and_mask_row(r, tokenizer, template) for r in train_rows]
        kept, cap = filter_by_p90_length(encoded)
        print(f"Train rows: {len(train_rows)}, Val rows: {len(val_rows)}, p90 cap: {cap}, kept: {len(kept)}")
        if kept:
            print(summarize_mask_dry_run(kept[0]))
        return 0

    sources = load_sources(args.config)
    if not args.local and float(sources.get("gpu_budget", 0)) <= 0:
        print("BLOCKED: gpu_budget is 0 in config/sources.local.json; ask user before paid training.")
        return 2

    try:
        import torch
    except ImportError as exc:
        print(f"BLOCKED: PyTorch not installed: {exc}")
        return 2

    min_vram_gb = int(profile["gpu"]["min_vram_gb"])
    if not torch.cuda.is_available():
        print(f"BLOCKED: CUDA GPU unavailable (profile requires >= {min_vram_gb} GB VRAM)")
        return 2
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    if vram_gb < min_vram_gb:
        print(f"BLOCKED: GPU has {vram_gb:.1f} GB VRAM, profile requires >= {min_vram_gb} GB")
        return 2

    summary = run_training(train_rows, val_rows, profile, profile_name, args.output_dir)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
