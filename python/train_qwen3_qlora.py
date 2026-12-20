#!/usr/bin/env python3
"""QLoRA SFT backend for Julia's Qwen3-8B adapter.

Input JSONL schema: {"messages":[{"role":"user","content":"..."},{"role":"assistant","content":"..."}]}
Only adapter weights are saved. The upstream foundation checkpoint is never overwritten.
"""
import argparse
import json
import os
from pathlib import Path

def load_jsonl(path: Path):
    rows = []
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file does not exist: {path}")
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            messages = item.get("messages")
            if not isinstance(messages, list) or len(messages) < 2:
                raise ValueError(f"{path}:{line_no}: 'messages' must be a list with at least 2 messages")
            if messages[0].get("role") != "user" or messages[-1].get("role") != "assistant":
                raise ValueError(f"{path}:{line_no}: conversation must start with user and end with assistant")
            for msg in messages:
                if msg.get("role") not in {"system", "user", "assistant"}:
                    raise ValueError(f"{path}:{line_no}: unsupported role {msg.get('role')!r}")
                if not isinstance(msg.get("content"), str) or not msg["content"].strip():
                    raise ValueError(f"{path}:{line_no}: every message needs non-empty string content")
            rows.append({"messages": messages})
    if not rows:
        raise ValueError(f"No valid conversations found in {path}")
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--train", required=True)
    ap.add_argument("--validation", required=True)
    ap.add_argument("--output", default="artifacts/julia-qwen3-8b-lora")
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--learning-rate", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--save-steps", type=int, default=50)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    train_rows = load_jsonl(Path(args.train))
    valid_rows = load_jsonl(Path(args.validation))
    print(f"Validated conversations: train={len(train_rows)}, validation={len(valid_rows)}")
    print(f"Foundation: {args.model}@{args.revision}")
    print(f"Adapter output: {args.output}")
    if args.dry_run:
        print("Dry run complete; no model weights were downloaded or trained.")
        return

    import torch
    from datasets import Dataset
    from transformers import (
        AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
        DataCollatorForLanguageModeling, Trainer, TrainingArguments
    )
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not detected. This QLoRA trainer currently requires a supported NVIDIA CUDA GPU.")
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name}; VRAM: {props.total_memory / 1024**3:.1f} GiB")
    if props.total_memory < 12 * 1024**3:
        print("WARNING: less than 12 GiB VRAM; this run may fail. Qwen's published 8B LoRA example reports 22 GB for its recipe.")

    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def encode(row):
        text = tokenizer.apply_chat_template(
            row["messages"], tokenize=False, add_generation_prompt=False,
            enable_thinking=False
        )
        result = tokenizer(text, truncation=True, max_length=args.max_length)
        result["labels"] = list(result["input_ids"])
        return result

    train_ds = Dataset.from_list(train_rows).map(encode, remove_columns=["messages"])
    eval_ds = Dataset.from_list(valid_rows).map(encode, remove_columns=["messages"])

    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, quantization_config=quant,
        device_map="auto", torch_dtype=compute_dtype, trust_remote_code=True
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)
    lora = LoraConfig(
        r=args.lora_rank, lora_alpha=args.lora_alpha, lora_dropout=0.05,
        bias="none", task_type="CAUSAL_LM", target_modules="all-linear"
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir=args.output,
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        logging_steps=5,
        save_steps=args.save_steps,
        save_total_limit=2,
        eval_strategy="steps",
        eval_steps=args.save_steps,
        bf16=(compute_dtype == torch.bfloat16),
        fp16=(compute_dtype == torch.float16),
        report_to="none",
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model, args=training_args,
        train_dataset=train_ds, eval_dataset=eval_ds,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )
    trainer.train()
    Path(args.output).mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    print(f"Saved Julia adapter to {args.output}")

if __name__ == "__main__":
    main()
