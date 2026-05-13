#!/usr/bin/env python3
"""SFT Qwen2.5-Coder on local FastApply parquet using Hugging Face TRL."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import torch
import transformers
from datasets import Dataset, load_dataset
from transformers import AutoTokenizer
from trl import SFTConfig, SFTTrainer

# Matches [README.md](README.md): system + user only (no <|im_start|>assistant / final_code in user).
SYSTEM_PROMPT = (
    "You are an coding assistant that helps merge code updates, "
    "ensuring every modification is fully integrated."
)

USER_TEMPLATE = """Merge all changes from the <update> snippet into the <code> below.
- Preserve the code's structure, order, comments, and indentation exactly.
- Output only the updated code, enclosed within <updated-code> and </updated-code> tags.
- Do not include any additional text, explanations, placeholders, ellipses, or code fences.

<code>{original_code}</code>

<update>{update_snippet}</update>

Provide the complete updated code."""


def _safe_str(value: object) -> str:
    if value is None:
        return ""
    return str(value)


def build_messages(row: dict) -> dict:
    user = USER_TEMPLATE.format(
        original_code=_safe_str(row.get("original_code")),
        update_snippet=_safe_str(row.get("update_snippet")),
    )
    final_code = _safe_str(row.get("final_code"))
    assistant = f"<updated-code>\n{final_code}\n</updated-code>"
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ]
    }


def _token_count_ok(row: dict, limit: float) -> bool:
    tc = row.get("Token Count")
    if tc is None:
        return True
    try:
        return float(tc) <= limit
    except (TypeError, ValueError):
        return True


def load_split(parquet_path: Path, max_samples: int | None, max_token_count: float | None) -> Dataset:
    ds = load_dataset("parquet", data_files=str(parquet_path), split="train")
    if max_token_count is not None:
        ds = ds.filter(lambda ex: _token_count_ok(ex, max_token_count))
    if max_samples is not None:
        n = min(max_samples, len(ds))
        ds = ds.select(range(n))
    cols = ds.column_names
    ds = ds.map(build_messages, remove_columns=cols)
    return ds


def main() -> None:
    parser = argparse.ArgumentParser(description="SFT Qwen2.5-Coder on FastApply parquet (TRL SFTTrainer).")
    default_root = Path(__file__).resolve().parent
    parser.add_argument(
        "--model_path",
        type=str,
        default=str(default_root / "Qwen2.5-Coder-1.5B"),
        help="Local model directory or Hub id.",
    )
    parser.add_argument(
        "--train_parquet",
        type=str,
        default=str(default_root / "FastApply-dataset-v1.0" / "train.parquet"),
    )
    parser.add_argument(
        "--eval_parquet",
        type=str,
        default=str(default_root / "FastApply-dataset-v1.0" / "test.parquet"),
    )
    parser.add_argument("--output_dir", type=str, default=str(default_root / "outputs" / "qwen-fastapply-sft"))
    parser.add_argument("--max_seq_length", type=int, default=4096, help="Tokenized max length (truncation tail).")
    parser.add_argument("--max_samples", type=int, default=None, help="Cap rows per split for smoke tests.")
    parser.add_argument(
        "--max_token_count",
        type=float,
        default=None,
        help="If set, drop rows with dataset 'Token Count' above this before formatting.",
    )
    parser.add_argument("--num_train_epochs", type=float, default=1.0)
    parser.add_argument("--learning_rate", type=float, default=1.5e-5)
    parser.add_argument(
        "--warmup_ratio",
        type=float,
        default=0.03,
        help="Used to derive warmup_steps = ceil(train_steps * ratio) unless --warmup_steps is set.",
    )
    parser.add_argument("--warmup_steps", type=int, default=None, help="If set, overrides warmup derived from ratio.")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--eval_steps", type=int, default=200)
    parser.add_argument("--save_steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_eval", action="store_true", help="Disable eval dataset.")
    parser.add_argument("--no_wandb", action="store_true", help="Disable Weights & Biases logging.")
    parser.add_argument(
        "--wandb_project",
        type=str,
        default=None,
        help="wandb project (default: env WANDB_PROJECT, else 'fast-diff-apply').",
    )
    parser.add_argument("--wandb_run_name", type=str, default=None, help="Optional wandb run name.")
    cli = parser.parse_args()

    transformers.logging.set_verbosity_info()

    train_path = Path(cli.train_parquet).resolve()
    eval_path = Path(cli.eval_parquet).resolve()
    if not train_path.is_file():
        raise FileNotFoundError(train_path)

    os.makedirs(cli.output_dir, exist_ok=True)

    train_ds = load_split(train_path, cli.max_samples, cli.max_token_count)
    eval_ds = None
    if not cli.no_eval and eval_path.is_file():
        eval_ds = load_split(eval_path, cli.max_samples, cli.max_token_count)

    tokenizer = AutoTokenizer.from_pretrained(cli.model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype_kw: dict = {"dtype": "bfloat16" if use_bf16 else "float32"}
    if not torch.cuda.is_available():
        dtype_kw["device_map"] = None

    steps_per_epoch = max(
        1,
        math.ceil(len(train_ds) / (1 * cli.gradient_accumulation_steps)),
    )
    train_steps = max(1, int(steps_per_epoch * cli.num_train_epochs))
    if cli.warmup_steps is not None:
        warmup_steps = max(0, cli.warmup_steps)
    else:
        warmup_steps = max(1, math.ceil(train_steps * cli.warmup_ratio))

    use_wandb = not cli.no_wandb
    if use_wandb:
        if cli.wandb_project:
            os.environ["WANDB_PROJECT"] = cli.wandb_project
        elif "WANDB_PROJECT" not in os.environ:
            os.environ["WANDB_PROJECT"] = "fast-diff-apply"

    sft_args = SFTConfig(
        output_dir=cli.output_dir,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=cli.gradient_accumulation_steps,
        num_train_epochs=cli.num_train_epochs,
        learning_rate=cli.learning_rate,
        warmup_steps=warmup_steps,
        logging_steps=cli.logging_steps,
        logging_first_step=True,
        eval_strategy="steps" if eval_ds is not None else "no",
        eval_steps=cli.eval_steps if eval_ds is not None else None,
        save_steps=cli.save_steps,
        save_total_limit=3,
        bf16=use_bf16,
        fp16=False,
        gradient_checkpointing=True,
        max_length=cli.max_seq_length,
        shuffle_dataset=True,
        seed=cli.seed,
        run_name=cli.wandb_run_name,
        report_to="wandb" if use_wandb else "none",
        disable_tqdm=False,
        model_init_kwargs={**dtype_kw, "trust_remote_code": True},
    )

    trainer = SFTTrainer(
        model=cli.model_path,
        args=sft_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.save_model(cli.output_dir)
    tokenizer.save_pretrained(cli.output_dir)


if __name__ == "__main__":
    main()
