from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.optim import AdamW
from tqdm import tqdm
from transformers import GPT2Config, GPT2LMHeadModel, get_cosine_schedule_with_warmup

from .utils import ensure_dir, read_json, set_seed, write_json


def load_array(path: str | Path) -> np.ndarray:
    return np.load(path, mmap_mode="r")


def sample_batch(arr: np.ndarray, batch_size: int, block_size: int, device: torch.device) -> torch.Tensor:
    max_start = len(arr) - block_size - 1
    if max_start <= 0:
        raise ValueError(f"Encoded array is too short for block_size={block_size}: {len(arr)} tokens")
    starts = np.random.randint(0, max_start, size=batch_size)
    batch = np.stack([arr[s : s + block_size] for s in starts]).astype(np.int64)
    return torch.from_numpy(batch).to(device, non_blocking=True)


@torch.no_grad()
def evaluate(
    model: GPT2LMHeadModel,
    arr: np.ndarray,
    block_size: int,
    batch_size: int,
    raw_bytes: int,
    device: torch.device,
    max_batches: int | None = None,
    total_tokens_for_bytes: int | None = None,
) -> dict:
    model.eval()
    total_nll = 0.0
    total_labels = 0
    usable = max(0, len(arr) - 1)
    starts = list(range(0, max(0, usable - block_size), block_size))
    if max_batches is not None:
        starts = starts[: max_batches * batch_size]
    for i in range(0, len(starts), batch_size):
        chunk = starts[i : i + batch_size]
        if not chunk:
            continue
        batch = np.stack([arr[s : s + block_size] for s in chunk]).astype(np.int64)
        input_ids = torch.from_numpy(batch).to(device)
        out = model(input_ids=input_ids, labels=input_ids)
        n_labels = input_ids.shape[0] * (input_ids.shape[1] - 1)
        total_nll += float(out.loss.detach().cpu()) * n_labels
        total_labels += n_labels
    mean_nll = total_nll / max(1, total_labels)
    denom_bytes = raw_bytes
    if max_batches is not None and total_tokens_for_bytes:
        denom_bytes = total_labels * raw_bytes / max(1, total_tokens_for_bytes)
    bpb = total_nll / math.log(2.0) / max(1.0, denom_bytes)
    model.train()
    return {
        "eval_loss_nats_per_token": mean_nll,
        "eval_ppl_token": math.exp(min(20.0, mean_nll)),
        "eval_bpb": bpb,
        "eval_tokens": total_labels,
        "eval_raw_bytes": denom_bytes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a causal LM from encoded token arrays.")
    parser.add_argument("--encoded-manifest", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--tokenizer-name", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--block-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--eval-batches", type=int, default=64)
    parser.add_argument("--n-layer", type=int, default=12)
    parser.add_argument("--n-head", type=int, default=12)
    parser.add_argument("--n-embd", type=int, default=768)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--save-every", type=int, default=0)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = read_json(args.encoded_manifest)
    train_stats = manifest["train"]
    valid_stats = manifest["valid"]
    train_arr = load_array(train_stats["array_file"])
    valid_arr = load_array(valid_stats["array_file"])
    vocab_size = int(train_stats["vocab_size"])
    out_dir = ensure_dir(args.out_dir)

    config = GPT2Config(
        vocab_size=vocab_size,
        n_positions=args.block_size,
        n_ctx=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        resid_pdrop=args.dropout,
        embd_pdrop=args.dropout,
        attn_pdrop=args.dropout,
        bos_token_id=1 if vocab_size > 2 else 0,
        eos_token_id=2 if vocab_size > 2 else 0,
    )
    model = GPT2LMHeadModel(config).to(device)
    model.train()

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = get_cosine_schedule_with_warmup(optimizer, args.warmup_steps, args.max_steps)
    scaler = torch.cuda.amp.GradScaler(enabled=args.fp16 and device.type == "cuda")
    autocast_dtype = torch.bfloat16 if args.bf16 else torch.float16
    use_amp = (args.fp16 or args.bf16) and device.type == "cuda"

    rows = []
    start_time = time.perf_counter()
    pbar = tqdm(range(1, args.max_steps + 1), desc="train_lm")
    optimizer.zero_grad(set_to_none=True)
    for step in pbar:
        accum_loss = 0.0
        for _ in range(args.grad_accum):
            batch = sample_batch(train_arr, args.batch_size, args.block_size, device)
            with torch.cuda.amp.autocast(enabled=use_amp, dtype=autocast_dtype):
                out = model(input_ids=batch, labels=batch)
                loss = out.loss / args.grad_accum
            accum_loss += float(loss.detach().cpu())
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
        if scaler.is_enabled():
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        pbar.set_postfix(loss=f"{accum_loss:.3f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")
        if step % args.eval_every == 0 or step == args.max_steps:
            metrics = evaluate(
                model,
                valid_arr,
                args.block_size,
                args.batch_size,
                int(valid_stats["raw_bytes"]),
                device,
                max_batches=args.eval_batches,
                total_tokens_for_bytes=int(valid_stats["tokens"]),
            )
            row = {
                "step": step,
                "train_loss_nats_per_token": accum_loss,
                "lr": scheduler.get_last_lr()[0],
                "elapsed_sec": time.perf_counter() - start_time,
                "tokenizer": args.tokenizer_name or Path(train_stats["tokenizer_dir"]).name,
                "dataset": valid_stats.get("dataset", "unknown"),
                "split": valid_stats.get("split", "valid"),
                "seed": args.seed,
                **metrics,
            }
            rows.append(row)
            pd.DataFrame(rows).to_csv(out_dir / "training_log.csv", index=False)
            write_json(row, out_dir / "latest_eval.json")
        if args.save_every and step % args.save_every == 0:
            model.save_pretrained(out_dir / f"checkpoint-{step}")

    model.save_pretrained(out_dir / "model")
    write_json(vars(args), out_dir / "train_args.json")
    print(f"Wrote model and logs under {out_dir}")


if __name__ == "__main__":
    main()
