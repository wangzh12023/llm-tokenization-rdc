from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import GPT2LMHeadModel

from .utils import ensure_dir, read_json, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure model forward throughput in tokens/s and approximate raw bytes/s.")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--encoded-manifest", required=True)
    parser.add_argument("--split", default="valid")
    parser.add_argument("--out-csv", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--block-size", type=int, default=512)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--fp16", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GPT2LMHeadModel.from_pretrained(args.model_dir).to(device).eval()
    manifest = read_json(args.encoded_manifest)
    stats = manifest[args.split]
    arr = np.load(stats["array_file"], mmap_mode="r")
    raw_bytes_per_token = float(stats["raw_bytes"]) / max(1, int(stats["tokens"]))
    max_start = max(1, len(arr) - args.block_size - 1)

    def make_batch() -> torch.Tensor:
        starts = np.random.randint(0, max_start, size=args.batch_size)
        batch = np.stack([arr[s : s + args.block_size] for s in starts]).astype(np.int64)
        return torch.from_numpy(batch).to(device)

    use_amp = args.fp16 and device.type == "cuda"
    for _ in range(args.warmup):
        with torch.no_grad(), torch.cuda.amp.autocast(enabled=use_amp):
            _ = model(input_ids=make_batch())
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    total_tokens = 0
    for _ in range(args.steps):
        batch = make_batch()
        with torch.no_grad(), torch.cuda.amp.autocast(enabled=use_amp):
            _ = model(input_ids=batch)
        total_tokens += int(batch.numel())
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    row = {
        "tokenizer": Path(stats["tokenizer_dir"]).name,
        "model_dir": args.model_dir,
        "dataset": stats.get("dataset", "unknown"),
        "split": args.split,
        "device": str(device),
        "batch_size": args.batch_size,
        "block_size": args.block_size,
        "tokens_per_sec": total_tokens / max(elapsed, 1e-9),
        "raw_bytes_per_sec": total_tokens * raw_bytes_per_token / max(elapsed, 1e-9),
        "raw_bytes_per_token": raw_bytes_per_token,
        "elapsed_sec": elapsed,
    }
    out_csv = Path(args.out_csv)
    ensure_dir(out_csv.parent)
    pd.DataFrame([row]).to_csv(out_csv, index=False)
    write_json(row, out_csv.with_suffix(".json"))
    print(f"Wrote {out_csv}")


if __name__ == "__main__":
    main()
