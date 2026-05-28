from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import GPT2LMHeadModel

from .train_lm import evaluate, load_array
from .utils import ensure_dir, read_json, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained causal LM on encoded splits.")
    parser.add_argument("--model-dir", required=True, help="Path containing a Hugging Face model, usually runs/lm/<tok>/model.")
    parser.add_argument("--encoded-manifest", required=True)
    parser.add_argument("--splits", nargs="+", default=["valid", "test"])
    parser.add_argument("--out-csv", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--block-size", type=int, default=512)
    parser.add_argument("--max-batches", type=int, default=0, help="0 means full split.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GPT2LMHeadModel.from_pretrained(args.model_dir).to(device)
    manifest = read_json(args.encoded_manifest)
    rows = []
    for split in args.splits:
        stats = manifest[split]
        arr = load_array(stats["array_file"])
        row = evaluate(
            model,
            arr,
            block_size=args.block_size,
            batch_size=args.batch_size,
            raw_bytes=int(stats["raw_bytes"]),
            device=device,
            max_batches=None if args.max_batches <= 0 else args.max_batches,
            total_tokens_for_bytes=int(stats["tokens"]),
        )
        row.update(
            {
                "split": split,
                "dataset": stats.get("dataset", "unknown"),
                "model_dir": args.model_dir,
                "tokenizer": Path(stats["tokenizer_dir"]).name,
                "encoded_manifest": args.encoded_manifest,
            }
        )
        rows.append(row)
    out_csv = Path(args.out_csv)
    ensure_dir(out_csv.parent)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    write_json({"rows": len(rows), "out_csv": str(out_csv)}, out_csv.with_suffix(".json"))
    print(f"Wrote {out_csv}")


if __name__ == "__main__":
    main()
